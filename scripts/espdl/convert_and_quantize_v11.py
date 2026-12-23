#!/usr/bin/env python3
"""
Conversor determinístico TFLite INT8 (v11 MobileNetV2) -> ONNX Float32 -> ESP-DL (.espdl).

Etapas:
  1) Reconstroi o grafo ONNX Float32 (layout NCHW [1, 3, H, W]) diretamente dos pesos
     dequantizados per-channel do .tflite via ai_edge_litert (preserva 100% dos pesos QAT).
  2) Valida paridade ONNX Float32 (onnxruntime) vs TFLite INT8 em 60 imagens de D1.
  3) Executa PTQ com esp-ppq (target="esp32s3", num_of_bits=8) calibrado com imagens reais
     de D1 (BoxAvg + normalizacao [-1, 1]), exportando o binario .espdl e validando paridade.
"""

import argparse
import hashlib
import io
import json
import os
import statistics
import numpy as np
from PIL import Image
import onnx
from onnx import helper, TensorProto, numpy_helper
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter

CLASSES_V11 = ["BacterialBlights", "Healthy", "Mosaic", "RedRot", "Rust", "Yellow"]


def dequantize_tensor(interp, t_detail):
    raw = interp.get_tensor(t_detail["index"])
    qp = t_detail["quantization_parameters"]
    scales = qp["scales"]
    zps = qp["zero_points"]
    qdim = qp["quantized_dimension"]
    if len(scales) == 0:
        return raw.astype(np.float32)
    arr = raw.astype(np.float32)
    zp_arr = float(zps[0]) if len(zps) == 1 else zps.reshape([len(zps) if d == qdim else 1 for d in range(arr.ndim)]).astype(np.float32)
    sc_arr = float(scales[0]) if len(scales) == 1 else scales.reshape([len(scales) if d == qdim else 1 for d in range(arr.ndim)]).astype(np.float32)
    return (arr - zp_arr) * sc_arr


def tflite_to_onnx(tflite_path: str, onnx_path: str, include_softmax: bool = True):
    interp = Interpreter(model_path=tflite_path)
    interp.allocate_tensors()
    ops = interp._get_ops_details()
    td = {t["index"]: t for t in interp.get_tensor_details()}

    in_detail = interp.get_input_details()[0]
    in_h, in_w, in_c = int(in_detail["shape"][1]), int(in_detail["shape"][2]), int(in_detail["shape"][3])
    in_idx = int(in_detail["index"])

    nodes = []
    initializers = []
    t_name = {in_idx: "input"}

    def get_name(idx):
        if idx not in t_name:
            t_name[idx] = f"t_{idx}"
        return t_name[idx]

    last_out_idx = None
    for i, op in enumerate(ops):
        op_name = op["op_name"]
        if op_name == "DELEGATE":
            continue
        ins = [int(x) for x in op["inputs"]]
        outs = [int(x) for x in op["outputs"]]
        out_idx = outs[0]
        out_t = td[out_idx]
        x_name = get_name(ins[0])
        y_name = get_name(out_idx)

        if op_name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            w_detail = td[ins[1]]
            b_detail = td[ins[2]]
            w_f32 = dequantize_tensor(interp, w_detail)
            b_f32 = dequantize_tensor(interp, b_detail).reshape(-1).astype(np.float32)

            in_s = td[ins[0]]["shape"].tolist()
            out_s = out_t["shape"].tolist()
            stride = int(in_s[1] // out_s[1])

            if op_name == "CONV_2D":
                # TFLite [O, kH, kW, I] -> ONNX [O, I, kH, kW]
                w_onnx = np.transpose(w_f32, (0, 3, 1, 2)).astype(np.float32)
                kh, kw = w_onnx.shape[2], w_onnx.shape[3]
                group = 1
            else:
                # TFLite [1, kH, kW, C] -> ONNX [C, 1, kH, kW]
                w_onnx = np.transpose(w_f32, (3, 0, 1, 2)).astype(np.float32)
                kh, kw = w_onnx.shape[2], w_onnx.shape[3]
                group = int(w_onnx.shape[0])

            if kh == 1 and kw == 1:
                pads = [0, 0, 0, 0]
            elif stride == 1:
                pads = [1, 1, 1, 1]
            else:
                # TensorFlow padding='SAME' com k=3, stride=2 e H,W pares -> [0, 0, 1, 1]
                pads = [0, 0, 1, 1]

            w_nm = f"w_{i}"
            b_nm = f"b_{i}"
            initializers.append(numpy_helper.from_array(w_onnx, name=w_nm))
            initializers.append(numpy_helper.from_array(b_f32, name=b_nm))

            has_relu6 = "Relu6" in out_t["name"]
            conv_out = f"{y_name}_preact" if has_relu6 else y_name
            nodes.append(
                helper.make_node(
                    "Conv",
                    inputs=[x_name, w_nm, b_nm],
                    outputs=[conv_out],
                    name=f"conv_{i}",
                    kernel_shape=[kh, kw],
                    strides=[stride, stride],
                    pads=pads,
                    dilations=[1, 1],
                    group=group,
                )
            )
            if has_relu6:
                cmin_nm = f"cmin_{i}"
                cmax_nm = f"cmax_{i}"
                initializers.append(numpy_helper.from_array(np.array(0.0, dtype=np.float32), name=cmin_nm))
                initializers.append(numpy_helper.from_array(np.array(6.0, dtype=np.float32), name=cmax_nm))
                nodes.append(
                    helper.make_node(
                        "Clip",
                        inputs=[conv_out, cmin_nm, cmax_nm],
                        outputs=[y_name],
                        name=f"relu6_{i}",
                    )
                )
            last_out_idx = out_idx

        elif op_name == "ADD":
            nodes.append(
                helper.make_node(
                    "Add",
                    inputs=[get_name(ins[0]), get_name(ins[1])],
                    outputs=[y_name],
                    name=f"add_{i}",
                )
            )
            last_out_idx = out_idx

        elif op_name == "MEAN":
            gap_out = f"{y_name}_gap"
            nodes.append(
                helper.make_node("GlobalAveragePool", inputs=[x_name], outputs=[gap_out], name=f"gap_{i}")
            )
            nodes.append(
                helper.make_node("Flatten", inputs=[gap_out], outputs=[y_name], name=f"flat_{i}", axis=1)
            )
            last_out_idx = out_idx

        elif op_name == "FULLY_CONNECTED":
            w_f32 = dequantize_tensor(interp, td[ins[1]]).astype(np.float32)  # [O, I]
            b_f32 = dequantize_tensor(interp, td[ins[2]]).reshape(-1).astype(np.float32)
            w_nm, b_nm = f"fc_w_{i}", f"fc_b_{i}"
            initializers.append(numpy_helper.from_array(w_f32, name=w_nm))
            initializers.append(numpy_helper.from_array(b_f32, name=b_nm))
            out_nm = "logits" if not include_softmax else y_name
            if not include_softmax:
                t_name[out_idx] = out_nm
            nodes.append(
                helper.make_node(
                    "Gemm",
                    inputs=[x_name, w_nm, b_nm],
                    outputs=[out_nm],
                    name=f"fc_{i}",
                    transB=1,
                )
            )
            last_out_idx = out_idx

        elif op_name == "SOFTMAX":
            if include_softmax:
                nodes.append(
                    helper.make_node("Softmax", inputs=[x_name], outputs=["output"], name=f"softmax_{i}", axis=1)
                )
                t_name[out_idx] = "output"
                last_out_idx = out_idx
        else:
            raise ValueError(f"Operador nao suportado: {op_name}")

    final_out_name = "output" if include_softmax else "logits"
    graph = helper.make_graph(
        nodes=nodes,
        name="mobilenetv2_v11_a035_r192",
        inputs=[helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, in_c, in_h, in_w])],
        outputs=[helper.make_tensor_value_info(final_out_name, TensorProto.FLOAT, [1, len(CLASSES_V11)])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
    onnx.save(model, onnx_path)
    print(f"[ONNX] Exportado com sucesso: {onnx_path} ({os.path.getsize(onnx_path)/1024:.1f} KB, ops={len(nodes)})")
    return in_h, in_w


def load_stratified_d1(d1_root: str, per_class: int, res: int, seed: int = 42, from_end: bool = True):
    rng = np.random.default_rng(seed)
    samples = []
    for cls in CLASSES_V11:
        cdir = os.path.join(d1_root, cls)
        seen = set()
        uniq = []
        for f in sorted(os.listdir(cdir)):
            if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            p = os.path.join(cdir, f)
            h = hashlib.md5(open(p, "rb").read()).hexdigest()
            if h not in seen:
                seen.add(h)
                uniq.append((f, p))
        idx = np.arange(len(uniq))
        rng.shuffle(idx)
        chosen = idx[-per_class:] if from_end else idx[:per_class]
        for i in chosen:
            f, p = uniq[int(i)]
            with Image.open(p) as im:
                im_rgb = im.convert("RGB").resize((res, res), Image.Resampling.BOX)
                arr_u8 = np.asarray(im_rgb, dtype=np.uint8)
            samples.append({"cls": cls, "fname": f, "u8": arr_u8})
    return samples


def softmax_np(x):
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def validate_onnx_vs_tflite(tflite_path: str, onnx_path: str, samples, has_softmax: bool):
    interp = Interpreter(model_path=tflite_path)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    out_sc, out_zp = out_det["quantization"]

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    matches = tfl_ok = onnx_ok = 0
    maes = []
    for s in samples:
        # TFLite INT8: int8 = u8 - 128
        arr_i8 = (s["u8"].astype(np.int16) - 128).clip(-128, 127).astype(np.int8)
        interp.set_tensor(in_det["index"], np.expand_dims(arr_i8, 0))
        interp.invoke()
        out_i8 = interp.get_tensor(out_det["index"])[0].astype(np.float32)
        p_tfl = np.clip((out_i8 - out_zp) * out_sc, 0.0, 1.0)
        if p_tfl.sum() > 0:
            p_tfl /= p_tfl.sum()

        # ONNX Float32 NCHW: (u8 - 128) / 128.0  (exatamente igual ao scale=1/128 ou 1/127.5 do TFLite)
        in_sc, in_zp = in_det["quantization"]
        arr_f32 = (arr_i8.astype(np.float32) - in_zp) * in_sc
        arr_nchw = np.transpose(arr_f32, (2, 0, 1))[None, :, :, :].astype(np.float32)
        out_onnx = sess.run(None, {in_name: arr_nchw})[0][0]
        p_onnx = out_onnx if has_softmax else softmax_np(out_onnx)

        c_tfl = CLASSES_V11[int(np.argmax(p_tfl))]
        c_onnx = CLASSES_V11[int(np.argmax(p_onnx))]
        if c_tfl == c_onnx:
            matches += 1
        if c_tfl == s["cls"]:
            tfl_ok += 1
        if c_onnx == s["cls"]:
            onnx_ok += 1
        maes.append(float(np.mean(np.abs(p_tfl - p_onnx))))

    n = len(samples)
    res = {
        "n": n,
        "match_pct": round(100.0 * matches / n, 2),
        "tfl_acc_pct": round(100.0 * tfl_ok / n, 2),
        "onnx_acc_pct": round(100.0 * onnx_ok / n, 2),
        "mae_mean": round(statistics.mean(maes), 5),
        "mae_max": round(max(maes), 5),
    }
    print(f"[PARIDADE TFLite↔ONNX] Match={matches}/{n} ({res['match_pct']}%) | TFL Acc={res['tfl_acc_pct']}% | ONNX Acc={res['onnx_acc_pct']}% | MAE={res['mae_mean']} (max={res['mae_max']})")
    return res


def quantize_to_espdl(onnx_path: str, espdl_path: str, calib_samples, val_samples, tflite_path: str, res_hw: int, int16_ops=None):
    import torch
    from esp_ppq.api import espdl_quantize_onnx, get_target_platform
    from esp_ppq.executor.torch import TorchExecutor

    interp = Interpreter(model_path=tflite_path)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    in_sc, in_zp = in_det["quantization"]

    def to_tensor(u8):
        arr_i8 = (u8.astype(np.int16) - 128).clip(-128, 127).astype(np.int8)
        arr_f32 = (arr_i8.astype(np.float32) - in_zp) * in_sc
        return torch.from_numpy(np.transpose(arr_f32, (2, 0, 1)).astype(np.float32))

    calib_tensors = [to_tensor(s["u8"]).unsqueeze(0) for s in calib_samples]

    def collate_fn(batch):
        return batch

    disp = None
    if int16_ops:
        plat16 = get_target_platform("esp32s3", 16)
        disp = {op: plat16 for op in int16_ops}

    os.makedirs(os.path.dirname(espdl_path), exist_ok=True)
    print(f"[ESP-PPQ] Quantizando {onnx_path} -> {espdl_path} (target=esp32s3, 8-bit, int16_ops={int16_ops}, calib={len(calib_tensors)} imgs)...")
    q_graph = espdl_quantize_onnx(
        onnx_import_file=onnx_path,
        espdl_export_file=espdl_path,
        calib_dataloader=calib_tensors,
        calib_steps=len(calib_tensors),
        input_shape=[1, 3, res_hw, res_hw],
        inputs=None,
        target="esp32s3",
        num_of_bits=8,
        collate_fn=collate_fn,
        dispatching_override=disp,
        device="cpu",
        error_report=False,
        skip_export=False,
        export_test_values=False,
        verbose=0,
    )

    # Avalia o grafo quantizado simulado pelo ESP-PPQ no mesmo conjunto de 60 imagens de paridade
    executor = TorchExecutor(graph=q_graph, device="cpu")
    out_det = interp.get_output_details()[0]
    out_sc, out_zp = out_det["quantization"]
    matches = ppq_ok = tfl_ok = 0
    maes = []
    for s in val_samples:
        arr_i8 = (s["u8"].astype(np.int16) - 128).clip(-128, 127).astype(np.int8)
        interp.set_tensor(in_det["index"], np.expand_dims(arr_i8, 0))
        interp.invoke()
        out_i8 = interp.get_tensor(out_det["index"])[0].astype(np.float32)
        p_tfl = np.clip((out_i8 - out_zp) * out_sc, 0.0, 1.0)
        if p_tfl.sum() > 0:
            p_tfl /= p_tfl.sum()

        x = to_tensor(s["u8"]).unsqueeze(0)
        out_ppq = executor.forward(inputs=x)[0].detach().cpu().numpy()[0]
        p_ppq = softmax_np(out_ppq) if (out_ppq.min() < 0 or abs(out_ppq.sum() - 1.0) > 0.05) else out_ppq

        c_tfl = CLASSES_V11[int(np.argmax(p_tfl))]
        c_ppq = CLASSES_V11[int(np.argmax(p_ppq))]
        if c_tfl == c_ppq:
            matches += 1
        if c_tfl == s["cls"]:
            tfl_ok += 1
        if c_ppq == s["cls"]:
            ppq_ok += 1
        maes.append(float(np.mean(np.abs(p_tfl - p_ppq))))

    n = len(val_samples)
    res = {
        "n": n,
        "espdl_bytes": os.path.getsize(espdl_path),
        "match_tfl_vs_ppq_pct": round(100.0 * matches / n, 2),
        "tfl_acc_pct": round(100.0 * tfl_ok / n, 2),
        "ppq_acc_pct": round(100.0 * ppq_ok / n, 2),
        "mae_mean": round(statistics.mean(maes), 5),
        "mae_max": round(max(maes), 5),
    }
    print(f"[ESP-PPQ SIM] .espdl={res['espdl_bytes']/1024:.1f} KB | Match TFL↔PPQ={matches}/{n} ({res['match_tfl_vs_ppq_pct']}%) | TFL Acc={res['tfl_acc_pct']}% | PPQ Acc={res['ppq_acc_pct']}% | MAE={res['mae_mean']}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", default="models/v11/todos_os_6_modelos/01_model_mbnet_a035_r192_int8.tflite")
    ap.add_argument("--d1-root", default="/datasets/d1")
    ap.add_argument("--out-dir", default="models/v11/espdl")
    ap.add_argument("--calib-per-class", type=int, default=20)
    ap.add_argument("--val-per-class", type=int, default=10)
    ap.add_argument("--no-softmax", action="store_true", help="Exporta logits sem Softmax no grafo ONNX/ESPDL")
    ap.add_argument("--int16-ops", default="conv_1,conv_55,conv_51,conv_37", help="Lista de ops em INT16 (mixed-precision)")
    args = ap.parse_args()

    onnx_path = os.path.join(args.out_dir, "01_model_mbnet_a035_r192_f32.onnx")
    espdl_path = os.path.join(args.out_dir, "01_model_mbnet_a035_r192_mixed16.espdl")
    include_softmax = not args.no_softmax
    int16_ops = [s.strip() for s in args.int16_ops.split(",") if s.strip()]

    h, w = tflite_to_onnx(args.tflite, onnx_path, include_softmax=include_softmax)
    val_samples = load_stratified_d1(args.d1_root, args.val_per_class, h, seed=42, from_end=True)
    calib_samples = load_stratified_d1(args.d1_root, args.calib_per_class, h, seed=42, from_end=False)

    par_onnx = validate_onnx_vs_tflite(args.tflite, onnx_path, val_samples, has_softmax=include_softmax)
    par_ppq = quantize_to_espdl(onnx_path, espdl_path, calib_samples, val_samples, args.tflite, h, int16_ops=int16_ops)

    report = {"onnx_parity": par_onnx, "esp_ppq_parity": par_ppq, "include_softmax": include_softmax}
    with open(os.path.join(args.out_dir, "conversion_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("[OK] Relatorio salvo em", os.path.join(args.out_dir, "conversion_report.json"))


if __name__ == "__main__":
    main()
