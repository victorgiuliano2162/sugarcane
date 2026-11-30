# Relatório de Paridade Silício (ESP32-S3 N16R8) vs. PC (Python TFLite) — Modelos `v11`

**Data:** 2026-11-29 17:41:04  
**Host ESP32-S3:** `192.168.1.94` | **Runtime PC:** `ai_edge_litert.interpreter`  
**Amostra:** `60` imagens estratificadas de `D1` (`10`/classe), transcodificadas para Baseline JPEG (`SOF0`) antes do envio.  

---

| Modelo `v11` | Res. | Match Top-1 (PC ↔ ESP32) | Acc PC (%) | Acc ESP32 (%) | MAE Prob. Médio | MAE Máx. | Inf. Média | Dec. Média | Arena Real | Worker SRAM Interna? |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV2 α=0.35 @ 192×192** | `192×192` | **95.00%** (57/60) | 91.67% | 90.00% | `0.0179` | `0.1569` | `405.6 ms` | `157.7 ms` | `642 KB` | `Sim` |
| **MobileNetV2 α=0.50 @ 192×192** | `192×192` | **98.33%** (59/60) | 90.00% | 91.67% | `0.0119` | `0.0680` | `526.5 ms` | `157.8 ms` | `659 KB` | `Sim` |
| **MobileNetV2 α=0.75 @ 192×192** | `192×192` | **95.00%** (57/60) | 90.00% | 91.67% | `0.0180` | `0.2094` | `955.8 ms` | `157.6 ms` | `1231 KB` | `Sim` |
| **MobileNetV2 α=0.35 @ 224×224** | `224×224` | **95.00%** (57/60) | 98.33% | 93.33% | `0.0168` | `0.2218` | `552.3 ms` | `199.3 ms` | `838 KB` | `Sim` |
| **MobileNetV2 α=0.50 @ 224×224** | `224×224` | **95.00%** (57/60) | 96.67% | 95.00% | `0.0144` | `0.1099` | `716.9 ms` | `199.2 ms` | `867 KB` | `Sim` |
| **MobileNetV2 α=0.75 @ 224×224** | `224×224` | **98.33%** (59/60) | 93.33% | 95.00% | `0.0118` | `0.1764` | `1303.0 ms` | `199.3 ms` | `1617 KB` | `Sim` |
