#ifdef USE_ESPDL_BACKEND
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <map>
#include <string>
#include "tflite_classifier.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "dl_model_base.hpp"

static const char* TAG = "ESPDL_CLASSIFIER";

static const int NUM_CLASSES = kModelNumClasses;
static const char* LABELS[kModelNumClasses] = {
    "BacterialBlights",
    "Healthy",
    "Mosaic",
    "RedRot",
    "Rust",
    "Yellow"
};

static dl::Model* s_model = nullptr;
static dl::TensorBase* s_input_tensor = nullptr;
static dl::TensorBase* s_output_tensor = nullptr;

static size_t s_model_size_bytes = 0;
static int s_input_width = 192;
static int s_input_height = 192;
static size_t s_input_bytes = 192 * 192 * 3;
static char s_active_model[96] = "model_mbnet_int8.espdl";

static char result_json[1536];
static char s_top_label[32] = "Healthy";
static float s_top_score = 0.0f;
static uint32_t s_last_inference_ms = 0;

static SemaphoreHandle_t s_classifier_mutex = nullptr;

bool classifier_lock(uint32_t timeout_ms) {
    if (!s_classifier_mutex) return true;
    return xSemaphoreTake(s_classifier_mutex, pdMS_TO_TICKS(timeout_ms)) == pdTRUE;
}

void classifier_unlock() {
    if (s_classifier_mutex) xSemaphoreGive(s_classifier_mutex);
}

void classifier_enable_dual_core() {
    // ESP-DL gerencia execucao dual-core internamente via RUNTIME_MODE_MULTI_CORE
}

bool classifier_prealloc_sram() {
    return true;
}

static bool load_model_locked(const char* rel_path) {
    if (!rel_path || rel_path[0] == '\0') return false;

    char full_path[128];
    if (strncmp(rel_path, "/storage/", 9) == 0) {
        snprintf(full_path, sizeof(full_path), "%s", rel_path);
    } else {
        snprintf(full_path, sizeof(full_path), "/storage/%s", rel_path);
    }

    FILE* f = fopen(full_path, "rb");
    if (!f) {
        ESP_LOGE(TAG, "Modelo ESP-DL nao encontrado em LittleFS: %s", full_path);
        return false;
    }
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fclose(f);
    if (fsize <= 0) {
        ESP_LOGE(TAG, "Arquivo ESP-DL invalido: %s", full_path);
        return false;
    }

    if (s_model) {
        delete s_model;
        s_model = nullptr;
        s_input_tensor = nullptr;
        s_output_tensor = nullptr;
    }

    // Verifica maior bloco contiguo de SRAM interna para alocar tensores quentes com folga >= 24 KB
    size_t largest_sram = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    int internal_budget = (largest_sram >= 48 * 1024) ? (24 * 1024) : 0;
    ESP_LOGI(TAG, "[ESP-DL MEM] Maior bloco SRAM livre=%u B -> budget interno=%d B",
             (unsigned)largest_sram, internal_budget);
    s_model = new dl::Model(full_path, fbs::MODEL_LOCATION_IN_SDCARD, internal_budget, dl::MEMORY_MANAGER_GREEDY, nullptr, true);
    if (!s_model) {
        ESP_LOGE(TAG, "Falha ao instanciar dl::Model para %s", full_path);
        return false;
    }

    auto inputs = s_model->get_inputs();
    auto outputs = s_model->get_outputs();
    if (inputs.empty() || outputs.empty()) {
        ESP_LOGE(TAG, "Modelo ESP-DL sem tensores de entrada/saida validos!");
        return false;
    }
    s_input_tensor = inputs.begin()->second;
    s_output_tensor = outputs.begin()->second;
    s_model_size_bytes = (size_t)fsize;

    if (s_input_tensor && s_input_tensor->shape.size() >= 4) {
        // ESP-DL usa NHWC [1, H, W, C]; o decoder sempre entrega int8_t [H*W*3]
        s_input_height = s_input_tensor->shape[1];
        s_input_width  = s_input_tensor->shape[2];
        s_input_bytes  = (size_t)s_input_width * (size_t)s_input_height * 3;
    }

    strncpy(s_active_model, rel_path, sizeof(s_active_model) - 1);
    s_active_model[sizeof(s_active_model) - 1] = '\0';

    ESP_LOGI(TAG, "[ESP-DL ATIVO] %s | %dx%dx3 (in_dtype=%d exp=%d) | Flash=%u KB | Out dtype=%d exp=%d",
             s_active_model, s_input_width, s_input_height,
             s_input_tensor ? (int)s_input_tensor->dtype : -1,
             s_input_tensor ? (int)s_input_tensor->exponent : 0,
             (unsigned)(s_model_size_bytes / 1024),
             s_output_tensor ? (int)s_output_tensor->dtype : -1,
             s_output_tensor ? (int)s_output_tensor->exponent : 0);
    return true;
}

bool classifier_init() {
    if (!s_classifier_mutex) {
        s_classifier_mutex = xSemaphoreCreateMutex();
    }
    return load_model_locked("model_mbnet_int8.espdl");
}

bool classifier_switch_model(const char* rel_path) {
    if (!classifier_lock(15000)) return false;
    bool ok = load_model_locked(rel_path);
    classifier_unlock();
    return ok;
}

int8_t* classifier_get_input_ptr() {
    return s_input_tensor ? (int8_t*)s_input_tensor->get_element_ptr() : nullptr;
}

bool classifier_load_input_i8(const int8_t* src, size_t bytes) {
    if (!s_input_tensor || !src || bytes != s_input_bytes) {
        return false;
    }
    if (s_input_tensor->dtype == dl::DATA_TYPE_INT8) {
        memcpy(s_input_tensor->get_element_ptr(), src, bytes);
        return true;
    }
    if (s_input_tensor->dtype == dl::DATA_TYPE_INT16) {
        int16_t* dst = (int16_t*)s_input_tensor->get_element_ptr();
        // src representa x = v * 2^(-7); tensor ESP-DL representa x = q * 2^(exp)
        // Logo q = v * 2^(-7 - exp).
        int shift = -7 - (int)s_input_tensor->exponent;
        if (shift >= 0 && shift < 16) {
            for (size_t i = 0; i < bytes; i++) {
                int32_t q = ((int32_t)src[i]) << shift;
                if (q > 32767) q = 32767;
                if (q < -32768) q = -32768;
                dst[i] = (int16_t)q;
            }
        } else if (shift < 0 && shift > -16) {
            int rshift = -shift;
            for (size_t i = 0; i < bytes; i++) {
                dst[i] = (int16_t)(((int32_t)src[i]) >> rshift);
            }
        } else {
            float sc = DL_SCALE((int)s_input_tensor->exponent);
            float inv = (sc > 0.0f) ? (1.0f / (128.0f * sc)) : 0.0f;
            for (size_t i = 0; i < bytes; i++) {
                int32_t q = (int32_t)lrintf((float)src[i] * inv);
                if (q > 32767) q = 32767;
                if (q < -32768) q = -32768;
                dst[i] = (int16_t)q;
            }
        }
        return true;
    }
    if (s_input_tensor->dtype == dl::DATA_TYPE_FLOAT) {
        float* dst = (float*)s_input_tensor->get_element_ptr();
        for (size_t i = 0; i < bytes; i++) {
            dst[i] = (float)src[i] / 128.0f;
        }
        return true;
    }
    ESP_LOGE(TAG, "Tipo de entrada ESP-DL nao suportado: %d", (int)s_input_tensor->dtype);
    return false;
}

int classifier_get_input_width() { return s_input_width; }
int classifier_get_input_height() { return s_input_height; }
size_t classifier_get_input_bytes() { return s_input_bytes; }

size_t classifier_get_model_size_bytes() { return s_model_size_bytes; }
size_t classifier_get_arena_used_bytes() { return 0; }
size_t classifier_get_arena_capacity_bytes() { return 0; }
size_t classifier_get_sram_scratch_bytes() { return 0; }
size_t classifier_get_worker_scratch_bytes() { return 0; }
bool classifier_is_worker_scratch_in_sram() { return true; }
const char* classifier_get_active_model() { return s_active_model; }

bool classifier_run(uint32_t decode_time_ms, float chip_temp_c) {
    if (!s_model || !s_output_tensor) {
        snprintf(result_json, sizeof(result_json), "{\"status\":\"erro\",\"mensagem\":\"ESP-DL nao inicializado\"}");
        return false;
    }

    int64_t t0 = esp_timer_get_time();
    s_model->run(dl::RUNTIME_MODE_MULTI_CORE);
    int64_t t1 = esp_timer_get_time();
    s_last_inference_ms = (uint32_t)((t1 - t0) / 1000);

    float scores[NUM_CLASSES];
    if (s_output_tensor->dtype == dl::DATA_TYPE_FLOAT) {
        const float* out_f = (const float*)s_output_tensor->get_element_ptr();
        for (int ix = 0; ix < NUM_CLASSES; ix++) scores[ix] = out_f[ix];
    } else if (s_output_tensor->dtype == dl::DATA_TYPE_INT8) {
        const int8_t* out_i8 = (const int8_t*)s_output_tensor->get_element_ptr();
        float sc = DL_SCALE((int)s_output_tensor->exponent);
        for (int ix = 0; ix < NUM_CLASSES; ix++) scores[ix] = out_i8[ix] * sc;
    } else if (s_output_tensor->dtype == dl::DATA_TYPE_INT16) {
        const int16_t* out_i16 = (const int16_t*)s_output_tensor->get_element_ptr();
        float sc = DL_SCALE((int)s_output_tensor->exponent);
        for (int ix = 0; ix < NUM_CLASSES; ix++) scores[ix] = out_i16[ix] * sc;
    } else {
        for (int ix = 0; ix < NUM_CLASSES; ix++) scores[ix] = 0.0f;
    }

    s_top_score = -1.0f;
    int written = snprintf(
        result_json, sizeof(result_json),
        "{\"status\":\"sucesso\",\"backend\":\"esp-dl\",\"modelo\":\"%s\",\"input_w\":%d,\"input_h\":%d,"
        "\"decode_ms\":%lu,\"inferencia_ms\":%lu,\"temperatura_c\":%.1f,\"resultados\":[",
        s_active_model, s_input_width, s_input_height,
        (unsigned long)decode_time_ms, (unsigned long)s_last_inference_ms, chip_temp_c
    );

    for (int ix = 0; ix < NUM_CLASSES; ix++) {
        float sc = scores[ix];
        if (sc < 0.0f) sc = 0.0f;
        if (sc > 1.0f) sc = 1.0f;
        if (sc > s_top_score) {
            s_top_score = sc;
            strncpy(s_top_label, LABELS[ix], sizeof(s_top_label) - 1);
            s_top_label[sizeof(s_top_label) - 1] = '\0';
        }
        written += snprintf(
            result_json + written, sizeof(result_json) - written,
            "{\"label\":\"%s\",\"score\":%.4f}%s",
            LABELS[ix], sc, (ix < NUM_CLASSES - 1) ? "," : ""
        );
    }
    snprintf(result_json + written, sizeof(result_json) - written, "]}");
    return true;
}

const char* classifier_get_top_label() { return s_top_label; }
float classifier_get_top_score() { return s_top_score; }
uint32_t classifier_get_last_inference_ms() { return s_last_inference_ms; }
const char* classifier_get_json_results() { return result_json; }
#endif // USE_ESPDL_BACKEND
