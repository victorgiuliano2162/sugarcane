#ifndef USE_ESPDL_BACKEND
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include "tflite_classifier.h"
#include "esp_heap_caps.h"
#include "esp_memory_utils.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#ifdef ENABLE_TFLM_PROFILER
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#endif

// ============================================================================
// [IMPLEMENTAÇÃO: HEADERS ESP-NN PARA SCRATCH EM SRAM E DUAL-CORE (v11)]
// ============================================================================
#include <esp_nn.h>
#include <esp_nn_multicore.h>

static const char* TAG = "TFLITE_CLASSIFIER";

// Taxonomia exata da v11 em ordem lexicográfica ASCII (6 classes)
static const int NUM_CLASSES = kModelNumClasses;
static const char* LABELS[kModelNumClasses] = {
    "BacterialBlights",
    "Healthy",
    "Mosaic",
    "RedRot",
    "Rust",
    "Yellow"
};

static uint8_t* model_buffer = nullptr;
static size_t s_model_size_bytes = 0;
static const tflite::Model* model = nullptr;

// Armazenamento alinhado para recriação segura via placement-new durante hot-swap
alignas(16) static uint8_t s_interpreter_storage[sizeof(tflite::MicroInterpreter)];
static tflite::MicroInterpreter* interpreter = nullptr;
static tflite::MicroMutableOpResolver<7> s_resolver;
static bool s_resolver_ready = false;

static TfLiteTensor* input_tensor = nullptr;
static TfLiteTensor* output_tensor = nullptr;

// Arena PSRAM dimensionada para comportar todas as 6 redes v11 (de 896 KB até 2304 KB em α=0.75@224)
static const size_t kTensorArenaSize = 2432 * 1024;
static uint8_t* tensor_arena = nullptr;
static size_t s_arena_used_bytes = 0;

static int s_input_width = 224;
static int s_input_height = 224;
static size_t s_input_bytes = 224 * 224 * 3;
static char s_active_model[96] = "model_mbnet_int8.tflite";

static char result_json[1536];
static char s_top_label[32] = "Healthy";
static float s_top_score = 0.95f;
static uint32_t s_last_inference_ms = 0;

static SemaphoreHandle_t s_classifier_mutex = nullptr;

#ifdef ENABLE_TFLM_PROFILER
class SugarcaneOpProfiler : public tflite::MicroProfilerInterface {
 public:
  static constexpr int kMaxEvents = 128;
  struct Event {
    const char* tag;
    int64_t start_us;
    int64_t dur_us;
  };
  Event events[kMaxEvents];
  int count = 0;

  void Reset() { count = 0; }

  uint32_t BeginEvent(const char* tag) override {
    if (count >= kMaxEvents) return (uint32_t)kMaxEvents;
    int idx = count++;
    events[idx].tag = tag;
    events[idx].start_us = esp_timer_get_time();
    events[idx].dur_us = 0;
    return (uint32_t)idx;
  }

  void EndEvent(uint32_t event_handle) override {
    if (event_handle < (uint32_t)kMaxEvents) {
      events[event_handle].dur_us = esp_timer_get_time() - events[event_handle].start_us;
    }
  }

  void DumpReport() const {
    int64_t total_us = 0;
    for (int i = 0; i < count; i++) total_us += events[i].dur_us;
    ESP_LOGI(TAG, "=== TFLM MICROPROFILER (%d ops, soma=%.2f ms) ===", count, total_us / 1000.0);
    for (int i = 0; i < count; i++) {
      ESP_LOGI(TAG, "OP[%02d] %-20s : %7lld us (%5.2f%%)",
               i, events[i].tag ? events[i].tag : "?",
               (long long)events[i].dur_us,
               total_us > 0 ? (100.0 * events[i].dur_us / total_us) : 0.0);
    }
    ESP_LOGI(TAG, "=== FIM TFLM MICROPROFILER ===");
  }
};
static SugarcaneOpProfiler s_op_profiler;
static int s_profiler_runs = 0;
#endif

// ============================================================================
// [IMPLEMENTAÇÃO: BUFFERS DEDICADOS EM SRAM INTERNA PARA TILE-BATCHING ESP-NN]
// Auditoria direta de esp_nn_conv_esp32s3.c e esp_nn_depthwise_conv_s8_esp32s3.c:
//   - Conv2D 1x1 OC-panel: 24 * max_in_ch + 16 KB + 64
//       * α=0.35 (336 ch): 23,94 KB | α=0.50 (480 ch): 27,31 KB | α=0.75 (720 ch): 32,94 KB
//   - DepthwiseConv2D 3x3 strip-tiling (3 linhas): 3 * padded_wd * ch + 16 (+ filtro alinhado)
//       * α=0.75 @ 192x192 (98 x 144): 42,64 KB (Core 1) / 41,36 KB (Core 0 worker)
//       * α=0.75 @ 224x224 (114 x 144): 49,39 KB (Core 1) / 48,11 KB (Core 0 worker)
// Pré-alocando 52 KB + 50 KB no boot (com fallbacks escalonados), TODAS as 6 redes v11
// operam 100% em SRAM Interna zero wait-states sem realocação nem queda para PSRAM.
// ============================================================================
static const size_t kPreferredSramCandidates[] = { 52 * 1024, 48 * 1024, 40 * 1024 };
static const int    kWorkerSramCandidates[]    = { 50 * 1024, 36 * 1024, 28 * 1024, 25 * 1024 };

static uint8_t* s_sram_scratch_buf = nullptr;
static size_t   s_sram_scratch_size = 0;
static size_t   s_worker_scratch_size = 0;
static bool     s_worker_scratch_in_sram = false;
static bool     s_sram_preallocated = false;

bool classifier_lock(uint32_t timeout_ms) {
    if (!s_classifier_mutex) return true;
    return xSemaphoreTake(s_classifier_mutex, pdMS_TO_TICKS(timeout_ms)) == pdTRUE;
}

void classifier_unlock() {
    if (s_classifier_mutex) {
        xSemaphoreGive(s_classifier_mutex);
    }
}

void classifier_enable_dual_core() {
#if defined(ARCH_ESP32_S3) && ESP_NN_DUAL_CORE_SUPPORTED
    if (!esp_nn_dual_core_active()) {
        esp_nn_dual_core_enable();
        ESP_LOGI(TAG, "[DUAL-CORE ESP-NN] Fork-Join ativado a partir do Core %d (worker no Core %d, ativo=%d)",
                 (int)xPortGetCoreID(), (xPortGetCoreID() == 0) ? 1 : 0, (int)esp_nn_dual_core_active());
    }
#endif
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
        ESP_LOGE(TAG, "Modelo nao encontrado em LittleFS: %s", full_path);
        return false;
    }

    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsize <= 0) {
        fclose(f);
        ESP_LOGE(TAG, "Arquivo de modelo invalido/vazio: %s", full_path);
        return false;
    }

    uint8_t* new_model_buf = (uint8_t*)heap_caps_malloc((size_t)fsize, MALLOC_CAP_SPIRAM);
    if (!new_model_buf) {
        fclose(f);
        ESP_LOGE(TAG, "Falha ao alocar %ld bytes na PSRAM para %s", fsize, full_path);
        return false;
    }

    size_t read_n = fread(new_model_buf, 1, (size_t)fsize, f);
    fclose(f);
    if (read_n != (size_t)fsize) {
        free(new_model_buf);
        ESP_LOGE(TAG, "Leitura incompleta do modelo %s (%u/%ld)", full_path, (unsigned)read_n, fsize);
        return false;
    }

    // Destroi interpretador anterior e libera buffer antigo antes de recriar
    if (interpreter) {
        interpreter->~MicroInterpreter();
        interpreter = nullptr;
    }
    if (model_buffer) {
        free(model_buffer);
        model_buffer = nullptr;
    }

    model_buffer = new_model_buf;
    s_model_size_bytes = (size_t)fsize;
    model = tflite::GetModel(model_buffer);
    if (!model) {
        ESP_LOGE(TAG, "FlatBuffer TFLite invalido em %s", full_path);
        return false;
    }

    memset(tensor_arena, 0, kTensorArenaSize);
#ifdef ENABLE_TFLM_PROFILER
    interpreter = new (s_interpreter_storage) tflite::MicroInterpreter(
        model, s_resolver, tensor_arena, kTensorArenaSize, nullptr, &s_op_profiler
    );
#else
    interpreter = new (s_interpreter_storage) tflite::MicroInterpreter(
        model, s_resolver, tensor_arena, kTensorArenaSize
    );
#endif

    if (interpreter->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "AllocateTensors() falhou para %s (arena=%u KB)", full_path, (unsigned)(kTensorArenaSize / 1024));
        return false;
    }

    input_tensor = interpreter->input(0);
    output_tensor = interpreter->output(0);
    s_arena_used_bytes = interpreter->arena_used_bytes();

    if (input_tensor && input_tensor->dims && input_tensor->dims->size >= 4) {
        s_input_height = input_tensor->dims->data[1];
        s_input_width  = input_tensor->dims->data[2];
        s_input_bytes  = input_tensor->bytes;
    }

    int out_classes = (output_tensor && output_tensor->dims && output_tensor->dims->size >= 2)
        ? output_tensor->dims->data[output_tensor->dims->size - 1]
        : NUM_CLASSES;
    if (out_classes != NUM_CLASSES) {
        ESP_LOGW(TAG, "Aviso: tensor de saida possui %d classes (firmware configurado para %d)", out_classes, NUM_CLASSES);
    }

    strncpy(s_active_model, rel_path, sizeof(s_active_model) - 1);
    s_active_model[sizeof(s_active_model) - 1] = '\0';

    ESP_LOGI(TAG, "[MODELO ATIVO] %s | %dx%dx3 (%u B) | Flash=%u KB | Arena usada=%u KB / %u KB",
             s_active_model, s_input_width, s_input_height, (unsigned)s_input_bytes,
             (unsigned)(s_model_size_bytes / 1024),
             (unsigned)(s_arena_used_bytes / 1024),
             (unsigned)(kTensorArenaSize / 1024));
    return true;
}

bool classifier_prealloc_sram() {
    if (s_sram_preallocated) return true;
    s_sram_preallocated = true;

#if defined(ARCH_ESP32_S3)
    const uint32_t sram_caps = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT | MALLOC_CAP_DMA;
    for (size_t sz : kPreferredSramCandidates) {
        s_sram_scratch_buf = (uint8_t*)heap_caps_aligned_alloc(16, sz, sram_caps);
        if (s_sram_scratch_buf) {
            s_sram_scratch_size = sz;
            break;
        }
    }

    if (s_sram_scratch_buf) {
        esp_nn_set_conv_preferred_scratch_buf_esp32s3(s_sram_scratch_buf, s_sram_scratch_size);
        esp_nn_set_depthwise_conv_preferred_scratch_buf_esp32s3(s_sram_scratch_buf, s_sram_scratch_size);
        ESP_LOGI(TAG, "[SRAM SCRATCH] Buffer preferencial esp-nn alocado na SRAM Interna: %u bytes (%u KB) @ %p",
                 (unsigned)s_sram_scratch_size, (unsigned)(s_sram_scratch_size / 1024), (void*)s_sram_scratch_buf);
    } else {
        ESP_LOGW(TAG, "[SRAM SCRATCH] Sem bloco contiguo na SRAM; usando fallback na tensor_arena (PSRAM)");
    }

#if ESP_NN_DUAL_CORE_SUPPORTED
    for (int wsz : kWorkerSramCandidates) {
        void* worker_sram = esp_nn_dual_core_scratch(wsz);
        if (worker_sram) {
            s_worker_scratch_size = (size_t)wsz;
            s_worker_scratch_in_sram = esp_ptr_internal(worker_sram);
            ESP_LOGI(TAG, "[SRAM DUAL-CORE] Scratch do worker pre-alocado: %d bytes (%d KB) @ %p (interna=%d)",
                     wsz, wsz / 1024, worker_sram, (int)s_worker_scratch_in_sram);
            break;
        }
    }
#endif
    ESP_LOGI(TAG, "[MEMORIA] SRAM Interna livre apos buffers esp-nn: %u bytes",
             (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
#endif
    return (s_sram_scratch_buf != nullptr);
}

bool classifier_init() {
    if (!s_classifier_mutex) {
        s_classifier_mutex = xSemaphoreCreateMutex();
    }

    classifier_prealloc_sram();

    if (!tensor_arena) {
        tensor_arena = (uint8_t*)heap_caps_malloc(kTensorArenaSize, MALLOC_CAP_SPIRAM);
        if (!tensor_arena) {
            ESP_LOGE(TAG, "Falha ao alocar tensor_arena (%u KB) na PSRAM!", (unsigned)(kTensorArenaSize / 1024));
            return false;
        }
    }

    if (!s_resolver_ready) {
        s_resolver.AddConv2D();
        s_resolver.AddDepthwiseConv2D();
        s_resolver.AddAdd();
        s_resolver.AddMean();
        s_resolver.AddFullyConnected();
        s_resolver.AddSoftmax();
        s_resolver.AddMaxPool2D();
        s_resolver_ready = true;
    }

    // Carrega modelo único ativo em /storage/model_mbnet_int8.tflite (Opção A: 1 modelo por vez)
    return load_model_locked("model_mbnet_int8.tflite");
}

bool classifier_switch_model(const char* rel_path) {
    if (!classifier_lock(15000)) {
        ESP_LOGE(TAG, "Timeout ao adquirir mutex para trocar modelo para %s", rel_path ? rel_path : "(null)");
        return false;
    }
    bool ok = load_model_locked(rel_path);
    classifier_unlock();
    return ok;
}

int8_t* classifier_get_input_ptr() {
    return input_tensor ? input_tensor->data.int8 : nullptr;
}

bool classifier_load_input_i8(const int8_t* src, size_t bytes) {
    if (!input_tensor || !input_tensor->data.int8 || !src || bytes != s_input_bytes) {
        return false;
    }
    memcpy(input_tensor->data.int8, src, bytes);
    return true;
}

int classifier_get_input_width() { return s_input_width; }
int classifier_get_input_height() { return s_input_height; }
size_t classifier_get_input_bytes() { return s_input_bytes; }

size_t classifier_get_model_size_bytes() { return s_model_size_bytes; }
size_t classifier_get_arena_used_bytes() { return s_arena_used_bytes; }
size_t classifier_get_arena_capacity_bytes() { return kTensorArenaSize; }
size_t classifier_get_sram_scratch_bytes() { return s_sram_scratch_size; }
size_t classifier_get_worker_scratch_bytes() { return s_worker_scratch_size; }
bool classifier_is_worker_scratch_in_sram() { return s_worker_scratch_in_sram; }
const char* classifier_get_active_model() { return s_active_model; }

bool classifier_run(uint32_t decode_time_ms, float chip_temp_c) {
    if (!interpreter || !output_tensor) {
        snprintf(result_json, sizeof(result_json), "{\"status\":\"erro\",\"mensagem\":\"Classificador nao inicializado\"}");
        return false;
    }

    // [IMPLEMENTAÇÃO: GARANTIA DE ATIVAÇÃO DUAL-CORE NO NÚCLEO DE INFERÊNCIA]
    if (!esp_nn_dual_core_active()) {
        classifier_enable_dual_core();
    }

    unsigned long start_time = esp_timer_get_time() / 1000;
#ifdef ENABLE_TFLM_PROFILER
    s_op_profiler.Reset();
#endif

    if (interpreter->Invoke() != kTfLiteOk) {
        snprintf(result_json, sizeof(result_json), "{\"status\":\"erro\",\"mensagem\":\"Falha no classificador\"}");
        return false;
    }

    unsigned long end_time = esp_timer_get_time() / 1000;
    s_last_inference_ms = (uint32_t)(end_time - start_time);
#ifdef ENABLE_TFLM_PROFILER
    if (s_profiler_runs < 3) {
        s_profiler_runs++;
        ESP_LOGI(TAG, "[PROFILER RUN %d] Total Invoke=%lu ms", s_profiler_runs, s_last_inference_ms);
        s_op_profiler.DumpReport();
    }
#endif

    size_t psram_free = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    size_t sram_free  = heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    size_t sram_min   = heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);

    int written = snprintf(result_json, sizeof(result_json),
        "{\"status\":\"sucesso\",\"decode_ms\":%lu,\"inferencia_ms\":%lu,\"chip_temp_c\":%.1f,"
        "\"model\":\"%s\",\"input_w\":%d,\"input_h\":%d,"
        "\"model_bytes\":%u,\"arena_used_bytes\":%u,"
        "\"sram_scratch_bytes\":%u,\"worker_scratch_bytes\":%u,\"worker_scratch_in_sram\":%s,"
        "\"psram_free_bytes\":%u,\"sram_free_bytes\":%u,\"sram_min_free_bytes\":%u,"
        "\"resultados\":[",
        (unsigned long)decode_time_ms,
        (unsigned long)s_last_inference_ms,
        chip_temp_c,
        s_active_model,
        s_input_width,
        s_input_height,
        (unsigned)s_model_size_bytes,
        (unsigned)s_arena_used_bytes,
        (unsigned)s_sram_scratch_size,
        (unsigned)s_worker_scratch_size,
        s_worker_scratch_in_sram ? "true" : "false",
        (unsigned)psram_free,
        (unsigned)sram_free,
        (unsigned)sram_min);

    float out_scale = output_tensor->params.scale;
    int out_zero_point = output_tensor->params.zero_point;

    s_top_score = -1.0f;

    for (int ix = 0; ix < NUM_CLASSES; ix++) {
        int8_t raw_val = output_tensor->data.int8[ix];
        float score = (float)(raw_val - out_zero_point) * out_scale;
        if (score < 0.0f) score = 0.0f;
        if (score > 1.0f) score = 1.0f;

        if (score > s_top_score) {
            s_top_score = score;
            strncpy(s_top_label, LABELS[ix], sizeof(s_top_label) - 1);
            s_top_label[sizeof(s_top_label) - 1] = '\0';
        }

        written += snprintf(result_json + written, sizeof(result_json) - written,
            "{\"label\":\"%s\",\"score\":%.4f}%s",
            LABELS[ix], score, (ix < NUM_CLASSES - 1) ? "," : "");
    }
    snprintf(result_json + written, sizeof(result_json) - written, "]}");
    return true;
}

const char* classifier_get_top_label() {
    return s_top_label;
}

float classifier_get_top_score() {
    return s_top_score;
}

uint32_t classifier_get_last_inference_ms() {
    return s_last_inference_ms;
}

const char* classifier_get_json_results() {
    return result_json;
}
#endif // !USE_ESPDL_BACKEND
