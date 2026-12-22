#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sys/stat.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "esp_timer.h"
#include "esp_littlefs.h"
#include "esp_wifi.h"
#include "nvs_flash.h"
#include "esp_log.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "driver/temperature_sensor.h"
#include "image_processor.h"
#include "wifi_setup.h"
#include "tflite_classifier.h"
#include "web_server.h"
#include "gps_neo6m.h"

static const char* TAG = "MAIN";

// Tamanho máximo do tensor de entrada suportado no Double Buffer PSRAM (224 x 224 x 3 = 150.528 bytes)
static const size_t MAX_TENSOR_SIZE = kMaxModelTensorBytes;

struct DecodedJob {
    int8_t* tensor_buf;
    size_t tensor_bytes;
    uint32_t decode_time_ms;
    bool decode_ok;
    int ws_fd;
};

QueueHandle_t inference_queue;          // Fila de requisições brutas recebidas via WebSocket
static QueueHandle_t decoded_queue;     // Fila de frames decodificados para inferência
static QueueHandle_t free_tensor_queue; // Pool de Double Buffer na PSRAM

static temperature_sensor_handle_t s_temp_sensor = NULL;
static uint32_t s_inspection_counter = 0;
static float s_last_fps = 0.0f;
static SemaphoreHandle_t s_csv_mutex = NULL;
static const char* CSV_LOG_PATH = "/storage/inspections.csv";
static volatile bool s_benchmark_mode = false;
static volatile bool s_pipeline_busy = false;
static const uint32_t kTelemetryIntervalMs = 5000;

void set_benchmark_mode(bool enabled) {
    s_benchmark_mode = enabled;
    ESP_LOGI(TAG, "Modo Benchmark (sem gravacao LittleFS): %s", enabled ? "ATIVADO" : "DESATIVADO");
}

bool get_benchmark_mode() {
    return s_benchmark_mode;
}

bool csv_lock(TickType_t timeout) {
    if (!s_csv_mutex) return false;
    return xSemaphoreTake(s_csv_mutex, timeout) == pdTRUE;
}

void csv_unlock() {
    if (s_csv_mutex) {
        xSemaphoreGive(s_csv_mutex);
    }
}

void csv_clear_history() {
    if (csv_lock(pdMS_TO_TICKS(2000))) {
        FILE* f = fopen(CSV_LOG_PATH, "w");
        if (f) {
            fputs("id,timestamp_epoch,lat,lon,alt_m,class_name,confidence,chip_temp_c,inference_ms,decode_ms\n", f);
            fclose(f);
        }
        s_inspection_counter = 0;
        csv_unlock();
    }
}

static void init_littlefs() {
    esp_vfs_littlefs_conf_t conf = {
        .base_path = "/storage",
        .partition_label = "storage",
        .format_if_mount_failed = false,
        .dont_mount = false
    };
    esp_err_t err = esp_vfs_littlefs_register(&conf);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Falha ao montar LittleFS: %s", esp_err_to_name(err));
    } else {
        ESP_LOGI(TAG, "LittleFS montado com sucesso em /storage");
    }
}

static void init_temp_sensor() {
    temperature_sensor_config_t config = TEMPERATURE_SENSOR_CONFIG_DEFAULT(10, 80);
    if (temperature_sensor_install(&config, &s_temp_sensor) == ESP_OK) {
        temperature_sensor_enable(s_temp_sensor);
        ESP_LOGI(TAG, "Sensor termico interno ativado com sucesso.");
    }
}

static float get_chip_temperature() {
    float temp = 0.0f;
    if (s_temp_sensor) {
        temperature_sensor_get_celsius(s_temp_sensor, &temp);
    }
    return temp;
}

static void init_csv_log() {
    if (!csv_lock(pdMS_TO_TICKS(2000))) return;
    struct stat st;
    if (stat(CSV_LOG_PATH, &st) != 0) {
        FILE* f = fopen(CSV_LOG_PATH, "w");
        if (f) {
            fputs("id,timestamp_epoch,lat,lon,alt_m,class_name,confidence,chip_temp_c,inference_ms,decode_ms\n", f);
            fclose(f);
            ESP_LOGI(TAG, "Arquivo de log CSV criado: %s", CSV_LOG_PATH);
        }
    } else {
        // Recupera contagem de inspeções já gravadas para não reiniciar os IDs
        FILE* f = fopen(CSV_LOG_PATH, "r");
        if (f) {
            char line[128];
            uint32_t lines = 0;
            while (fgets(line, sizeof(line), f)) {
                if (lines > 0 && strlen(line) > 5) {
                    s_inspection_counter++;
                }
                lines++;
            }
            fclose(f);
            ESP_LOGI(TAG, "CSV existente recuperado com %lu inspeções prévias.", s_inspection_counter);
        }
    }
    csv_unlock();
}

static uint32_t get_current_timestamp() {
    time_t now = time(nullptr);
    if (now > 1700000000) {
        return (uint32_t)now;
    }
    return (uint32_t)(esp_timer_get_time() / 1000000);
}

static uint32_t log_inspection(const char* class_name, float confidence, uint32_t decode_ms, uint32_t inf_ms, float temp, double lat, double lon, float alt) {
    uint32_t current_id = 0;
    if (csv_lock(pdMS_TO_TICKS(2000))) {
        s_inspection_counter++;
        current_id = s_inspection_counter;
        uint32_t epoch = get_current_timestamp();

        FILE* f = fopen(CSV_LOG_PATH, "a");
        if (f) {
            fprintf(f, "%lu,%lu,%.6f,%.6f,%.1f,%s,%.4f,%.1f,%lu,%lu\n",
                current_id, epoch, lat, lon, alt, class_name, confidence, temp, inf_ms, decode_ms);
            fclose(f);
        }
        csv_unlock();
    }
    return current_id;
}

// ==============================================================
// Task 1: Decodificação JPEG (Core 0 - junto com Wi-Fi/LwIP)
// ==============================================================
void decode_task(void* pvParameters) {
    InferenceRequest req;
    while (true) {
        if (xQueueReceive(inference_queue, &req, portMAX_DELAY)) {
            int8_t* tensor_buf = nullptr;
            // Obtém um buffer livre do pool na Octal PSRAM
            xQueueReceive(free_tensor_queue, &tensor_buf, portMAX_DELAY);

            int target_w = classifier_get_input_width();
            int target_h = classifier_get_input_height();
            size_t expected_bytes = (size_t)target_w * (size_t)target_h * 3;

            unsigned long start_decode = esp_timer_get_time() / 1000;
            bool decode_ok = process_jpeg(req.image_buffer, req.image_size, tensor_buf, target_w, target_h);
            unsigned long decode_time = (esp_timer_get_time() / 1000) - start_decode;

            // Libera o JPEG bruto da memória imediatamente
            free(req.image_buffer);

            DecodedJob job = {
                .tensor_buf = tensor_buf,
                .tensor_bytes = expected_bytes,
                .decode_time_ms = (uint32_t)decode_time,
                .decode_ok = decode_ok,
                .ws_fd = req.ws_fd
            };

            // Envia para o Core 1 processar a inferência
            xQueueSend(decoded_queue, &job, portMAX_DELAY);
        }
    }
}

// ==============================================================
// Task 2: Inferência TensorFlow Lite Micro (Core 1 + Fork-Join Dual-Core)
// ==============================================================
void inference_task(void* pvParameters) {
    // Chamado a partir do Core 1 para que o esp-nn crie 'esp_nn_worker' fixado no Core 0
    classifier_enable_dual_core();

    DecodedJob job;
    while (true) {
        if (xQueueReceive(decoded_queue, &job, portMAX_DELAY)) {
            if (job.decode_ok) {
                s_pipeline_busy = true;
                float temp = get_chip_temperature();
                bool run_ok = false;
                if (classifier_lock(10000)) {
                    size_t model_in_bytes = classifier_get_input_bytes();
                    int8_t* in_ptr = classifier_get_input_ptr();
                    if (in_ptr && job.tensor_bytes == model_in_bytes) {
                        memcpy(in_ptr, job.tensor_buf, model_in_bytes);
                        xQueueSend(free_tensor_queue, &job.tensor_buf, portMAX_DELAY);
                        // Inferência acelerada com SIMD + SRAM Scratch + Fork-Join Dual-Core
                        run_ok = classifier_run(job.decode_time_ms, temp);
                    } else {
                        xQueueSend(free_tensor_queue, &job.tensor_buf, portMAX_DELAY);
                        ESP_LOGW(TAG, "Frame descartado por troca de resolucao em voo (%u vs %u B)",
                                 (unsigned)job.tensor_bytes, (unsigned)model_in_bytes);
                    }
                    classifier_unlock();
                } else {
                    xQueueSend(free_tensor_queue, &job.tensor_buf, portMAX_DELAY);
                }
                s_pipeline_busy = false;

                if (!run_ok) {
                    web_server_send_ws_text(job.ws_fd, "{\"status\":\"erro\",\"mensagem\":\"Falha ou troca de modelo durante inferencia\"}");
                    continue;
                }

                // Coleta resultados top-1
                const char* top_class = classifier_get_top_label();
                float top_score = classifier_get_top_score();
                uint32_t inf_ms = classifier_get_last_inference_ms();
                uint32_t total_ms = job.decode_time_ms + inf_ms;
                if (total_ms > 0) {
                    s_last_fps = 1000.0f / (float)total_ms;
                }

                // Coleta coordenadas reais do receptor GPS NEO-6M (ou 0.0 quando sem fix)
                GpsState gps = {};
                gps_get_state(&gps);

                // Registra no arquivo de auditoria CSV sob mutex (pula em benchmark_mode para evitar desgaste/jitter no LittleFS)
                uint32_t insp_id = s_benchmark_mode
                    ? ++s_inspection_counter
                    : log_inspection(top_class, top_score, job.decode_time_ms, inf_ms, temp, gps.lat, gps.lon, gps.alt_m);

                // Responde ao cliente direto que enviou a foto
                web_server_send_ws_text(job.ws_fd, classifier_get_json_results());

                // Broadcast do evento de diagnóstico formatado para todos os dashboards conectados
                char event_json[384];
                snprintf(event_json, sizeof(event_json),
                    "{\"type\":\"diagnosis\",\"id\":%lu,\"timestamp\":%lu,\"class_name\":\"%s\","
                    "\"confidence\":%.4f,\"anomaly_alert\":%s,\"lat\":%.6f,\"lon\":%.6f,\"alt_m\":%.1f,"
                    "\"timing\":{\"decode_ms\":%lu,\"inference_ms\":%lu,\"total_chip_ms\":%lu}}",
                    (unsigned long)insp_id,
                    (unsigned long)get_current_timestamp(),
                    top_class,
                    top_score,
                    (strcmp(top_class, kHealthyClassLabel) != 0 && strcmp(top_class, "Healthy Leaves") != 0) ? "true" : "false",
                    gps.lat, gps.lon, gps.alt_m,
                    (unsigned long)job.decode_time_ms,
                    (unsigned long)inf_ms,
                    (unsigned long)total_ms
                );
                web_server_broadcast_ws_text(event_json);

                if (temp > 75.0f) {
                    ESP_LOGW(TAG, "Alerta termico: %.1f C (> 75 C). Aplicando resfriamento preventivo.", temp);
                    vTaskDelay(pdMS_TO_TICKS(250));
                }
            } else {
                xQueueSend(free_tensor_queue, &job.tensor_buf, portMAX_DELAY);
                web_server_send_ws_text(job.ws_fd, "{\"status\":\"erro\",\"mensagem\":\"Falha ao ler JPEG\"}");
            }
        }
    }
}

// ==============================================================
// Task 3: Telemetria Oportunista Assíncrona (Core 0 - Prioridade 1)
// Executa apenas quando há folga no Core 0 e o pipeline de IA está ocioso.
// ==============================================================
void telemetry_task(void* pvParameters) {
    char json_buf[384];
    while (true) {
        vTaskDelay(pdMS_TO_TICKS(kTelemetryIntervalMs));

        if (!web_server_has_ws_clients() || s_benchmark_mode || s_pipeline_busy) {
            continue;
        }
        if ((inference_queue && uxQueueMessagesWaiting(inference_queue) > 0) ||
            (decoded_queue && uxQueueMessagesWaiting(decoded_queue) > 0)) {
            continue;
        }

        uint32_t uptime_s = (uint32_t)(esp_timer_get_time() / 1000000);
        float temp_c = get_chip_temperature();
        bool thermal_alert = (temp_c > 75.0f);
        size_t psram_free = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
        size_t sram_free = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
        const char* mode = wifi_get_mode_str();
        int8_t rssi = wifi_get_rssi();
        GpsState gps = {};
        gps_get_state(&gps);

        snprintf(json_buf, sizeof(json_buf),
            "{\"type\":\"telemetry\",\"uptime_s\":%lu,\"chip_temp_c\":%.1f,\"thermal_alert\":%s,\"cpu_freq_mhz\":240,"
            "\"sram_free_bytes\":%u,\"psram_free_bytes\":%u,\"wifi_mode\":\"%s\",\"rssi_dbm\":%d,"
            "\"fps_throughput\":%.2f,\"gps\":{\"fix\":%s,\"satellites\":%u,\"lat\":%.6f,\"lon\":%.6f,\"alt_m\":%.1f}}",
            (unsigned long)uptime_s, temp_c, thermal_alert ? "true" : "false",
            (unsigned int)sram_free, (unsigned int)psram_free, mode, (int)rssi,
            s_last_fps, gps.fix ? "true" : "false", (unsigned int)gps.satellites, gps.lat, gps.lon, gps.alt_m
        );

        web_server_broadcast_ws_text(json_buf);
    }
}

extern "C" void app_main() {
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    s_csv_mutex = xSemaphoreCreateMutex();

    init_littlefs();
    init_temp_sensor();
    init_csv_log();
    gps_neo6m_init();
    
    // Pré-aloca buffers esp-nn em SRAM interna ANTES do Wi-Fi/LwIP para garantir blocos contíguos
    classifier_prealloc_sram();

    wifi_init_auto();

    if (classifier_init()) {
        inference_queue = xQueueCreate(5, sizeof(InferenceRequest));
        decoded_queue = xQueueCreate(2, sizeof(DecodedJob));
        free_tensor_queue = xQueueCreate(2, sizeof(int8_t*));

        // Prealoca Double Buffer de tensores (2x 150,5 KB para suportar até 224x224x3) na Octal PSRAM
        for (int i = 0; i < 2; i++) {
            int8_t* buf = (int8_t*)heap_caps_malloc(MAX_TENSOR_SIZE, MALLOC_CAP_SPIRAM);
            if (!buf) {
                ESP_LOGE(TAG, "Falha ao alocar buffer de tensor na PSRAM!");
            }
            xQueueSend(free_tensor_queue, &buf, portMAX_DELAY);
        }


        // Afinidade fixa validada empiricamente (05/12/2026): vence SMP livre por 11,7% a 13,3%.
        // Stacks dimensionadas via Suite T6 (M2.3) com folga >= 40% sobre o pico real.
        // Core 0: Descompressão JPEG (Prioridade 5)
        xTaskCreatePinnedToCore(decode_task, "decode_task", 5120, NULL, 5, NULL, 0);

        // Core 1: Rede Neural TFLite Micro (Prioridade 5)
        xTaskCreatePinnedToCore(inference_task, "inference_task", 6144, NULL, 5, NULL, 1);

        // Core 0: Telemetria Oportunista (Prioridade 1 - só roda quando ocioso)
        xTaskCreatePinnedToCore(telemetry_task, "telemetry_task", 4096, NULL, 1, NULL, 0);

        web_server_start();
        ESP_LOGI(TAG, "Pipeline assincrono Dual-Core com Dashboard Web e Telemetria iniciado com sucesso!");
    }
}
