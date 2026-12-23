#include "web_server.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#include "esp_http_server.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_wifi_types.h"
#include "cJSON.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#if defined(CONFIG_HEAP_TASK_TRACKING) && CONFIG_HEAP_TASK_TRACKING
#include "esp_heap_task_info.h"
#endif
#include "wifi_setup.h"
#include "tflite_classifier.h"

#ifndef CONFIG_SUGARCANE_WS_AUTH_TOKEN
#define CONFIG_SUGARCANE_WS_AUTH_TOKEN "sugarcane"
#endif

static const char* TAG = "WEB_SERVER";
extern QueueHandle_t inference_queue;
extern bool csv_lock(TickType_t timeout);
extern void csv_unlock();
extern void csv_clear_history();
extern void set_benchmark_mode(bool enabled);
extern bool get_benchmark_mode();
static httpd_handle_t server = NULL;
static SemaphoreHandle_t s_ws_mutex = NULL;

struct WsWorkItem {
    httpd_handle_t hd;
    int fd;
    char* payload;
    size_t len;
};

static esp_err_t stream_file_chunks(httpd_req_t *req, FILE *f) {
    const size_t kChunkSize = 2048;
    char* chunk = (char*)heap_caps_malloc(kChunkSize, MALLOC_CAP_SPIRAM);
    if (!chunk) {
        chunk = (char*)malloc(kChunkSize);
    }
    if (!chunk) {
        ESP_LOGE(TAG, "Falha ao alocar buffer de streaming (%u bytes)", (unsigned)kChunkSize);
        httpd_resp_send_500(req);
        return ESP_ERR_NO_MEM;
    }

    size_t read_bytes = 0;
    esp_err_t err = ESP_OK;
    while ((read_bytes = fread(chunk, 1, kChunkSize, f)) > 0) {
        err = httpd_resp_send_chunk(req, chunk, read_bytes);
        if (err != ESP_OK) {
            break;
        }
    }
    if (err == ESP_OK) {
        httpd_resp_send_chunk(req, NULL, 0);
    }

    free(chunk);
    return err;
}

// Fallback HTML caso LittleFS não contenha os assets
static const char FALLBACK_INDEX_HTML[] = R"rawliteral(<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8">
  <title>Sugarcane AI — ESP32-S3</title>
  <style>
    body { background: #0b0f19; color: #f8fafc; font-family: sans-serif; display: flex; align-items: center; justify-content: center; min-height: 100vh; margin: 0; }
    .card { background: #151d2f; border: 1px solid #22304d; border-radius: 12px; padding: 24px; text-align: center; max-width: 480px; }
    h1 { color: #10b981; margin-bottom: 8px; font-size: 1.5rem; }
    p { color: #94a3b8; font-size: 0.9rem; line-height: 1.5; }
    .btn { display: inline-block; background: #10b981; color: #042f2e; padding: 10px 18px; border-radius: 8px; font-weight: bold; text-decoration: none; margin-top: 16px; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Sugarcane AI Dashboard</h1>
    <p>O firmware está ativo e operando em modo dual-core.</p>
    <p>Para visualizar a interface completa em Vue.js 3 com mapas Leaflet, execute <code>pio run -t uploadfs</code> para gravar os assets comprimidos na partição LittleFS.</p>
    <a href="/api/status" class="btn">Ver Status da API</a>
  </div>
</body>
</html>)rawliteral";

// ==============================================================
// Handler: GET / (Serve index.html.gz do LittleFS com fallback)
// ==============================================================
static esp_err_t index_handler(httpd_req_t *req) {
    const char* gz_path = "/storage/www/index.html.gz";
    const char* raw_path = "/storage/www/index.html";

    FILE* f = fopen(gz_path, "rb");
    bool is_gzip = true;
    if (!f) {
        f = fopen(raw_path, "rb");
        is_gzip = false;
    }

    if (!f) {
        ESP_LOGW(TAG, "index.html não encontrado no LittleFS. Servindo fallback embutido.");
        httpd_resp_set_type(req, "text/html; charset=utf-8");
        return httpd_resp_send(req, FALLBACK_INDEX_HTML, HTTPD_RESP_USE_STRLEN);
    }

    httpd_resp_set_type(req, "text/html; charset=utf-8");
    if (is_gzip) {
        httpd_resp_set_hdr(req, "Content-Encoding", "gzip");
    }
    httpd_resp_set_hdr(req, "Cache-Control", "no-cache");

    // Streaming em blocos alocados na Octal PSRAM (com fallback seguro)
    esp_err_t err = stream_file_chunks(req, f);
    fclose(f);
    return err;
}

// ==============================================================
// Handler: GET /assets/* (Serve arquivos estáticos comprimidos)
// ==============================================================
static esp_err_t assets_handler(httpd_req_t *req) {
    // Rejeita path traversal e remove query string
    if (strstr(req->uri, "..") || strchr(req->uri, '\\')) {
        httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Invalid path");
        return ESP_FAIL;
    }

    char clean_uri[128];
    strncpy(clean_uri, req->uri, sizeof(clean_uri) - 1);
    clean_uri[sizeof(clean_uri) - 1] = '\0';
    char* qmark = strchr(clean_uri, '?');
    if (qmark) *qmark = '\0';

    char filepath[192];
    char gz_filepath[196];

    int n1 = snprintf(filepath, sizeof(filepath), "/storage/www%s", clean_uri);
    int n2 = snprintf(gz_filepath, sizeof(gz_filepath), "%s.gz", filepath);
    if (n1 < 0 || n1 >= (int)sizeof(filepath) || n2 < 0 || n2 >= (int)sizeof(gz_filepath)) {
        httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "URI too long");
        return ESP_FAIL;
    }

    FILE* f = fopen(gz_filepath, "rb");
    bool is_gzip = true;

    if (!f) {
        f = fopen(filepath, "rb");
        is_gzip = false;
    }

    if (!f) {
        httpd_resp_send_404(req);
        return ESP_FAIL;
    }

    if (strstr(clean_uri, ".js")) {
        httpd_resp_set_type(req, "application/javascript");
    } else if (strstr(clean_uri, ".css")) {
        httpd_resp_set_type(req, "text/css");
    } else if (strstr(clean_uri, ".svg")) {
        httpd_resp_set_type(req, "image/svg+xml");
    } else if (strstr(clean_uri, ".png")) {
        httpd_resp_set_type(req, "image/png");
    }

    if (is_gzip) {
        httpd_resp_set_hdr(req, "Content-Encoding", "gzip");
    }
    httpd_resp_set_hdr(req, "Cache-Control", "public, max-age=86400, immutable");

    esp_err_t err = stream_file_chunks(req, f);
    fclose(f);
    return err;
}

// ==============================================================
// Handler: GET /api/export-csv (Download direto do CSV para QGIS)
// ==============================================================
static esp_err_t export_csv_handler(httpd_req_t *req) {
    const char* csv_path = "/storage/inspections.csv";

    if (!csv_lock(pdMS_TO_TICKS(2000))) {
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "CSV busy");
        return ESP_FAIL;
    }

    FILE* f = fopen(csv_path, "r");

    httpd_resp_set_type(req, "text/csv; charset=utf-8");
    httpd_resp_set_hdr(req, "Content-Disposition", "attachment; filename=\"inspecoes_sugarcane_talhao.csv\"");

    if (!f) {
        csv_unlock();
        const char* default_csv = "id,timestamp_epoch,lat,lon,alt_m,class_name,confidence,chip_temp_c,inference_ms,decode_ms\n";
        return httpd_resp_send(req, default_csv, HTTPD_RESP_USE_STRLEN);
    }

    esp_err_t err = stream_file_chunks(req, f);
    fclose(f);
    csv_unlock();
    return err;
}

// ==============================================================
// Handler: GET /api/status (JSON de telemetria básica)
// ==============================================================
static esp_err_t status_handler(httpd_req_t *req) {
    char status_json[640];
    snprintf(status_json, sizeof(status_json),
        "{\"status\":\"online\",\"wifi_mode\":\"%s\",\"ip\":\"%s\",\"rssi\":%d,"
        "\"active_model\":\"%s\",\"input_w\":%d,\"input_h\":%d,\"num_classes\":%d,"
        "\"benchmark_mode\":%s,"
        "\"model_bytes\":%u,\"arena_used_bytes\":%u,\"arena_capacity_bytes\":%u,"
        "\"sram_scratch_bytes\":%u,\"worker_scratch_bytes\":%u,\"worker_scratch_in_sram\":%s,"
        "\"psram_free\":%u,\"sram_free\":%u,\"sram_min_free\":%u}",
        wifi_get_mode_str(),
        wifi_get_ip_str(),
        wifi_get_rssi(),
        classifier_get_active_model(),
        classifier_get_input_width(),
        classifier_get_input_height(),
        kModelNumClasses,
        get_benchmark_mode() ? "true" : "false",
        (unsigned int)classifier_get_model_size_bytes(),
        (unsigned int)classifier_get_arena_used_bytes(),
        (unsigned int)classifier_get_arena_capacity_bytes(),
        (unsigned int)classifier_get_sram_scratch_bytes(),
        (unsigned int)classifier_get_worker_scratch_bytes(),
        classifier_is_worker_scratch_in_sram() ? "true" : "false",
        (unsigned int)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
        (unsigned int)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
        (unsigned int)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)
    );
    httpd_resp_set_type(req, "application/json");
    return httpd_resp_send(req, status_json, HTTPD_RESP_USE_STRLEN);
}

// ==============================================================
// Handler: POST /api/upload-model (Hot-Swap via HTTP: 1 modelo por vez)
// ==============================================================
static esp_err_t upload_model_handler(httpd_req_t *req) {
    if (strlen(CONFIG_SUGARCANE_WS_AUTH_TOKEN) > 0) {
        char token_hdr[96] = {0};
        if (httpd_req_get_hdr_value_str(req, "X-Auth-Token", token_hdr, sizeof(token_hdr)) != ESP_OK ||
            strcmp(token_hdr, CONFIG_SUGARCANE_WS_AUTH_TOKEN) != 0) {
            httpd_resp_send_err(req, HTTPD_401_UNAUTHORIZED, "Invalid X-Auth-Token");
            return ESP_FAIL;
        }
    }

    const size_t kMaxModelUploadBytes = 4 * 1024 * 1024; // 4 MB
    if (req->content_len <= 0 || req->content_len > kMaxModelUploadBytes) {
        httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Invalid model size");
        return ESP_FAIL;
    }

#ifdef USE_ESPDL_BACKEND
    const char* tmp_path = "/storage/model_mbnet_tmp.espdl";
    const char* dst_path = "/storage/model_mbnet_int8.espdl";
    const char* active_rel = "model_mbnet_int8.espdl";
#else
    const char* tmp_path = "/storage/model_mbnet_tmp.tflite";
    const char* dst_path = "/storage/model_mbnet_int8.tflite";
    const char* active_rel = "model_mbnet_int8.tflite";
#endif
    FILE* f = fopen(tmp_path, "wb");
    if (!f) {
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Failed to open LittleFS tmp");
        return ESP_FAIL;
    }

    const size_t kBufSize = 4096;
    char* buf = (char*)heap_caps_malloc(kBufSize, MALLOC_CAP_SPIRAM);
    if (!buf) buf = (char*)malloc(kBufSize);
    if (!buf) {
        fclose(f);
        remove(tmp_path);
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Out of memory");
        return ESP_FAIL;
    }

    size_t remaining = req->content_len;
    bool io_ok = true;
    while (remaining > 0) {
        size_t to_read = (remaining < kBufSize) ? remaining : kBufSize;
        int received = httpd_req_recv(req, buf, to_read);
        if (received <= 0) {
            if (received == HTTPD_SOCK_ERR_TIMEOUT) continue;
            io_ok = false;
            break;
        }
        if (fwrite(buf, 1, (size_t)received, f) != (size_t)received) {
            io_ok = false;
            break;
        }
        remaining -= (size_t)received;
    }
    free(buf);
    fclose(f);

    if (!io_ok) {
        remove(tmp_path);
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Upload failed");
        return ESP_FAIL;
    }

    // Troca atomica sob mutex do classificador
    if (!classifier_lock(15000)) {
        remove(tmp_path);
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Classifier busy");
        return ESP_FAIL;
    }
    remove(dst_path);
    int ren_rc = rename(tmp_path, dst_path);
    classifier_unlock();

    if (ren_rc != 0 || !classifier_switch_model(active_rel)) {
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Model load failed");
        return ESP_FAIL;
    }

    char resp_json[512];
    snprintf(resp_json, sizeof(resp_json),
        "{\"status\":\"ok\",\"active_model\":\"%s\","
        "\"input_w\":%d,\"input_h\":%d,\"model_bytes\":%u,\"arena_used_bytes\":%u,"
        "\"sram_scratch_bytes\":%u,\"worker_scratch_bytes\":%u,\"worker_scratch_in_sram\":%s,"
        "\"psram_free_bytes\":%u,\"sram_free_bytes\":%u,\"sram_min_free_bytes\":%u}",
        classifier_get_active_model(),
        classifier_get_input_width(),
        classifier_get_input_height(),
        (unsigned int)classifier_get_model_size_bytes(),
        (unsigned int)classifier_get_arena_used_bytes(),
        (unsigned int)classifier_get_sram_scratch_bytes(),
        (unsigned int)classifier_get_worker_scratch_bytes(),
        classifier_is_worker_scratch_in_sram() ? "true" : "false",
        (unsigned int)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
        (unsigned int)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
        (unsigned int)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)
    );
    httpd_resp_set_type(req, "application/json");
    return httpd_resp_send(req, resp_json, HTTPD_RESP_USE_STRLEN);
}

// ==============================================================
// Handler: /ws (WebSocket Bidirecional: Imagens e Telemetria)
// ==============================================================
static esp_err_t ws_handler(httpd_req_t *req) {
    if (req->method == HTTP_GET) return ESP_OK;

    httpd_ws_frame_t ws_pkt;
    memset(&ws_pkt, 0, sizeof(httpd_ws_frame_t));
    
    // Lê tamanho do frame inicial
    esp_err_t ret = httpd_ws_recv_frame(req, &ws_pkt, 0);
    if (ret != ESP_OK) return ret;

    if (ws_pkt.len > 0) {
        // Aloca buffer na Octal PSRAM para proteger a SRAM interna
        uint8_t* buf = (uint8_t*)heap_caps_malloc(ws_pkt.len + 1, MALLOC_CAP_SPIRAM);
        if (!buf) {
            ESP_LOGE(TAG, "Falha ao alocar %u bytes na PSRAM para frame WS.", (unsigned)(ws_pkt.len + 1));
            web_server_send_ws_text(httpd_req_to_sockfd(req), "{\"status\":\"erro\",\"mensagem\":\"Memoria PSRAM insuficiente\"}");
            return ESP_FAIL;
        }

        ws_pkt.payload = buf;
        ret = httpd_ws_recv_frame(req, &ws_pkt, ws_pkt.len);
        if (ret == ESP_OK) {
            buf[ws_pkt.len] = '\0';

            if (ws_pkt.type == HTTPD_WS_TYPE_TEXT) {
                // Trata comandos vindos do Vue/Scripts com validacao de auth_token
                char expected_token[96];
                snprintf(expected_token, sizeof(expected_token), "\"auth_token\":\"%s\"", CONFIG_SUGARCANE_WS_AUTH_TOKEN);
                bool token_ok = (strlen(CONFIG_SUGARCANE_WS_AUTH_TOKEN) == 0) || (strstr((char*)buf, expected_token) != NULL);

                if (strstr((char*)buf, "clear_history")) {
                    if (!token_ok) {
                        ESP_LOGW(TAG, "Tentativa de clear_history com auth_token invalido.");
                        web_server_send_ws_text(httpd_req_to_sockfd(req), "{\"status\":\"erro\",\"mensagem\":\"Token invalido\"}");
                    } else {
                        ESP_LOGW(TAG, "Comando clear_history autorizado. Truncando inspections.csv...");
                        csv_clear_history();
                        web_server_send_ws_text(httpd_req_to_sockfd(req), "{\"status\":\"ok\",\"msg\":\"Histórico limpo com sucesso\"}");
                    }
                } else if (strstr((char*)buf, "select_model")) {
                    if (!token_ok) {
                        ESP_LOGW(TAG, "Tentativa de select_model com auth_token invalido.");
                        web_server_send_ws_text(httpd_req_to_sockfd(req), "{\"status\":\"erro\",\"cmd\":\"select_model\",\"mensagem\":\"Token invalido\"}");
                    } else {
                        const char* key = "\"model\":\"";
                        char* p = strstr((char*)buf, key);
                        char model_rel[96] = {0};
                        if (p) {
                            p += strlen(key);
                            char* end = strchr(p, '"');
                            if (end && (size_t)(end - p) < sizeof(model_rel)) {
                                memcpy(model_rel, p, (size_t)(end - p));
                                model_rel[end - p] = '\0';
                            }
                        }
                        size_t mlen = strlen(model_rel);
                        bool path_safe = (mlen > 7) && !strstr(model_rel, "..") && !strchr(model_rel, '\\') &&
                                         model_rel[0] != '/' &&
                                         (strcmp(model_rel + mlen - 7, ".tflite") == 0);
                        if (!path_safe) {
                            web_server_send_ws_text(httpd_req_to_sockfd(req), "{\"status\":\"erro\",\"cmd\":\"select_model\",\"mensagem\":\"Caminho de modelo invalido\"}");
                        } else if (classifier_switch_model(model_rel)) {
                            char resp_json[512];
                            snprintf(resp_json, sizeof(resp_json),
                                "{\"status\":\"ok\",\"cmd\":\"select_model\",\"active_model\":\"%s\","
                                "\"input_w\":%d,\"input_h\":%d,\"model_bytes\":%u,\"arena_used_bytes\":%u,"
                                "\"sram_scratch_bytes\":%u,\"worker_scratch_bytes\":%u,"
                                "\"psram_free_bytes\":%u,\"sram_free_bytes\":%u,\"sram_min_free_bytes\":%u}",
                                classifier_get_active_model(),
                                classifier_get_input_width(),
                                classifier_get_input_height(),
                                (unsigned int)classifier_get_model_size_bytes(),
                                (unsigned int)classifier_get_arena_used_bytes(),
                                (unsigned int)classifier_get_sram_scratch_bytes(),
                                (unsigned int)classifier_get_worker_scratch_bytes(),
                                (unsigned int)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
                                (unsigned int)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
                                (unsigned int)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)
                            );
                            web_server_send_ws_text(httpd_req_to_sockfd(req), resp_json);
                        } else {
                            web_server_send_ws_text(httpd_req_to_sockfd(req), "{\"status\":\"erro\",\"cmd\":\"select_model\",\"mensagem\":\"Falha ao carregar modelo no TFLite Micro\"}");
                        }
                    }
                } else if (strstr((char*)buf, "benchmark_mode")) {
                    if (!token_ok) {
                        web_server_send_ws_text(httpd_req_to_sockfd(req), "{\"status\":\"erro\",\"cmd\":\"benchmark_mode\",\"mensagem\":\"Token invalido\"}");
                    } else {
                        bool enable = (strstr((char*)buf, "\"enabled\":true") != NULL) || (strstr((char*)buf, "\"enabled\": true") != NULL);
                        set_benchmark_mode(enable);
                        char bresp[128];
                        snprintf(bresp, sizeof(bresp), "{\"status\":\"ok\",\"cmd\":\"benchmark_mode\",\"enabled\":%s}", enable ? "true" : "false");
                        web_server_send_ws_text(httpd_req_to_sockfd(req), bresp);
                    }
                }
                free(buf);
            } else if (ws_pkt.type == HTTPD_WS_TYPE_BINARY) {
                // Frame JPEG de imagem -> envia para o pipeline de decodificacao sem travar httpd
                InferenceRequest request = { buf, ws_pkt.len, httpd_req_to_sockfd(req) };
                if (xQueueSend(inference_queue, &request, pdMS_TO_TICKS(100)) != pdTRUE) {
                    free(buf);
                    ESP_LOGW(TAG, "Fila de inferencia cheia; frame descartado.");
                    web_server_send_ws_text(httpd_req_to_sockfd(req), "{\"status\":\"erro\",\"mensagem\":\"Fila de inferencia ocupada\"}");
                }
            } else {
                free(buf);
            }
        } else {
            free(buf);
            web_server_send_ws_text(httpd_req_to_sockfd(req), "{\"status\":\"erro\",\"mensagem\":\"Falha ao receber frame WebSocket\"}");
            return ret;
        }
    }
    return ESP_OK;
}

static const char* wifi_authmode_str(uint8_t authmode) {
    switch (authmode) {
        case WIFI_AUTH_OPEN:            return "OPEN";
        case WIFI_AUTH_WEP:             return "WEP";
        case WIFI_AUTH_WPA_PSK:         return "WPA";
        case WIFI_AUTH_WPA2_PSK:        return "WPA2";
        case WIFI_AUTH_WPA_WPA2_PSK:    return "WPA/WPA2";
        case WIFI_AUTH_WPA2_ENTERPRISE: return "WPA2-ENT";
        case WIFI_AUTH_WPA3_PSK:        return "WPA3";
        case WIFI_AUTH_WPA2_WPA3_PSK:   return "WPA2/WPA3";
        default:                        return "SECURED";
    }
}

static esp_err_t wifi_scan_handler(httpd_req_t* req) {
    static const size_t kMaxAps = 20;
    WifiScanEntry* list = (WifiScanEntry*)heap_caps_malloc(kMaxAps * sizeof(WifiScanEntry), MALLOC_CAP_SPIRAM);
    if (!list) {
        list = (WifiScanEntry*)malloc(kMaxAps * sizeof(WifiScanEntry));
    }
    if (!list) {
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Sem memoria para scan Wi-Fi");
        return ESP_FAIL;
    }

    size_t count = 0;
    esp_err_t err = wifi_scan_networks(list, kMaxAps, &count);

    cJSON* root = cJSON_CreateObject();
    cJSON_AddStringToObject(root, "status", (err == ESP_OK) ? "ok" : "error");
    if (err != ESP_OK) {
        cJSON_AddStringToObject(root, "message", esp_err_to_name(err));
    }
    cJSON_AddNumberToObject(root, "count", (double)count);
    cJSON* arr = cJSON_AddArrayToObject(root, "networks");
    for (size_t i = 0; i < count; i++) {
        cJSON* item = cJSON_CreateObject();
        cJSON_AddStringToObject(item, "ssid", list[i].ssid);
        cJSON_AddNumberToObject(item, "rssi", list[i].rssi);
        cJSON_AddNumberToObject(item, "channel", list[i].channel);
        cJSON_AddStringToObject(item, "auth", wifi_authmode_str(list[i].authmode));
        cJSON_AddBoolToObject(item, "open", list[i].is_open);
        cJSON_AddItemToArray(arr, item);
    }

    char* out = cJSON_PrintUnformatted(root);
    cJSON_Delete(root);
    free(list);

    if (!out) {
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Erro ao serializar JSON");
        return ESP_FAIL;
    }
    httpd_resp_set_type(req, "application/json");
    esp_err_t send_err = httpd_resp_send(req, out, HTTPD_RESP_USE_STRLEN);
    free(out);
    return send_err;
}

static esp_err_t wifi_status_handler(httpd_req_t* req) {
    WifiRuntimeStatus st;
    wifi_get_runtime_status(&st);

    cJSON* root = cJSON_CreateObject();
    cJSON_AddStringToObject(root, "mode", st.mode);
    cJSON_AddStringToObject(root, "ip", st.ip);
    cJSON_AddStringToObject(root, "sta_ssid", st.sta_ssid);
    cJSON_AddNumberToObject(root, "rssi", st.rssi);
    cJSON_AddStringToObject(root, "connect_state", st.connect_state);
    cJSON_AddStringToObject(root, "message", st.message);

    char* out = cJSON_PrintUnformatted(root);
    cJSON_Delete(root);
    if (!out) {
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Erro ao serializar status Wi-Fi");
        return ESP_FAIL;
    }
    httpd_resp_set_type(req, "application/json");
    esp_err_t send_err = httpd_resp_send(req, out, HTTPD_RESP_USE_STRLEN);
    free(out);
    return send_err;
}

static esp_err_t wifi_connect_handler(httpd_req_t* req) {
    int total_len = req->content_len;
    if (total_len <= 0 || total_len > 512) {
        httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Payload invalido");
        return ESP_FAIL;
    }

    char body[513];
    int received = 0;
    while (received < total_len) {
        int r = httpd_req_recv(req, body + received, total_len - received);
        if (r <= 0) {
            if (r == HTTPD_SOCK_ERR_TIMEOUT) continue;
            httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Erro ao ler body");
            return ESP_FAIL;
        }
        received += r;
    }
    body[received] = '\0';

    cJSON* root = cJSON_Parse(body);
    if (!root) {
        httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "JSON invalido");
        return ESP_FAIL;
    }

    const cJSON* j_ssid = cJSON_GetObjectItemCaseSensitive(root, "ssid");
    const cJSON* j_pass = cJSON_GetObjectItemCaseSensitive(root, "password");
    if (!cJSON_IsString(j_ssid) || !j_ssid->valuestring || j_ssid->valuestring[0] == '\0') {
        cJSON_Delete(root);
        httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Campo 'ssid' obrigatorio");
        return ESP_FAIL;
    }

    const char* ssid = j_ssid->valuestring;
    const char* pass = (cJSON_IsString(j_pass) && j_pass->valuestring) ? j_pass->valuestring : "";

    esp_err_t err = wifi_connect_sta_async(ssid, pass);

    cJSON* resp = cJSON_CreateObject();
    if (err == ESP_OK) {
        cJSON_AddStringToObject(resp, "status", "connecting");
        cJSON_AddStringToObject(resp, "ssid", ssid);
        cJSON_AddStringToObject(resp, "message", "Credenciais salvas no NVS. Conectando...");
    } else if (err == ESP_ERR_INVALID_STATE) {
        cJSON_AddStringToObject(resp, "status", "busy");
        cJSON_AddStringToObject(resp, "message", "Ja existe uma tentativa de conexao em andamento.");
    } else {
        cJSON_AddStringToObject(resp, "status", "error");
        cJSON_AddStringToObject(resp, "message", esp_err_to_name(err));
    }
    cJSON_Delete(root);

    char* out = cJSON_PrintUnformatted(resp);
    cJSON_Delete(resp);
    if (!out) {
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Erro ao serializar resposta");
        return ESP_FAIL;
    }
    httpd_resp_set_type(req, "application/json");
    esp_err_t send_err = httpd_resp_send(req, out, HTTPD_RESP_USE_STRLEN);
    free(out);
    return send_err;
}

static const char* task_state_str(eTaskState st) {
    switch (st) {
        case eRunning:   return "Running";
        case eReady:     return "Ready";
        case eBlocked:   return "Blocked";
        case eSuspended: return "Suspended";
        case eDeleted:   return "Deleted";
        default:         return "Invalid";
    }
}

static size_t lookup_known_task_stack_bytes(const char* name) {
    if (!name) return 0;
    if (strcmp(name, "inference_task") == 0) return 6144;
    if (strcmp(name, "decode_task") == 0)    return 5120;
    if (strcmp(name, "esp_nn_worker") == 0)  return 8192;
    if (strcmp(name, "httpd") == 0)          return 7168;
    if (strcmp(name, "telemetry_task") == 0) return 4096;
    if (strcmp(name, "wifi_conn_task") == 0) return 4096;
    if (strcmp(name, "gps_task") == 0)       return 2560;
#ifdef CONFIG_ESP_MAIN_TASK_STACK_SIZE
    if (strcmp(name, "main") == 0)           return CONFIG_ESP_MAIN_TASK_STACK_SIZE;
#endif
    return 0;
}

static esp_err_t tasks_handler(httpd_req_t* req) {
    cJSON* root = cJSON_CreateObject();
    if (!root) {
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Sem memoria para JSON");
        return ESP_FAIL;
    }

    int64_t uptime_us = esp_timer_get_time();
    cJSON_AddNumberToObject(root, "uptime_us", (double)uptime_us);
    cJSON_AddNumberToObject(root, "num_cores", (double)portNUM_PROCESSORS);
    cJSON_AddNumberToObject(root, "sram_free_bytes", (double)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    cJSON_AddNumberToObject(root, "sram_min_free_bytes", (double)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL));
    cJSON_AddNumberToObject(root, "psram_free_bytes", (double)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    cJSON_AddNumberToObject(root, "psram_min_free_bytes", (double)heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM));

#if defined(CONFIG_FREERTOS_GENERATE_RUN_TIME_STATS) && CONFIG_FREERTOS_GENERATE_RUN_TIME_STATS
    cJSON_AddBoolToObject(root, "runtime_stats_enabled", true);
#else
    cJSON_AddBoolToObject(root, "runtime_stats_enabled", false);
#endif

#if defined(CONFIG_HEAP_TASK_TRACKING) && CONFIG_HEAP_TASK_TRACKING
    cJSON_AddBoolToObject(root, "heap_task_tracking_enabled", true);
#else
    cJSON_AddBoolToObject(root, "heap_task_tracking_enabled", false);
#endif

    cJSON* tasks_arr = cJSON_AddArrayToObject(root, "tasks");

#if defined(CONFIG_FREERTOS_USE_TRACE_FACILITY) && CONFIG_FREERTOS_USE_TRACE_FACILITY
    UBaseType_t task_count_est = uxTaskGetNumberOfTasks();
    UBaseType_t max_tasks = task_count_est + 8;
    TaskStatus_t* statuses = (TaskStatus_t*)heap_caps_calloc(max_tasks, sizeof(TaskStatus_t), MALLOC_CAP_SPIRAM);
    if (!statuses) {
        statuses = (TaskStatus_t*)calloc(max_tasks, sizeof(TaskStatus_t));
    }
    if (!statuses) {
        cJSON_Delete(root);
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Sem memoria para TaskStatus_t");
        return ESP_FAIL;
    }

    configRUN_TIME_COUNTER_TYPE total_run_time = 0;
    UBaseType_t actual_tasks = uxTaskGetSystemState(statuses, max_tasks, &total_run_time);
    cJSON_AddNumberToObject(root, "total_runtime_us", (double)total_run_time);
    cJSON_AddNumberToObject(root, "task_count", (double)actual_tasks);

#if defined(CONFIG_HEAP_TASK_TRACKING) && CONFIG_HEAP_TASK_TRACKING
    const size_t kMaxHeapTotals = 64;
    heap_task_totals_t* heap_totals = (heap_task_totals_t*)heap_caps_calloc(
        kMaxHeapTotals, sizeof(heap_task_totals_t), MALLOC_CAP_SPIRAM);
    if (!heap_totals) {
        heap_totals = (heap_task_totals_t*)calloc(kMaxHeapTotals, sizeof(heap_task_totals_t));
    }
    bool* heap_matched = (bool*)calloc(kMaxHeapTotals, sizeof(bool));
    size_t num_heap_totals = 0;
    if (heap_totals && heap_matched) {
        heap_task_info_params_t heap_params;
        memset(&heap_params, 0, sizeof(heap_params));
        heap_params.caps[0] = MALLOC_CAP_INTERNAL;
        heap_params.mask[0] = MALLOC_CAP_INTERNAL;
        heap_params.caps[1] = MALLOC_CAP_SPIRAM;
        heap_params.mask[1] = MALLOC_CAP_SPIRAM;
        heap_params.totals = heap_totals;
        heap_params.num_totals = &num_heap_totals;
        heap_params.max_totals = kMaxHeapTotals;
        heap_caps_get_per_task_info(&heap_params);
    }
#endif

    for (UBaseType_t i = 0; i < actual_tasks; i++) {
        const TaskStatus_t& st = statuses[i];
        cJSON* item = cJSON_CreateObject();
        if (!item) continue;

        const char* tname = st.pcTaskName ? st.pcTaskName : "";
        cJSON_AddStringToObject(item, "name", tname);
        cJSON_AddNumberToObject(item, "task_number", (double)st.xTaskNumber);

#if defined(configTASKLIST_INCLUDE_COREID) && (configTASKLIST_INCLUDE_COREID == 1)
        int core_id = (st.xCoreID == tskNO_AFFINITY) ? -1 : (int)st.xCoreID;
#else
        BaseType_t raw_core = xTaskGetCoreID(st.xHandle);
        int core_id = (raw_core == tskNO_AFFINITY) ? -1 : (int)raw_core;
#endif
        cJSON_AddNumberToObject(item, "core_id", core_id);
        cJSON_AddNumberToObject(item, "priority", (double)st.uxCurrentPriority);
        cJSON_AddNumberToObject(item, "base_priority", (double)st.uxBasePriority);
        cJSON_AddStringToObject(item, "state", task_state_str(st.eCurrentState));

#if defined(CONFIG_FREERTOS_GENERATE_RUN_TIME_STATS) && CONFIG_FREERTOS_GENERATE_RUN_TIME_STATS
        cJSON_AddNumberToObject(item, "runtime_us", (double)st.ulRunTimeCounter);
#else
        cJSON_AddNullToObject(item, "runtime_us");
#endif

        // Em ESP-IDF FreeRTOS, usStackHighWaterMark ja e retornado em bytes.
        size_t hw_bytes = (size_t)st.usStackHighWaterMark;
        cJSON_AddNumberToObject(item, "stack_high_water_bytes", (double)hw_bytes);

        size_t alloc_bytes = lookup_known_task_stack_bytes(tname);
        if (alloc_bytes > 0) {
            size_t peak_used = (alloc_bytes > hw_bytes) ? (alloc_bytes - hw_bytes) : 0;
            double peak_pct = (100.0 * (double)peak_used) / (double)alloc_bytes;
            cJSON_AddNumberToObject(item, "stack_allocated_bytes", (double)alloc_bytes);
            cJSON_AddNumberToObject(item, "stack_peak_used_bytes", (double)peak_used);
            cJSON_AddNumberToObject(item, "stack_peak_pct", peak_pct);
        } else {
            cJSON_AddNullToObject(item, "stack_allocated_bytes");
            cJSON_AddNullToObject(item, "stack_peak_used_bytes");
            cJSON_AddNullToObject(item, "stack_peak_pct");
        }

#if defined(CONFIG_HEAP_TASK_TRACKING) && CONFIG_HEAP_TASK_TRACKING
        size_t h_sram_bytes = 0, h_sram_blocks = 0;
        size_t h_psram_bytes = 0, h_psram_blocks = 0;
        if (heap_totals && heap_matched) {
            for (size_t j = 0; j < num_heap_totals; j++) {
                if (heap_totals[j].task == st.xHandle) {
                    h_sram_bytes += heap_totals[j].size[0];
                    h_sram_blocks += heap_totals[j].count[0];
                    h_psram_bytes += heap_totals[j].size[1];
                    h_psram_blocks += heap_totals[j].count[1];
                    heap_matched[j] = true;
                }
            }
        }
        cJSON_AddNumberToObject(item, "heap_sram_bytes", (double)h_sram_bytes);
        cJSON_AddNumberToObject(item, "heap_sram_blocks", (double)h_sram_blocks);
        cJSON_AddNumberToObject(item, "heap_psram_bytes", (double)h_psram_bytes);
        cJSON_AddNumberToObject(item, "heap_psram_blocks", (double)h_psram_blocks);
#else
        cJSON_AddNullToObject(item, "heap_sram_bytes");
        cJSON_AddNullToObject(item, "heap_sram_blocks");
        cJSON_AddNullToObject(item, "heap_psram_bytes");
        cJSON_AddNullToObject(item, "heap_psram_blocks");
#endif

        cJSON_AddItemToArray(tasks_arr, item);
    }

#if defined(CONFIG_HEAP_TASK_TRACKING) && CONFIG_HEAP_TASK_TRACKING
    if (heap_totals && heap_matched) {
        size_t un_sram_bytes = 0, un_sram_blocks = 0;
        size_t un_psram_bytes = 0, un_psram_blocks = 0;
        for (size_t j = 0; j < num_heap_totals; j++) {
            if (!heap_matched[j]) {
                un_sram_bytes += heap_totals[j].size[0];
                un_sram_blocks += heap_totals[j].count[0];
                un_psram_bytes += heap_totals[j].size[1];
                un_psram_blocks += heap_totals[j].count[1];
            }
        }
        cJSON* un = cJSON_AddObjectToObject(root, "heap_unassigned");
        if (un) {
            cJSON_AddNumberToObject(un, "sram_bytes", (double)un_sram_bytes);
            cJSON_AddNumberToObject(un, "sram_blocks", (double)un_sram_blocks);
            cJSON_AddNumberToObject(un, "psram_bytes", (double)un_psram_bytes);
            cJSON_AddNumberToObject(un, "psram_blocks", (double)un_psram_blocks);
        }
    }
    free(heap_totals);
    free(heap_matched);
#endif

    free(statuses);
#else
    cJSON_AddNumberToObject(root, "total_runtime_us", 0);
    cJSON_AddNumberToObject(root, "task_count", 0);
#endif

    char* out = cJSON_PrintUnformatted(root);
    cJSON_Delete(root);
    if (!out) {
        httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Erro ao serializar /api/tasks");
        return ESP_FAIL;
    }
    httpd_resp_set_type(req, "application/json");
    esp_err_t send_err = httpd_resp_send(req, out, HTTPD_RESP_USE_STRLEN);
    free(out);
    return send_err;
}

void web_server_start() {
    if (!s_ws_mutex) {
        s_ws_mutex = xSemaphoreCreateMutex();
    }
    httpd_config_t config = HTTPD_DEFAULT_CONFIG();
    config.task_priority = 2;          // BAIXA PRIORIDADE: Protege o pipeline de IA (prioridade 5)
    config.core_id = 0;                // Fixado no Core 0 (Wi-Fi + Decode)
    config.stack_size = 7168;
    config.max_open_sockets = 7;
    config.max_uri_handlers = 16;
    config.lru_purge_enable = true;    // Reciclagem automática de sockets inativos
    config.uri_match_fn = httpd_uri_match_wildcard;

    if (httpd_start(&server, &config) == ESP_OK) {
        // 1. Rota raiz
        httpd_uri_t index_uri = {
            .uri        = "/",
            .method     = HTTP_GET,
            .handler    = index_handler,
            .user_ctx   = NULL,
            .is_websocket = false
        };
        httpd_register_uri_handler(server, &index_uri);

        // 2. Rota de assets estáticos com wildcard
        httpd_uri_t assets_uri = {
            .uri        = "/assets/*",
            .method     = HTTP_GET,
            .handler    = assets_handler,
            .user_ctx   = NULL,
            .is_websocket = false
        };
        httpd_register_uri_handler(server, &assets_uri);

        // 3. Rota de download do CSV
        httpd_uri_t export_csv_uri = {
            .uri        = "/api/export-csv",
            .method     = HTTP_GET,
            .handler    = export_csv_handler,
            .user_ctx   = NULL,
            .is_websocket = false
        };
        httpd_register_uri_handler(server, &export_csv_uri);

        // 4. Rota de status JSON
        httpd_uri_t status_uri = {
            .uri        = "/api/status",
            .method     = HTTP_GET,
            .handler    = status_handler,
            .user_ctx   = NULL,
            .is_websocket = false
        };
        httpd_register_uri_handler(server, &status_uri);

        // 4b. Rota de upload hot-swap de modelo TFLite (1 modelo por vez)
        httpd_uri_t upload_model_uri = {
            .uri        = "/api/upload-model",
            .method     = HTTP_POST,
            .handler    = upload_model_handler,
            .user_ctx   = NULL,
            .is_websocket = false
        };
        httpd_register_uri_handler(server, &upload_model_uri);

        // 4c. Rotas de Provisionamento e Scan Wi-Fi
        httpd_uri_t wifi_scan_uri = {
            .uri        = "/api/wifi/scan",
            .method     = HTTP_GET,
            .handler    = wifi_scan_handler,
            .user_ctx   = NULL,
            .is_websocket = false
        };
        httpd_register_uri_handler(server, &wifi_scan_uri);

        httpd_uri_t wifi_status_uri = {
            .uri        = "/api/wifi/status",
            .method     = HTTP_GET,
            .handler    = wifi_status_handler,
            .user_ctx   = NULL,
            .is_websocket = false
        };
        httpd_register_uri_handler(server, &wifi_status_uri);

        httpd_uri_t wifi_connect_uri = {
            .uri        = "/api/wifi/connect",
            .method     = HTTP_POST,
            .handler    = wifi_connect_handler,
            .user_ctx   = NULL,
            .is_websocket = false
        };
        httpd_register_uri_handler(server, &wifi_connect_uri);

        // 4d. Rota de Perfilamento de CPU e Memoria por Task (M2.2 / T6)
        httpd_uri_t tasks_uri = {
            .uri        = "/api/tasks",
            .method     = HTTP_GET,
            .handler    = tasks_handler,
            .user_ctx   = NULL,
            .is_websocket = false
        };
        httpd_register_uri_handler(server, &tasks_uri);

        // 5. WebSocket
        httpd_uri_t ws_uri = {
            .uri        = "/ws",
            .method     = HTTP_GET,
            .handler    = ws_handler,
            .user_ctx   = NULL,
            .is_websocket = true
        };
        httpd_register_uri_handler(server, &ws_uri);

        ESP_LOGI(TAG, "Servidor Web e WebSocket assincrono iniciado na porta 80 (Prioridade 2).");
    }
}

static void ws_send_work_cb(void* arg) {
    WsWorkItem* item = (WsWorkItem*)arg;
    if (!item) return;

    if (item->hd && item->fd >= 0 && item->payload &&
        httpd_ws_get_fd_info(item->hd, item->fd) == HTTPD_WS_CLIENT_WEBSOCKET) {
        httpd_ws_frame_t ws_pkt;
        memset(&ws_pkt, 0, sizeof(httpd_ws_frame_t));
        ws_pkt.payload = (uint8_t*)item->payload;
        ws_pkt.len = item->len;
        ws_pkt.type = HTTPD_WS_TYPE_TEXT;
        httpd_ws_send_frame_async(item->hd, item->fd, &ws_pkt);
    }

    free(item->payload);
    free(item);
}

static void enqueue_ws_text(int fd, const char* text, size_t len) {
    if (!server || fd < 0 || !text || len == 0) return;

    WsWorkItem* item = (WsWorkItem*)malloc(sizeof(WsWorkItem));
    char* copy = (char*)heap_caps_malloc(len + 1, MALLOC_CAP_SPIRAM);
    if (!copy) copy = (char*)malloc(len + 1);

    if (!item || !copy) {
        free(item);
        free(copy);
        return;
    }

    memcpy(copy, text, len);
    copy[len] = '\0';
    item->hd = server;
    item->fd = fd;
    item->payload = copy;
    item->len = len;

    if (httpd_queue_work(server, ws_send_work_cb, item) != ESP_OK) {
        free(item->payload);
        free(item);
    }
}

void web_server_send_ws_text(int fd, const char* text) {
    if (!server || fd < 0 || !text) return;
    if (!s_ws_mutex) {
        s_ws_mutex = xSemaphoreCreateMutex();
    }
    if (xSemaphoreTake(s_ws_mutex, pdMS_TO_TICKS(500)) == pdTRUE) {
        enqueue_ws_text(fd, text, strlen(text));
        xSemaphoreGive(s_ws_mutex);
    }
}

void web_server_broadcast_ws_text(const char* text) {
    if (!server || !text) return;
    if (!s_ws_mutex) {
        s_ws_mutex = xSemaphoreCreateMutex();
    }
    if (xSemaphoreTake(s_ws_mutex, pdMS_TO_TICKS(500)) == pdTRUE) {
        size_t max_clients = 7;
        int client_fds[7];
        size_t len = strlen(text);

        if (httpd_get_client_list(server, &max_clients, client_fds) == ESP_OK) {
            for (size_t i = 0; i < max_clients; i++) {
                if (httpd_ws_get_fd_info(server, client_fds[i]) == HTTPD_WS_CLIENT_WEBSOCKET) {
                    enqueue_ws_text(client_fds[i], text, len);
                }
            }
        }
        xSemaphoreGive(s_ws_mutex);
    }
}

bool web_server_has_ws_clients() {
    if (!server) return false;
    size_t max_clients = 7;
    int client_fds[7];
    if (httpd_get_client_list(server, &max_clients, client_fds) != ESP_OK) {
        return false;
    }
    for (size_t i = 0; i < max_clients; i++) {
        if (httpd_ws_get_fd_info(server, client_fds[i]) == HTTPD_WS_CLIENT_WEBSOCKET) {
            return true;
        }
    }
    return false;
}
