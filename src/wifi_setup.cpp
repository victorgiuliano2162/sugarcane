#include "wifi_setup.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_log.h"
#include "esp_heap_caps.h"
#include "nvs_flash.h"
#include "nvs.h"
#include "mdns.h"
#include "esp_sntp.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/event_groups.h"
#include "freertos/semphr.h"

#ifndef CONFIG_SUGARCANE_WIFI_STA_SSID
#define CONFIG_SUGARCANE_WIFI_STA_SSID "pitoco"
#endif
#ifndef CONFIG_SUGARCANE_WIFI_STA_PASS
#define CONFIG_SUGARCANE_WIFI_STA_PASS "153769ab"
#endif
#ifndef CONFIG_SUGARCANE_WIFI_AP_SSID
#define CONFIG_SUGARCANE_WIFI_AP_SSID "Sugarcane-AI-AP"
#endif
#ifndef CONFIG_SUGARCANE_WIFI_AP_PASS
#define CONFIG_SUGARCANE_WIFI_AP_PASS ""
#endif

#define WIFI_AP_MAX_CONN 4
#define WIFI_NVS_NAMESPACE "wifi_cfg"

static char s_sta_ssid[33] = CONFIG_SUGARCANE_WIFI_STA_SSID;
static char s_sta_pass[65] = CONFIG_SUGARCANE_WIFI_STA_PASS;
static char s_ap_ssid[33]  = CONFIG_SUGARCANE_WIFI_AP_SSID;
static char s_ap_pass[65]  = CONFIG_SUGARCANE_WIFI_AP_PASS;

static const char* TAG = "WIFI";
static EventGroupHandle_t wifi_event_group;
static SemaphoreHandle_t s_wifi_mutex = NULL;
const int WIFI_CONNECTED_BIT = BIT0;
const int WIFI_FAIL_BIT      = BIT1;

static char s_current_mode[16] = "DISCONNECTED";
static char s_current_ip[32] = "0.0.0.0";
static char s_connect_state[16] = "idle";
static char s_connect_msg[96] = "";
static int8_t s_current_rssi = 0;
static esp_netif_t* s_sta_netif = NULL;
static esp_netif_t* s_ap_netif = NULL;
static int s_sta_retry_count = 0;
static bool s_sta_was_connected = false;
static bool s_sta_autoconnect = false;
static bool s_sta_provisioning = false;
static bool s_sntp_started = false;
static bool s_mdns_started = false;

static void start_softap();

static void copy_wifi_field(uint8_t* dst, size_t dst_size, const char* src) {
    size_t len = strlen(src);
    if (len >= dst_size) {
        len = dst_size - 1;
    }
    memcpy(dst, src, len);
    dst[len] = '\0';
}

static void init_sntp_once() {
    if (s_sntp_started) return;
    s_sntp_started = true;
    esp_sntp_setoperatingmode(ESP_SNTP_OPMODE_POLL);
    esp_sntp_setservername(0, "pool.ntp.org");
    esp_sntp_setservername(1, "a.st1.ntp.br");
    esp_sntp_init();
    ESP_LOGI(TAG, "SNTP inicializado para sincronizacao de horario.");
}

const char* wifi_get_mode_str() {
    return s_current_mode;
}

int8_t wifi_get_rssi() {
    if (strcmp(s_current_mode, "STA") == 0 || strcmp(s_current_mode, "AP+STA") == 0) {
        wifi_ap_record_t ap_info;
        if (esp_wifi_sta_get_ap_info(&ap_info) == ESP_OK) {
            s_current_rssi = ap_info.rssi;
        }
    } else {
        s_current_rssi = 0;
    }
    return s_current_rssi;
}

const char* wifi_get_ip_str() {
    return s_current_ip;
}

const char* wifi_get_sta_ssid() {
    return s_sta_ssid;
}

static void start_mdns() {
    if (s_mdns_started) return;
    esp_err_t err = mdns_init();
    if (err == ESP_OK) {
        s_mdns_started = true;
        mdns_hostname_set("sugarcane");
        mdns_instance_name_set("Sugarcane AI ESP32-S3 Edge");
        mdns_service_add("Sugarcane-Web", "_http", "_tcp", 80, NULL, 0);
        mdns_service_add("Sugarcane-WS", "_ws", "_tcp", 80, NULL, 0);
        ESP_LOGI(TAG, "mDNS iniciado: acesse http://sugarcane.local");
    } else {
        ESP_LOGW(TAG, "mDNS falhou: %s", esp_err_to_name(err));
    }
}

static void event_handler(void* arg, esp_event_base_t event_base, int32_t event_id, void* event_data) {
    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        if (s_sta_autoconnect && strlen(s_sta_ssid) > 0) {
            esp_wifi_connect();
        }
    } else if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        if (!s_sta_autoconnect) {
            return;
        }
        s_sta_retry_count++;
        if (s_sta_provisioning) {
            if (s_sta_retry_count < 3) {
                ESP_LOGW(TAG, "Tentando conectar a '%s' (%d/3)...", s_sta_ssid, s_sta_retry_count);
                esp_wifi_connect();
            } else {
                xEventGroupSetBits(wifi_event_group, WIFI_FAIL_BIT);
            }
        } else if (s_sta_was_connected && s_sta_retry_count >= 5) {
            ESP_LOGW(TAG, "STA desconectado apos %d tentativas. Acionando fallback SoftAP...", s_sta_retry_count);
            strcpy(s_current_mode, "DISCONNECTED");
            s_sta_was_connected = false;
            start_softap();
        } else {
            ESP_LOGW(TAG, "Tentando reconectar a rede STA (%d)...", s_sta_retry_count);
            esp_wifi_connect();
        }
    } else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t* event = (ip_event_got_ip_t*) event_data;
        snprintf(s_current_ip, sizeof(s_current_ip), IPSTR, IP2STR(&event->ip_info.ip));
        wifi_mode_t cur_mode = WIFI_MODE_STA;
        esp_wifi_get_mode(&cur_mode);
        strcpy(s_current_mode, (cur_mode == WIFI_MODE_APSTA) ? "AP+STA" : "STA");
        s_sta_retry_count = 0;
        s_sta_was_connected = true;
        ESP_LOGI(TAG, "Modo Station (STA) conectado! IP: %s", s_current_ip);
        init_sntp_once();
        xEventGroupSetBits(wifi_event_group, WIFI_CONNECTED_BIT);
    }
}

static void load_wifi_credentials_from_nvs() {
    nvs_handle_t nvs;
    if (nvs_open(WIFI_NVS_NAMESPACE, NVS_READONLY, &nvs) != ESP_OK) {
        return;
    }

    size_t len = sizeof(s_sta_ssid);
    nvs_get_str(nvs, "sta_ssid", s_sta_ssid, &len);

    len = sizeof(s_sta_pass);
    nvs_get_str(nvs, "sta_pass", s_sta_pass, &len);

    len = sizeof(s_ap_ssid);
    nvs_get_str(nvs, "ap_ssid", s_ap_ssid, &len);

    len = sizeof(s_ap_pass);
    nvs_get_str(nvs, "ap_pass", s_ap_pass, &len);

    nvs_close(nvs);
}

static esp_err_t save_sta_credentials_to_nvs(const char* ssid, const char* pass) {
    nvs_handle_t nvs;
    esp_err_t err = nvs_open(WIFI_NVS_NAMESPACE, NVS_READWRITE, &nvs);
    if (err != ESP_OK) {
        return err;
    }
    err = nvs_set_str(nvs, "sta_ssid", ssid);
    if (err == ESP_OK) {
        err = nvs_set_str(nvs, "sta_pass", pass);
    }
    if (err == ESP_OK) {
        err = nvs_commit(nvs);
    }
    nvs_close(nvs);
    return err;
}

static void configure_ap_interface() {
    if (!s_ap_netif) {
        s_ap_netif = esp_netif_create_default_wifi_ap();
    }
    wifi_config_t ap_config = {};
    copy_wifi_field(ap_config.ap.ssid, sizeof(ap_config.ap.ssid), s_ap_ssid);
    ap_config.ap.ssid_len = strlen(s_ap_ssid);
    ap_config.ap.channel = 6;
    ap_config.ap.max_connection = WIFI_AP_MAX_CONN;

    if (strlen(s_ap_pass) >= 8) {
        copy_wifi_field(ap_config.ap.password, sizeof(ap_config.ap.password), s_ap_pass);
        ap_config.ap.authmode = WIFI_AUTH_WPA2_PSK;
    } else {
        ap_config.ap.authmode = WIFI_AUTH_OPEN;
    }
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &ap_config));
}

static void start_softap() {
    ESP_LOGW(TAG, "Iniciando modo SoftAP autonomo (AP+STA p/ scan): SSID '%s'...", s_ap_ssid);

    s_sta_autoconnect = false;
    esp_wifi_disconnect();
    esp_wifi_stop();

    // APSTA permite escanear redes vizinhas via interface STA mantendo o SoftAP ativo
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_APSTA));
    configure_ap_interface();
    ESP_ERROR_CHECK(esp_wifi_start());

    // Desativa economia de energia para máxima vazão
    esp_wifi_set_ps(WIFI_PS_NONE);

    strcpy(s_current_mode, "SoftAP");
    strcpy(s_current_ip, "192.168.4.1");
    s_current_rssi = 0;

    printf("\n=======================================================\n");
    printf(" MODO SOFTAP ATIVADO!\n");
    printf(" Conecte seu celular/PC no Wi-Fi: %s\n", s_ap_ssid);
    printf(" Acesse o Dashboard em: http://%s ou http://sugarcane.local\n", s_current_ip);
    printf("=======================================================\n\n");
}

esp_err_t wifi_scan_networks(WifiScanEntry* out_list, size_t max_entries, size_t* out_count) {
    if (!out_list || !out_count || max_entries == 0) {
        return ESP_ERR_INVALID_ARG;
    }
    *out_count = 0;

    if (s_wifi_mutex && xSemaphoreTake(s_wifi_mutex, pdMS_TO_TICKS(10000)) != pdTRUE) {
        return ESP_ERR_TIMEOUT;
    }

    wifi_mode_t mode = WIFI_MODE_NULL;
    esp_wifi_get_mode(&mode);
    if (mode == WIFI_MODE_AP) {
        esp_wifi_set_mode(WIFI_MODE_APSTA);
    }

    wifi_scan_config_t scan_cfg = {};
    scan_cfg.show_hidden = false;
    scan_cfg.scan_type = WIFI_SCAN_TYPE_ACTIVE;
    scan_cfg.scan_time.active.min = 80;
    scan_cfg.scan_time.active.max = 200;

    esp_err_t err = esp_wifi_scan_start(&scan_cfg, true);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "esp_wifi_scan_start falhou: %s", esp_err_to_name(err));
        if (s_wifi_mutex) xSemaphoreGive(s_wifi_mutex);
        return err;
    }

    uint16_t ap_num = 0;
    esp_wifi_scan_get_ap_num(&ap_num);
    if (ap_num == 0) {
        if (s_wifi_mutex) xSemaphoreGive(s_wifi_mutex);
        return ESP_OK;
    }

    uint16_t fetch_num = (ap_num > 32) ? 32 : ap_num;
    wifi_ap_record_t* records = (wifi_ap_record_t*)heap_caps_malloc(fetch_num * sizeof(wifi_ap_record_t), MALLOC_CAP_SPIRAM);
    if (!records) {
        records = (wifi_ap_record_t*)malloc(fetch_num * sizeof(wifi_ap_record_t));
    }
    if (!records) {
        esp_wifi_clear_ap_list();
        if (s_wifi_mutex) xSemaphoreGive(s_wifi_mutex);
        return ESP_ERR_NO_MEM;
    }

    err = esp_wifi_scan_get_ap_records(&fetch_num, records);
    if (err == ESP_OK) {
        size_t count = 0;
        for (uint16_t i = 0; i < fetch_num && count < max_entries; i++) {
            const char* ssid = (const char*)records[i].ssid;
            if (ssid[0] == '\0') continue;

            // Deduplica SSIDs mantendo o de maior RSSI (records já vem ordenado por RSSI desc)
            bool dup = false;
            for (size_t j = 0; j < count; j++) {
                if (strcmp(out_list[j].ssid, ssid) == 0) {
                    if (records[i].rssi > out_list[j].rssi) {
                        out_list[j].rssi = records[i].rssi;
                        out_list[j].channel = records[i].primary;
                    }
                    dup = true;
                    break;
                }
            }
            if (dup) continue;

            snprintf(out_list[count].ssid, sizeof(out_list[count].ssid), "%s", ssid);
            out_list[count].rssi = records[i].rssi;
            out_list[count].channel = records[i].primary;
            out_list[count].authmode = (uint8_t)records[i].authmode;
            out_list[count].is_open = (records[i].authmode == WIFI_AUTH_OPEN);
            count++;
        }
        *out_count = count;
    }

    free(records);
    if (s_wifi_mutex) xSemaphoreGive(s_wifi_mutex);
    return err;
}

struct WifiConnectTaskArg {
    char ssid[33];
    char pass[65];
};

static void wifi_connect_worker_task(void* pvParam) {
    WifiConnectTaskArg* arg = (WifiConnectTaskArg*)pvParam;
    // Aguarda resposta HTTP 200 chegar ao navegador antes de mexer no rádio
    vTaskDelay(pdMS_TO_TICKS(350));

    if (s_wifi_mutex) {
        xSemaphoreTake(s_wifi_mutex, portMAX_DELAY);
    }

    snprintf(s_sta_ssid, sizeof(s_sta_ssid), "%s", arg->ssid);
    snprintf(s_sta_pass, sizeof(s_sta_pass), "%s", arg->pass);
    save_sta_credentials_to_nvs(s_sta_ssid, s_sta_pass);

    s_sta_retry_count = 0;
    s_sta_provisioning = true;
    s_sta_autoconnect = true;
    xEventGroupClearBits(wifi_event_group, WIFI_CONNECTED_BIT | WIFI_FAIL_BIT);

    wifi_mode_t cur_mode = WIFI_MODE_STA;
    esp_wifi_get_mode(&cur_mode);
    bool was_ap = (cur_mode == WIFI_MODE_AP || cur_mode == WIFI_MODE_APSTA);

    // Mantém AP+STA durante a tentativa para que o navegador no SoftAP veja o IP obtido
    if (was_ap && cur_mode != WIFI_MODE_APSTA) {
        esp_wifi_set_mode(WIFI_MODE_APSTA);
        configure_ap_interface();
    }

    esp_wifi_disconnect();

    wifi_config_t sta_config = {};
    copy_wifi_field(sta_config.sta.ssid, sizeof(sta_config.sta.ssid), s_sta_ssid);
    copy_wifi_field(sta_config.sta.password, sizeof(sta_config.sta.password), s_sta_pass);
    sta_config.sta.threshold.authmode = (strlen(s_sta_pass) > 0) ? WIFI_AUTH_WPA2_PSK : WIFI_AUTH_OPEN;

    esp_err_t err = esp_wifi_set_config(WIFI_IF_STA, &sta_config);
    if (err == ESP_OK) {
        ESP_LOGI(TAG, "Conectando a rede '%s' via painel web...", s_sta_ssid);
        err = esp_wifi_connect();
    }

    if (err != ESP_OK) {
        s_sta_provisioning = false;
        s_sta_autoconnect = false;
        snprintf(s_connect_state, sizeof(s_connect_state), "failed");
        snprintf(s_connect_msg, sizeof(s_connect_msg), "Erro ao iniciar conexao (%s)", esp_err_to_name(err));
        if (s_wifi_mutex) xSemaphoreGive(s_wifi_mutex);
        free(arg);
        vTaskDelete(NULL);
        return;
    }

    EventBits_t bits = xEventGroupWaitBits(
        wifi_event_group,
        WIFI_CONNECTED_BIT | WIFI_FAIL_BIT,
        pdFALSE,
        pdFALSE,
        pdMS_TO_TICKS(12000)
    );

    s_sta_provisioning = false;

    if (bits & WIFI_CONNECTED_BIT) {
        snprintf(s_connect_state, sizeof(s_connect_state), "connected");
        snprintf(s_connect_msg, sizeof(s_connect_msg), "Conectado a %s! IP: %s", s_sta_ssid, s_current_ip);
        ESP_LOGI(TAG, "Provisionamento web concluido: %s", s_connect_msg);

        if (s_wifi_mutex) xSemaphoreGive(s_wifi_mutex);

        // Mantém SoftAP por 10 s para o cliente receber o novo IP via polling, depois desliga o AP
        if (was_ap) {
            vTaskDelay(pdMS_TO_TICKS(10000));
            if (s_wifi_mutex && xSemaphoreTake(s_wifi_mutex, pdMS_TO_TICKS(3000)) == pdTRUE) {
                if (s_sta_was_connected) {
                    esp_wifi_set_mode(WIFI_MODE_STA);
                    esp_wifi_set_ps(WIFI_PS_NONE);
                    strcpy(s_current_mode, "STA");
                    ESP_LOGI(TAG, "SoftAP encerrado. Operando exclusivamente em STA (%s).", s_current_ip);
                }
                xSemaphoreGive(s_wifi_mutex);
            }
        }
    } else {
        s_sta_autoconnect = false;
        esp_wifi_disconnect();
        snprintf(s_connect_state, sizeof(s_connect_state), "failed");
        snprintf(s_connect_msg, sizeof(s_connect_msg), "Falha ao conectar em '%s'. Verifique a senha.", s_sta_ssid);
        ESP_LOGW(TAG, "%s", s_connect_msg);
        if (!was_ap) {
            start_softap();
        }
        if (s_wifi_mutex) xSemaphoreGive(s_wifi_mutex);
    }

    free(arg);
    vTaskDelete(NULL);
}

esp_err_t wifi_connect_sta_async(const char* ssid, const char* password) {
    if (!ssid || ssid[0] == '\0' || strlen(ssid) > 32) {
        return ESP_ERR_INVALID_ARG;
    }
    if (password && strlen(password) > 64) {
        return ESP_ERR_INVALID_ARG;
    }
    if (strcmp(s_connect_state, "connecting") == 0) {
        return ESP_ERR_INVALID_STATE;
    }

    WifiConnectTaskArg* arg = (WifiConnectTaskArg*)malloc(sizeof(WifiConnectTaskArg));
    if (!arg) {
        return ESP_ERR_NO_MEM;
    }
    snprintf(arg->ssid, sizeof(arg->ssid), "%s", ssid);
    snprintf(arg->pass, sizeof(arg->pass), "%s", password ? password : "");

    snprintf(s_connect_state, sizeof(s_connect_state), "connecting");
    snprintf(s_connect_msg, sizeof(s_connect_msg), "Conectando a '%s'...", arg->ssid);

    if (xTaskCreate(wifi_connect_worker_task, "wifi_conn_task", 4096, arg, 3, NULL) != pdPASS) {
        free(arg);
        snprintf(s_connect_state, sizeof(s_connect_state), "failed");
        snprintf(s_connect_msg, sizeof(s_connect_msg), "Sem memoria para iniciar conexao");
        return ESP_ERR_NO_MEM;
    }
    return ESP_OK;
}

void wifi_get_runtime_status(WifiRuntimeStatus* out_status) {
    if (!out_status) return;
    memset(out_status, 0, sizeof(*out_status));
    snprintf(out_status->mode, sizeof(out_status->mode), "%s", s_current_mode);
    snprintf(out_status->ip, sizeof(out_status->ip), "%s", s_current_ip);
    snprintf(out_status->sta_ssid, sizeof(out_status->sta_ssid), "%s", s_sta_ssid);
    snprintf(out_status->connect_state, sizeof(out_status->connect_state), "%s", s_connect_state);
    snprintf(out_status->message, sizeof(out_status->message), "%s", s_connect_msg);
    out_status->rssi = wifi_get_rssi();
}

void wifi_init_auto() {
    load_wifi_credentials_from_nvs();

    if (!s_wifi_mutex) {
        s_wifi_mutex = xSemaphoreCreateMutex();
    }
    wifi_event_group = xEventGroupCreate();
    esp_netif_init();
    esp_event_loop_create_default();
    s_sta_netif = esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    esp_wifi_init(&cfg);

    esp_event_handler_instance_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &event_handler, NULL, NULL);
    esp_event_handler_instance_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &event_handler, NULL, NULL);

    if (strlen(s_sta_ssid) == 0) {
        ESP_LOGW(TAG, "Nenhum SSID STA configurado (NVS ou Kconfig). Iniciando em SoftAP.");
        start_softap();
        start_mdns();
        return;
    }

    wifi_config_t sta_config = {};
    copy_wifi_field(sta_config.sta.ssid, sizeof(sta_config.sta.ssid), s_sta_ssid);
    copy_wifi_field(sta_config.sta.password, sizeof(sta_config.sta.password), s_sta_pass);
    sta_config.sta.threshold.authmode = (strlen(s_sta_pass) > 0) ? WIFI_AUTH_WPA2_PSK : WIFI_AUTH_OPEN;

    s_sta_autoconnect = true;
    esp_wifi_set_mode(WIFI_MODE_STA);
    esp_wifi_set_config(WIFI_IF_STA, &sta_config);
    esp_wifi_start();

    // Desativa Modem Sleep para evitar latências no rádio
    esp_wifi_set_ps(WIFI_PS_NONE);

    ESP_LOGI(TAG, "Tentando conectar ao Wi-Fi '%s' por 5 segundos...", s_sta_ssid);

    // Aguarda até 5 segundos por conexão STA
    EventBits_t bits = xEventGroupWaitBits(
        wifi_event_group,
        WIFI_CONNECTED_BIT,
        pdFALSE,
        pdFALSE,
        pdMS_TO_TICKS(5000)
    );

    if (bits & WIFI_CONNECTED_BIT) {
        printf("\n=======================================================\n");
        printf(" MODO STATION (STA) CONECTADO COM SUCESSO!\n");
        printf(" Endereco IP: %s\n", s_current_ip);
        printf(" Acesse o Dashboard em: http://%s ou http://sugarcane.local\n", s_current_ip);
        printf("=======================================================\n\n");
    } else {
        // Fallback automático para SoftAP (AP+STA para permitir scan)
        start_softap();
    }

    start_mdns();
}
