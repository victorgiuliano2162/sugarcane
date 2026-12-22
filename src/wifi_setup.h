#pragma once
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include "esp_err.h"

struct WifiScanEntry {
    char ssid[33];
    int8_t rssi;
    uint8_t channel;
    uint8_t authmode;
    bool is_open;
};

struct WifiRuntimeStatus {
    char mode[16];
    char ip[32];
    char sta_ssid[33];
    char connect_state[16]; // "idle", "connecting", "connected", "failed"
    char message[96];
    int8_t rssi;
};

void wifi_init_auto();
inline void wifi_init_sta() { wifi_init_auto(); }
const char* wifi_get_mode_str();
int8_t wifi_get_rssi();
const char* wifi_get_ip_str();
const char* wifi_get_sta_ssid();

esp_err_t wifi_scan_networks(WifiScanEntry* out_list, size_t max_entries, size_t* out_count);
esp_err_t wifi_connect_sta_async(const char* ssid, const char* password);
void wifi_get_runtime_status(WifiRuntimeStatus* out_status);
