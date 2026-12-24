#pragma once
#include <cstdint>
#include <cstddef>

constexpr int kModelNumClasses = 6;
constexpr const char* kHealthyClassLabel = "Healthy";
constexpr int kMaxModelInputDim = 224;
constexpr size_t kMaxModelTensorBytes = kMaxModelInputDim * kMaxModelInputDim * 3;

bool classifier_prealloc_sram();
bool classifier_init();
bool classifier_switch_model(const char* rel_path);
bool classifier_run(uint32_t decode_time_ms, float chip_temp_c = 0.0f);

bool classifier_lock(uint32_t timeout_ms = 10000);
void classifier_unlock();

int8_t* classifier_get_input_ptr();
bool classifier_load_input_i8(const int8_t* src, size_t bytes);
int classifier_get_input_width();
int classifier_get_input_height();
size_t classifier_get_input_bytes();

size_t classifier_get_model_size_bytes();
size_t classifier_get_arena_used_bytes();
size_t classifier_get_arena_capacity_bytes();
size_t classifier_get_sram_scratch_bytes();
size_t classifier_get_worker_scratch_bytes();
bool classifier_is_worker_scratch_in_sram();
const char* classifier_get_active_model();

const char* classifier_get_json_results();
const char* classifier_get_top_label();
float classifier_get_top_score();
uint32_t classifier_get_last_inference_ms();

// ============================================================================
// [IMPLEMENTAÇÃO: OTIMIZAÇÃO SRAM INTERNA + FORK-JOIN DUAL-CORE ESP-NN]
// Ativa o worker Dual-Core nativo do esp-nn (esp_nn_dual_core_enable).
// IMPORTANTE: Deve ser chamado a partir da task/núcleo que executa a inferência
// (Core 1), para que o esp-nn fixe o worker auxiliar no núcleo oposto (Core 0).
// ============================================================================
void classifier_enable_dual_core();
