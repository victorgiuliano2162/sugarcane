#pragma once
#include <cstdint>
#include <cstddef>

/**
 * Função principal ativa na pipeline de execução do firmware (Modo 7: RGB8888 24-bit + Box Averaging).
 * Quando target_w/target_h são 0, consulta dinamicamente as dimensões do modelo TFLite ativo
 * (160x160, 192x192 ou 224x224) via classifier_get_input_width/height().
 */
bool process_jpeg(uint8_t* jpeg_buffer, size_t jpeg_size, int8_t* target_tensor,
                  int target_w = 0, int target_h = 0);

bool process_jpeg_option_a_boxavg_rgb565(uint8_t* jpeg_buffer, size_t jpeg_size, int8_t* target_tensor,
                                         int target_w = 0, int target_h = 0);

bool process_jpeg_option_b_fastlut_rgb8888(uint8_t* jpeg_buffer, size_t jpeg_size, int8_t* target_tensor,
                                           int target_w = 0, int target_h = 0);

bool process_jpeg_option_c_boxavg_rgb8888(uint8_t* jpeg_buffer, size_t jpeg_size, int8_t* target_tensor,
                                          int target_w = 0, int target_h = 0);
