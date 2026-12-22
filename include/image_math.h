#pragma once
#include <stdint.h>

// Quantiza a media de um canal acumulado (0..255) com arredondamento inteiro
// para o dominio INT8 [-128, 127] (zero_point = 128) usado pelo TFLite Micro.
static inline int8_t quantize_box_channel(uint32_t sum, uint16_t count) {
    if (count == 0) return -128;
    uint16_t half_c = count >> 1;
    uint8_t val = (uint8_t)((sum + half_c) / count);
    return (int8_t)((int)val - 128);
}
