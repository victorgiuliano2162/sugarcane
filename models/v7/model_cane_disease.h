#ifndef MODEL_CANE_DISEASE_H
#define MODEL_CANE_DISEASE_H

#include <stdint.h>

// ============================================================================
// Modelo TFLite Int8 Gerado Automaticamente para ESP32-S3 (TFLite Micro + esp-nn)
// Arquivo fonte: model_mbnet_int8.tflite
// ============================================================================

#define MODEL_INPUT_WIDTH       160
#define MODEL_INPUT_HEIGHT      160
#define MODEL_INPUT_CHANNELS    3
#define MODEL_NUM_CLASSES       11

#define MODEL_INPUT_SCALE       0.00784314f
#define MODEL_INPUT_ZERO_POINT  0
#define MODEL_OUTPUT_SCALE      0.00390625f
#define MODEL_OUTPUT_ZERO_POINT -128

static const char* kCategoryLabels[MODEL_NUM_CLASSES] = {
    "Banded Chlorosis",
    "Brown Spot",
    "BrownRust",
    "Dried Leaves",
    "Grassy shoot",
    "Healthy Leaves",
    "Pokkah Boeng",
    "Sett Rot",
    "Viral Disease",
    "Yellow Leaf",
    "smut"
};

// Conversão direta de pixel RGB888 (uint8_t [0..255]) para Int8 [-128..127] sem float:
static inline int8_t quantize_pixel_u8_to_i8(uint8_t pixel_u8) {
    return (int8_t)((int32_t)pixel_u8 - 128);
}

alignas(16) 

#endif // MODEL_CANE_DISEASE_H
