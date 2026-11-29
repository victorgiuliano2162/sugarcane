#include "image_processor.h"
#include "tflite_classifier.h"
#include <cstring>
#include <cstdlib>
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "JPEGDEC.h"

static const char* TAG = "IMG_PROC";

static JPEGDEC jpeg;
static int8_t* out_tensor = nullptr;
static int original_w = 0;
static int original_h = 0;
static int effective_w = 0;
static int effective_h = 0;

static constexpr int MAX_TARGET_W = kMaxModelInputDim; // 224
static constexpr int MAX_TARGET_H = kMaxModelInputDim; // 224
static constexpr int CHANNELS = 3;
static constexpr int MAX_TOTAL_TARGET_PIXELS = MAX_TARGET_W * MAX_TARGET_H; // 50.176 pixels
static constexpr int MAX_LUT_DIM = 4096;

static int s_target_w = MAX_TARGET_W;
static int s_target_h = MAX_TARGET_H;
static int s_total_target_pixels = MAX_TOTAL_TARGET_PIXELS;

static void sync_target_dimensions(int req_w, int req_h) {
    int w = (req_w > 0) ? req_w : classifier_get_input_width();
    int h = (req_h > 0) ? req_h : classifier_get_input_height();
    if (w < 1) w = 1;
    if (h < 1) h = 1;
    if (w > MAX_TARGET_W) w = MAX_TARGET_W;
    if (h > MAX_TARGET_H) h = MAX_TARGET_H;
    s_target_w = w;
    s_target_h = h;
    s_total_target_pixels = s_target_w * s_target_h;
}

// Estrutura compacta de 8 bytes (64 bits) alinhada para acumulação na Octal PSRAM.
// Em 224x224 ocupa 50.176 * 8 = 401.408 bytes (392 KB) na PSRAM de 8 MB.
struct alignas(8) BoxAccumulator {
    uint16_t sum_r;
    uint16_t sum_g;
    uint16_t sum_b;
    uint16_t count;
};

static BoxAccumulator* s_box_acc = nullptr;

// Tabelas de busca rápida (Look-Up Tables) na SRAM para a Opção B (FastLUT)
static uint16_t s_target_src_x[MAX_TARGET_W];
static uint16_t s_target_src_y[MAX_TARGET_H];

// Tabelas de mapeamento direto src -> dst na SRAM (uint8_t suporta até 255; seguro para 160/192/224)
static uint8_t s_src_to_dst_x[MAX_LUT_DIM];
static uint8_t s_src_to_dst_y[MAX_LUT_DIM];

static void build_src_to_dst_lut(int w, int h) {
    int limit_w = (w < MAX_LUT_DIM) ? w : MAX_LUT_DIM;
    int limit_h = (h < MAX_LUT_DIM) ? h : MAX_LUT_DIM;
    for (int x = 0; x < limit_w; x++) {
        s_src_to_dst_x[x] = (uint8_t)((x * s_target_w) / w);
    }
    for (int y = 0; y < limit_h; y++) {
        s_src_to_dst_y[y] = (uint8_t)((y * s_target_h) / h);
    }
}

static bool ensure_box_accumulator_allocated() {
    if (s_box_acc != nullptr) {
        return true;
    }
    size_t bytes = MAX_TOTAL_TARGET_PIXELS * sizeof(BoxAccumulator); // 401.408 bytes (392 KB)
    s_box_acc = (BoxAccumulator*)heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM);
    if (!s_box_acc) {
        s_box_acc = (BoxAccumulator*)malloc(bytes);
    }
    if (!s_box_acc) {
        ESP_LOGE(TAG, "Falha ao alocar buffer BoxAccumulator (%u bytes) na PSRAM!", (unsigned)bytes);
        return false;
    }
    ESP_LOGI(TAG, "Buffer BoxAccumulator (%u KB, ate %dx%d) alocado na Octal PSRAM com sucesso",
             (unsigned)(bytes / 1024), MAX_TARGET_W, MAX_TARGET_H);
    return true;
}

static void finalize_box_average_to_tensor(int8_t* target_tensor) {
    // Primeiro converte todas as células válidas (count > 0); marca vazias com sentinelas para upscaling
    bool has_empty = false;
    for (int k = 0; k < s_total_target_pixels; k++) {
        uint16_t c = s_box_acc[k].count;
        int index = k * CHANNELS;
        if (c > 0) {
            uint16_t half_c = c >> 1;
            uint8_t r = (uint8_t)(((uint32_t)s_box_acc[k].sum_r + half_c) / c);
            uint8_t g = (uint8_t)(((uint32_t)s_box_acc[k].sum_g + half_c) / c);
            uint8_t b = (uint8_t)(((uint32_t)s_box_acc[k].sum_b + half_c) / c);

            target_tensor[index + 0] = (int8_t)((int)r - 128);
            target_tensor[index + 1] = (int8_t)((int)g - 128);
            target_tensor[index + 2] = (int8_t)((int)b - 128);
        } else {
            has_empty = true;
            target_tensor[index + 0] = -128;
            target_tensor[index + 1] = -128;
            target_tensor[index + 2] = -128;
        }
    }

    // Correção de upscaling (imagens < target_w ou < target_h, ex.: D1 < 192px):
    // preenche células count == 0 por vizinho válido mais próximo horizontal e depois vertical,
    // evitando listras/grade preta artificial no microcontrolador.
    if (has_empty) {
        for (int y = 0; y < s_target_h; y++) {
            int row_base = y * s_target_w;
            int last_valid_x = -1;
            for (int x = 0; x < s_target_w; x++) {
                if (s_box_acc[row_base + x].count > 0) {
                    last_valid_x = x;
                } else if (last_valid_x >= 0) {
                    int dst_i = (row_base + x) * CHANNELS;
                    int src_i = (row_base + last_valid_x) * CHANNELS;
                    target_tensor[dst_i + 0] = target_tensor[src_i + 0];
                    target_tensor[dst_i + 1] = target_tensor[src_i + 1];
                    target_tensor[dst_i + 2] = target_tensor[src_i + 2];
                    s_box_acc[row_base + x].count = 1;
                }
            }
            for (int x = s_target_w - 2; x >= 0; x--) {
                if (s_box_acc[row_base + x].count == 0 && s_box_acc[row_base + x + 1].count > 0) {
                    int dst_i = (row_base + x) * CHANNELS;
                    int src_i = (row_base + x + 1) * CHANNELS;
                    target_tensor[dst_i + 0] = target_tensor[src_i + 0];
                    target_tensor[dst_i + 1] = target_tensor[src_i + 1];
                    target_tensor[dst_i + 2] = target_tensor[src_i + 2];
                    s_box_acc[row_base + x].count = 1;
                }
            }
        }
        int last_valid_y = -1;
        for (int y = 0; y < s_target_h; y++) {
            if (s_box_acc[y * s_target_w].count > 0) {
                last_valid_y = y;
            } else if (last_valid_y >= 0) {
                memcpy(target_tensor + y * s_target_w * CHANNELS,
                       target_tensor + last_valid_y * s_target_w * CHANNELS,
                       (size_t)s_target_w * CHANNELS);
                s_box_acc[y * s_target_w].count = 1;
            }
        }
        for (int y = s_target_h - 2; y >= 0; y--) {
            if (s_box_acc[y * s_target_w].count == 0 && s_box_acc[(y + 1) * s_target_w].count > 0) {
                memcpy(target_tensor + y * s_target_w * CHANNELS,
                       target_tensor + (y + 1) * s_target_w * CHANNELS,
                       (size_t)s_target_w * CHANNELS);
                s_box_acc[y * s_target_w].count = 1;
            }
        }
    }
}

// ============================================================================
// 1. OPÇÃO A (Modo 5): RGB565 + Box Averaging
// ============================================================================
static int JPEGDraw_OptionA_BoxAvg_RGB565(JPEGDRAW* pDraw) {
    if (!s_box_acc) return 0;

    uint16_t* pPixels = pDraw->pPixels;

    for (int j = 0; j < pDraw->iHeight; j++) {
        int src_y = pDraw->y + j;
        if (src_y >= original_h) continue;

        int dst_y = (src_y < MAX_LUT_DIM) ? s_src_to_dst_y[src_y] : ((src_y * s_target_h) / original_h);
        if (dst_y >= s_target_h) continue;

        int row_offset = j * pDraw->iWidth;
        int dst_row_offset = dst_y * s_target_w;

        for (int i = 0; i < pDraw->iWidth; i++) {
            int src_x = pDraw->x + i;
            if (src_x >= original_w) continue;

            int dst_x = (src_x < MAX_LUT_DIM) ? s_src_to_dst_x[src_x] : ((src_x * s_target_w) / original_w);
            if (dst_x >= s_target_w) continue;

            uint16_t pixel = pPixels[row_offset + i];

            uint8_t r = (pixel & 0xF800) >> 8;
            uint8_t g = (pixel & 0x07E0) >> 3;
            uint8_t b = (pixel & 0x001F) << 3;

            BoxAccumulator& acc = s_box_acc[dst_row_offset + dst_x];
            acc.sum_r += r;
            acc.sum_g += g;
            acc.sum_b += b;
            acc.count++;
        }
    }
    return 1;
}

bool process_jpeg_option_a_boxavg_rgb565(uint8_t* jpeg_buffer, size_t jpeg_size, int8_t* target_tensor,
                                         int target_w, int target_h) {
    if (!target_tensor || !ensure_box_accumulator_allocated()) return false;
    sync_target_dimensions(target_w, target_h);

    memset(s_box_acc, 0, s_total_target_pixels * sizeof(BoxAccumulator));

    if (jpeg.openRAM(jpeg_buffer, jpeg_size, JPEGDraw_OptionA_BoxAvg_RGB565)) {
        original_w = jpeg.getWidth();
        original_h = jpeg.getHeight();
        build_src_to_dst_lut(original_w, original_h);
        jpeg.setPixelType(RGB565_LITTLE_ENDIAN);
        jpeg.decode(0, 0, 0);
        jpeg.close();

        finalize_box_average_to_tensor(target_tensor);
        return true;
    }
    return false;
}

// ============================================================================
// 2. OPÇÃO B (Modo 4): RGB8888 Nativo (24-bit) + FastLUT
// ============================================================================
static int JPEGDraw_OptionB_FastLUT_RGB8888(JPEGDRAW* pDraw) {
    if (!out_tensor) return 0;

    uint32_t* pPixels32 = (uint32_t*)pDraw->pPixels;
    int y_start = pDraw->y;
    int y_end = pDraw->y + pDraw->iHeight;
    int x_start = pDraw->x;
    int x_end = pDraw->x + pDraw->iWidth;

    for (int dst_y = 0; dst_y < s_target_h; dst_y++) {
        int sy = s_target_src_y[dst_y];
        if (sy < y_start || sy >= y_end) continue;

        int local_y = sy - y_start;
        int row_offset = local_y * pDraw->iWidth;

        for (int dst_x = 0; dst_x < s_target_w; dst_x++) {
            int sx = s_target_src_x[dst_x];
            if (sx < x_start || sx >= x_end) continue;

            int local_x = sx - x_start;
            uint32_t pixel32 = pPixels32[row_offset + local_x];

            uint8_t r = (uint8_t)(pixel32 & 0xFF);
            uint8_t g = (uint8_t)((pixel32 >> 8) & 0xFF);
            uint8_t b = (uint8_t)((pixel32 >> 16) & 0xFF);

            int index = ((dst_y * s_target_w) + dst_x) * CHANNELS;
            out_tensor[index + 0] = (int8_t)((int)r - 128);
            out_tensor[index + 1] = (int8_t)((int)g - 128);
            out_tensor[index + 2] = (int8_t)((int)b - 128);
        }
    }
    return 1;
}

bool process_jpeg_option_b_fastlut_rgb8888(uint8_t* jpeg_buffer, size_t jpeg_size, int8_t* target_tensor,
                                           int target_w, int target_h) {
    if (!target_tensor) return false;
    sync_target_dimensions(target_w, target_h);
    out_tensor = target_tensor;

    if (jpeg.openRAM(jpeg_buffer, jpeg_size, JPEGDraw_OptionB_FastLUT_RGB8888)) {
        original_w = jpeg.getWidth();
        original_h = jpeg.getHeight();

        for (int x = 0; x < original_w; x++) {
            int dx = (x * s_target_w) / original_w;
            if (dx < s_target_w) s_target_src_x[dx] = (uint16_t)x;
        }
        for (int y = 0; y < original_h; y++) {
            int dy = (y * s_target_h) / original_h;
            if (dy < s_target_h) s_target_src_y[dy] = (uint16_t)y;
        }

        jpeg.setPixelType(RGB8888);
        jpeg.decode(0, 0, 0);
        jpeg.close();
        return true;
    }
    return false;
}

// ============================================================================
// 3. [ATIVA NA PIPELINE] OPÇÃO C (Modo 7 Otimizado): RGB8888 Nativo (24-bit) +
//    Scale Reduction Adaptativo no IDCT + Box Averaging Dinâmico (160/192/224)
// ============================================================================
static int JPEGDraw_OptionC_BoxAvg_RGB8888(JPEGDRAW* pDraw) {
    if (!s_box_acc) return 0;

    uint32_t* pPixels32 = (uint32_t*)pDraw->pPixels;
    int draw_w = (pDraw->iWidthUsed > 0 && pDraw->iWidthUsed <= pDraw->iWidth) ? pDraw->iWidthUsed : pDraw->iWidth;
    int draw_h = pDraw->iHeight;

    for (int j = 0; j < draw_h; j++) {
        int src_y = pDraw->y + j;
        if (src_y >= effective_h) continue;

        int dst_y = (src_y < MAX_LUT_DIM) ? s_src_to_dst_y[src_y] : ((src_y * s_target_h) / effective_h);
        if (dst_y >= s_target_h) continue;

        int row_offset = j * pDraw->iWidth;
        int dst_row_offset = dst_y * s_target_w;

        for (int i = 0; i < draw_w; i++) {
            int src_x = pDraw->x + i;
            if (src_x >= effective_w) continue;

            int dst_x = (src_x < MAX_LUT_DIM) ? s_src_to_dst_x[src_x] : ((src_x * s_target_w) / effective_w);
            if (dst_x >= s_target_w) continue;

            uint32_t pixel32 = pPixels32[row_offset + i];

            uint8_t r = (uint8_t)(pixel32 & 0xFF);
            uint8_t g = (uint8_t)((pixel32 >> 8) & 0xFF);
            uint8_t b = (uint8_t)((pixel32 >> 16) & 0xFF);

            BoxAccumulator& acc = s_box_acc[dst_row_offset + dst_x];
            acc.sum_r += r;
            acc.sum_g += g;
            acc.sum_b += b;
            acc.count++;
        }
    }
    return 1;
}

bool process_jpeg_option_c_boxavg_rgb8888(uint8_t* jpeg_buffer, size_t jpeg_size, int8_t* target_tensor,
                                          int target_w, int target_h) {
    if (!target_tensor || !ensure_box_accumulator_allocated()) return false;
    sync_target_dimensions(target_w, target_h);

    memset(s_box_acc, 0, s_total_target_pixels * sizeof(BoxAccumulator));

    if (jpeg.openRAM(jpeg_buffer, jpeg_size, JPEGDraw_OptionC_BoxAvg_RGB8888)) {
        original_w = jpeg.getWidth();
        original_h = jpeg.getHeight();

        // Scale Reduction Adaptativo no IDCT garantindo SEMPRE effective >= s_target
        int scale_option = 0;
        int scale_shift = 0;
        if ((original_w >> 2) >= s_target_w && (original_h >> 2) >= s_target_h) {
            scale_option = JPEG_SCALE_QUARTER;
            scale_shift = 2;
        } else if ((original_w >> 1) >= s_target_w && (original_h >> 1) >= s_target_h) {
            scale_option = JPEG_SCALE_HALF;
            scale_shift = 1;
        } else {
            scale_option = 0;
            scale_shift = 0;
        }

        int iAdjust = (1 << scale_shift) - 1;
        effective_w = (original_w + iAdjust) >> scale_shift;
        effective_h = (original_h + iAdjust) >> scale_shift;

        build_src_to_dst_lut(effective_w, effective_h);
        jpeg.setPixelType(RGB8888);
        jpeg.decode(0, 0, scale_option);
        jpeg.close();

        finalize_box_average_to_tensor(target_tensor);
        return true;
    }
    return false;
}

bool process_jpeg(uint8_t* jpeg_buffer, size_t jpeg_size, int8_t* target_tensor,
                  int target_w, int target_h) {
    return process_jpeg_option_c_boxavg_rgb8888(jpeg_buffer, jpeg_size, target_tensor, target_w, target_h);
}
