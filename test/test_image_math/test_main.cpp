#include <unity.h>
#include <stdint.h>
#include "image_math.h"

void test_box_average_rounding_and_zero_point() {
    TEST_ASSERT_EQUAL_INT8(-128, quantize_box_channel(0, 0));
    TEST_ASSERT_EQUAL_INT8(-128, quantize_box_channel(0, 4));
    TEST_ASSERT_EQUAL_INT8(0, quantize_box_channel(128 * 4, 4));
    TEST_ASSERT_EQUAL_INT8(127, quantize_box_channel(255 * 9, 9));
    // (10 + 1) / 3 = 3 -> 3 - 128 = -125
    TEST_ASSERT_EQUAL_INT8(-125, quantize_box_channel(10, 3));
    // (200 + 1) / 2 = 100 -> 100 - 128 = -28
    TEST_ASSERT_EQUAL_INT8(-28, quantize_box_channel(200, 2));
    // Arredondamento metade para cima: (1 + 1) / 2 = 1 -> -127
    TEST_ASSERT_EQUAL_INT8(-127, quantize_box_channel(1, 2));
}

void setUp(void) {}
void tearDown(void) {}

#ifdef ESP_PLATFORM
extern "C" void app_main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_box_average_rounding_and_zero_point);
    UNITY_END();
}
#else
int main(int argc, char** argv) {
    UNITY_BEGIN();
    RUN_TEST(test_box_average_rounding_and_zero_point);
    return UNITY_END();
}
#endif
