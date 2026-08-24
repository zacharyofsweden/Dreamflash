#include "cpu_kernels.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(condition, message)                                             \
    do {                                                                      \
        ++g_checks;                                                           \
        if (!(condition)) {                                                   \
            std::printf("  FAIL: %s (%s:%d)\n", (message), __FILE__, __LINE__); \
            ++g_failures;                                                     \
        }                                                                     \
    } while (0)

static uint16_t float_to_half(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exponent = (bits >> 23) & 0xffu;
    const uint32_t mantissa = bits & 0x7fffffu;
    if (exponent == 0xffu) return static_cast<uint16_t>(sign | 0x7c00u | (mantissa != 0));
    if (exponent > 142u) return static_cast<uint16_t>(sign | 0x7c00u);
    if (exponent < 113u) return static_cast<uint16_t>(sign);
    return static_cast<uint16_t>(sign | ((exponent - 112u) << 10) | (mantissa >> 13));
}

static std::vector<uint8_t> make_block(dreamflash_quant_type_t type, float scale) {
    std::vector<uint8_t> block(dreamflash_quant_block_size(type), 0);
    const uint16_t half = float_to_half(scale);
    std::memcpy(block.data(), &half, sizeof(half));
    if (type == DREAMFLASH_QUANT_Q2_K || type == DREAMFLASH_QUANT_Q4_K_M) {
        const uint16_t zero = 0;
        std::memcpy(block.data() + sizeof(half), &zero, sizeof(zero));
        if (type == DREAMFLASH_QUANT_Q2_K) {
            std::fill(block.begin() + 4, block.begin() + 20, 1);
            std::fill(block.begin() + 20, block.end(), 1);
        } else {
            std::fill(block.begin() + 4, block.begin() + 16, 1);
            std::fill(block.begin() + 16, block.end(), 0x11);
        }
    }
    if (type == DREAMFLASH_QUANT_Q8_0) {
        for (size_t i = 2; i < block.size(); ++i) block[i] = 1;
    }
    return block;
}

static void test_dequantize_known_blocks() {
    std::printf("test_dequantize_known_blocks\n");
    const dreamflash_quant_type_t types[] = {
        DREAMFLASH_QUANT_Q8_0,
        DREAMFLASH_QUANT_Q2_K,
        DREAMFLASH_QUANT_Q4_K_M,
        DREAMFLASH_QUANT_IQ2_XXS,
        DREAMFLASH_QUANT_IQ3_XXS,
    };
    for (const auto type : types) {
        const size_t elements = dreamflash_quant_block_elements(type);
        const auto block = make_block(type, 2.0f);
        std::vector<float> output(elements, 0.0f);
        CHECK(dreamflash_dequantize_row(type, block.data(), 1, output.data(), output.size()) == 0,
              "one valid block should dequantize");
        CHECK(std::isfinite(output.front()), "dequantized output must be finite");
        CHECK(output.front() != 0.0f, "known non-zero block should produce non-zero output");
    }
}

static void test_gemv_matches_dequantized_reference() {
    std::printf("test_gemv_matches_dequantized_reference\n");
    const dreamflash_quant_type_t types[] = {
        DREAMFLASH_QUANT_Q8_0,
        DREAMFLASH_QUANT_Q2_K,
        DREAMFLASH_QUANT_Q4_K_M,
        DREAMFLASH_QUANT_IQ2_XXS,
        DREAMFLASH_QUANT_IQ3_XXS,
    };
    for (const auto type : types) {
        const size_t cols = dreamflash_quant_block_elements(type);
        const auto block = make_block(type, 2.0f);
        std::vector<float> input(cols, 1.0f);
        std::vector<float> weights(cols, 0.0f);
        CHECK(dreamflash_dequantize_row(type, block.data(), 1, weights.data(), cols) == 0,
              "reference dequantization should succeed");
        float reference = 0.0f;
        for (size_t i = 0; i < cols; ++i) reference += weights[i] * input[i];

        float result = 0.0f;
        CHECK(dreamflash_gemv(type, block.data(), 1, cols, input.data(), &result, 1,
                              DREAMFLASH_CPU_ISA_SCALAR) == 0,
              "scalar GEMV should succeed");
        CHECK(std::fabs(result - reference) < 1e-4f * (1.0f + std::fabs(reference)),
              "GEMV should match dequantized reference");

        float threaded = 0.0f;
        CHECK(dreamflash_gemv(type, block.data(), 1, cols, input.data(), &threaded, 2,
                              DREAMFLASH_CPU_ISA_AUTO) == 0,
              "threaded GEMV should succeed");
        CHECK(std::fabs(threaded - reference) < 1e-4f * (1.0f + std::fabs(reference)),
              "runtime-dispatched GEMV should match reference");
    }
}

static void test_fused_mlp_forward() {
    std::printf("test_fused_mlp_forward\n");
    constexpr size_t input_size = 32;
    constexpr size_t hidden_size = 32;
    constexpr size_t output_size = 1;
    const auto gate_block = make_block(DREAMFLASH_QUANT_Q8_0, 1.0f);
    const auto up_block = make_block(DREAMFLASH_QUANT_Q8_0, 1.0f);
    const auto down_block = make_block(DREAMFLASH_QUANT_Q8_0, 1.0f);
    std::vector<uint8_t> gate_storage(hidden_size * gate_block.size());
    std::vector<uint8_t> up_storage(hidden_size * up_block.size());
    for (size_t row = 0; row < hidden_size; ++row) {
        std::memcpy(gate_storage.data() + row * gate_block.size(), gate_block.data(), gate_block.size());
        std::memcpy(up_storage.data() + row * up_block.size(), up_block.data(), up_block.size());
    }
    const dreamflash_quant_matrix_t gate = {
        gate_storage.data(), hidden_size, input_size, DREAMFLASH_QUANT_Q8_0};
    const dreamflash_quant_matrix_t up = {
        up_storage.data(), hidden_size, input_size, DREAMFLASH_QUANT_Q8_0};
    const dreamflash_quant_matrix_t down = {
        down_block.data(), output_size, hidden_size, DREAMFLASH_QUANT_Q8_0};
    std::vector<float> input(input_size, 1.0f);
    float output[output_size] = {0.0f};
    CHECK(dreamflash_mlp_forward(&gate, &up, &down, input.data(), output, 2,
                                 DREAMFLASH_CPU_ISA_AUTO) == 0,
          "fused MLP should succeed");
    CHECK(std::isfinite(output[0]) && output[0] > 0.0f,
          "fused MLP should produce a positive finite output");
}

int main() {
    test_dequantize_known_blocks();
    test_gemv_matches_dequantized_reference();
    test_fused_mlp_forward();
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
