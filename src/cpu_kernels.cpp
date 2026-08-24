/** CPU dequantization and fused expert GEMV kernels. */

#include "cpu_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386) || defined(_M_IX86)
#define DREAMFLASH_X86 1
#include <immintrin.h>
#else
#define DREAMFLASH_X86 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define DREAMFLASH_TARGET_AVX2 __attribute__((target("avx2,fma")))
#define DREAMFLASH_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,fma")))
#else
#define DREAMFLASH_TARGET_AVX2
#define DREAMFLASH_TARGET_AVX512
#endif

#include "cpu_iq_tables.inc"

namespace {

constexpr size_t kQkK = 256;
constexpr size_t kQk8 = 32;

uint16_t load_u16(const unsigned char *p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

uint32_t load_u32(const unsigned char *p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

float half_to_float(const unsigned char *p) {
    const uint16_t value = load_u16(p);
    const uint32_t sign = static_cast<uint32_t>(value & 0x8000u) << 16;
    const uint32_t exponent = (value >> 10) & 0x1fu;
    const uint32_t mantissa = value & 0x3ffu;
    uint32_t bits = sign;
    if (exponent == 0) {
        if (mantissa != 0) {
            uint32_t normalized = mantissa;
            uint32_t shift = 0;
            while ((normalized & 0x400u) == 0) {
                normalized <<= 1;
                ++shift;
            }
            bits |= (127u - 14u - shift) << 23;
            bits |= (normalized & 0x3ffu) << 13;
        }
    } else if (exponent == 0x1fu) {
        bits |= 0x7f800000u | (mantissa << 13);
    } else {
        bits |= (exponent + 112u) << 23;
        bits |= mantissa << 13;
    }
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

size_t block_size(dreamflash_quant_type_t type) {
    switch (type) {
        case DREAMFLASH_QUANT_IQ2_XXS: return 66;
        case DREAMFLASH_QUANT_Q2_K: return 84;
        case DREAMFLASH_QUANT_IQ3_XXS: return 98;
        case DREAMFLASH_QUANT_Q4_K_M: return 144;
        case DREAMFLASH_QUANT_Q8_0: return 34;
    }
    return 0;
}

size_t block_elements(dreamflash_quant_type_t type) {
    switch (type) {
        case DREAMFLASH_QUANT_IQ2_XXS:
        case DREAMFLASH_QUANT_Q2_K:
        case DREAMFLASH_QUANT_IQ3_XXS:
        case DREAMFLASH_QUANT_Q4_K_M: return kQkK;
        case DREAMFLASH_QUANT_Q8_0: return kQk8;
    }
    return 0;
}

void dequant_q8_0(const unsigned char *block, float *out) {
    const float d = half_to_float(block);
    for (size_t i = 0; i < kQk8; ++i) out[i] = d * static_cast<int8_t>(block[2 + i]);
}

void dequant_q2_k(const unsigned char *block, float *out) {
    const float d = half_to_float(block);
    const float minimum = half_to_float(block + 2);
    const unsigned char *scales = block + 4;
    const unsigned char *quants = block + 20;
    size_t output = 0;
    int scale_index = 0;
    for (size_t super = 0; super < kQkK; super += 128) {
        for (int shift = 0; shift < 8; shift += 2) {
            const unsigned char scale0 = scales[scale_index++];
            const float d0 = d * (scale0 & 0xfu);
            const float m0 = minimum * (scale0 >> 4);
            for (int i = 0; i < 16; ++i) out[output++] = d0 * ((quants[i] >> shift) & 3u) - m0;

            const unsigned char scale1 = scales[scale_index++];
            const float d1 = d * (scale1 & 0xfu);
            const float m1 = minimum * (scale1 >> 4);
            for (int i = 0; i < 16; ++i) out[output++] = d1 * ((quants[16 + i] >> shift) & 3u) - m1;
        }
        quants += 32;
    }
}

void get_scale_min_k4(int index, const unsigned char *scales, unsigned char &scale,
                      unsigned char &minimum) {
    if (index < 4) {
        scale = scales[index] & 63u;
        minimum = scales[index + 4] & 63u;
    } else {
        scale = static_cast<unsigned char>((scales[index + 4] & 0xfu) |
                                            ((scales[index - 4] >> 6) << 4));
        minimum = static_cast<unsigned char>((scales[index + 4] >> 4) |
                                              ((scales[index] >> 6) << 4));
    }
}

void dequant_q4_k(const unsigned char *block, float *out) {
    const float d = half_to_float(block);
    const float minimum_scale = half_to_float(block + 2);
    const unsigned char *scales = block + 4;
    const unsigned char *quants = block + 16;
    size_t output = 0;
    for (int index = 0; index < 8; index += 2) {
        unsigned char scale = 0;
        unsigned char minimum = 0;
        get_scale_min_k4(index, scales, scale, minimum);
        const float d0 = d * scale;
        const float m0 = minimum_scale * minimum;
        get_scale_min_k4(index + 1, scales, scale, minimum);
        const float d1 = d * scale;
        const float m1 = minimum_scale * minimum;
        for (int i = 0; i < 32; ++i) out[output++] = d0 * (quants[i] & 0xfu) - m0;
        for (int i = 0; i < 32; ++i) out[output++] = d1 * (quants[i] >> 4) - m1;
        quants += 32;
    }
}

uint8_t grid_byte(uint64_t grid, size_t index) {
    return static_cast<uint8_t>(grid >> (index * 8));
}

uint8_t grid_byte(uint32_t grid, size_t index) {
    return static_cast<uint8_t>(grid >> (index * 8));
}

void dequant_iq2_xxs(const unsigned char *block, float *out) {
    const float d = half_to_float(block);
    const unsigned char *qs = block + 2;
    size_t output = 0;
    for (size_t block32 = 0; block32 < kQkK / 32; ++block32) {
        const uint32_t aux0 = load_u32(qs + 8 * block32);
        const uint32_t aux1 = load_u32(qs + 8 * block32 + 4);
        const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
        for (int group = 0; group < 4; ++group) {
            const uint8_t *grid_indices = qs + 8 * block32;
            const uint8_t grid_index = grid_indices[group];
            const uint8_t signs = k_iq2_signs[(aux1 >> (7 * group)) & 127u];
            const uint64_t grid = k_iq2_xxs_grid[grid_index];
            for (size_t i = 0; i < 8; ++i) {
                const float sign = (signs & k_iq2_mask[i]) ? -1.0f : 1.0f;
                out[output++] = db * grid_byte(grid, i) * sign;
            }
        }
        (void)aux0;
    }
}

void dequant_iq3_xxs(const unsigned char *block, float *out) {
    const float d = half_to_float(block);
    const unsigned char *qs = block + 2;
    const unsigned char *scales_and_signs = qs + kQkK / 4;
    size_t output = 0;
    for (size_t block32 = 0; block32 < kQkK / 32; ++block32) {
        const uint32_t aux = load_u32(scales_and_signs + 4 * block32);
        const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const unsigned char *group_quants = qs + 8 * block32;
        for (int group = 0; group < 4; ++group) {
            const uint8_t signs = k_iq2_signs[(aux >> (7 * group)) & 127u];
            const uint32_t grid0 = k_iq3_xxs_grid[group_quants[2 * group]];
            const uint32_t grid1 = k_iq3_xxs_grid[group_quants[2 * group + 1]];
            for (size_t i = 0; i < 4; ++i) {
                const float sign0 = (signs & k_iq2_mask[i]) ? -1.0f : 1.0f;
                const float sign1 = (signs & k_iq2_mask[i + 4]) ? -1.0f : 1.0f;
                out[output + i] = db * grid_byte(grid0, i) * sign0;
                out[output + 4 + i] = db * grid_byte(grid1, i) * sign1;
            }
            output += 8;
        }
    }
}

void dequant_block(dreamflash_quant_type_t type, const unsigned char *block, float *out) {
    switch (type) {
        case DREAMFLASH_QUANT_IQ2_XXS: dequant_iq2_xxs(block, out); return;
        case DREAMFLASH_QUANT_Q2_K: dequant_q2_k(block, out); return;
        case DREAMFLASH_QUANT_IQ3_XXS: dequant_iq3_xxs(block, out); return;
        case DREAMFLASH_QUANT_Q4_K_M: dequant_q4_k(block, out); return;
        case DREAMFLASH_QUANT_Q8_0: dequant_q8_0(block, out); return;
    }
}

float dot_scalar(const float *weights, const float *input, size_t length) {
    float sum = 0.0f;
    for (size_t i = 0; i < length; ++i) sum += weights[i] * input[i];
    return sum;
}

#if DREAMFLASH_X86
DREAMFLASH_TARGET_AVX2 float dot_avx2(const float *weights, const float *input, size_t length) {
    __m256 sum = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= length; i += 8) {
        sum = _mm256_fmadd_ps(_mm256_loadu_ps(weights + i), _mm256_loadu_ps(input + i), sum);
    }
    float lanes[8];
    _mm256_storeu_ps(lanes, sum);
    float result = lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7];
    for (; i < length; ++i) result += weights[i] * input[i];
    return result;
}

DREAMFLASH_TARGET_AVX512 float dot_avx512(const float *weights, const float *input, size_t length) {
    __m512 sum = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= length; i += 16) {
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(weights + i), _mm512_loadu_ps(input + i), sum);
    }
    float lanes[16];
    _mm512_storeu_ps(lanes, sum);
    float result = 0.0f;
    for (float lane : lanes) result += lane;
    for (; i < length; ++i) result += weights[i] * input[i];
    return result;
}

DREAMFLASH_TARGET_AVX2 float dot_q8_avx2(const unsigned char *block, const float *input) {
    const float d = half_to_float(block);
    __m256 sum = _mm256_setzero_ps();
    for (size_t offset = 0; offset < kQk8; offset += 8) {
        const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(block + 2 + offset));
        const __m256i q32 = _mm256_cvtepi8_epi32(q8);
        const __m256 q = _mm256_cvtepi32_ps(q32);
        sum = _mm256_fmadd_ps(_mm256_mul_ps(q, _mm256_set1_ps(d)),
                              _mm256_loadu_ps(input + offset), sum);
    }
    float lanes[8];
    _mm256_storeu_ps(lanes, sum);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7];
}

DREAMFLASH_TARGET_AVX512 float dot_q8_avx512(const unsigned char *block, const float *input) {
    const float d = half_to_float(block);
    __m512 sum = _mm512_setzero_ps();
    for (size_t offset = 0; offset < kQk8; offset += 16) {
        const __m128i q8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(block + 2 + offset));
        const __m512i q32 = _mm512_cvtepi8_epi32(q8);
        const __m512 q = _mm512_cvtepi32_ps(q32);
        sum = _mm512_fmadd_ps(_mm512_mul_ps(q, _mm512_set1_ps(d)),
                              _mm512_loadu_ps(input + offset), sum);
    }
    float lanes[16];
    _mm512_storeu_ps(lanes, sum);
    float result = 0.0f;
    for (float lane : lanes) result += lane;
    return result;
}
#endif

bool has_avx2() {
#if DREAMFLASH_X86 && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#elif DREAMFLASH_X86 && defined(_MSC_VER)
    int registers[4] = {0};
    __cpuidex(registers, 1, 0);
    const bool osxsave = (registers[2] & (1 << 27)) != 0;
    const bool fma = (registers[2] & (1 << 12)) != 0;
    __cpuidex(registers, 7, 0);
    return osxsave && fma && (registers[1] & (1 << 5)) != 0;
#else
    return false;
#endif
}

bool has_avx512() {
#if DREAMFLASH_X86 && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

dreamflash_cpu_isa_t select_isa(dreamflash_cpu_isa_t requested) {
    if (requested != DREAMFLASH_CPU_ISA_AUTO) return requested;
    if (has_avx512()) return DREAMFLASH_CPU_ISA_AVX512;
    if (has_avx2()) return DREAMFLASH_CPU_ISA_AVX2;
    return DREAMFLASH_CPU_ISA_SCALAR;
}

bool valid_isa(dreamflash_cpu_isa_t isa) {
    return isa == DREAMFLASH_CPU_ISA_SCALAR ||
           (isa == DREAMFLASH_CPU_ISA_AVX2 && has_avx2()) ||
           (isa == DREAMFLASH_CPU_ISA_AVX512 && has_avx512());
}

float dot_quant_block(dreamflash_quant_type_t type, const unsigned char *block,
                      const float *input, dreamflash_cpu_isa_t isa) {
#if DREAMFLASH_X86
    if (type == DREAMFLASH_QUANT_Q8_0 && isa == DREAMFLASH_CPU_ISA_AVX512) {
        return dot_q8_avx512(block, input);
    }
    if (type == DREAMFLASH_QUANT_Q8_0 && isa == DREAMFLASH_CPU_ISA_AVX2) {
        return dot_q8_avx2(block, input);
    }
#endif
    float dequantized[kQkK];
    dequant_block(type, block, dequantized);
#if DREAMFLASH_X86
    if (isa == DREAMFLASH_CPU_ISA_AVX512) return dot_avx512(dequantized, input, block_elements(type));
    if (isa == DREAMFLASH_CPU_ISA_AVX2) return dot_avx2(dequantized, input, block_elements(type));
#endif
    return dot_scalar(dequantized, input, block_elements(type));
}

template <typename Function>
int parallel_rows(size_t rows, uint32_t requested_threads, Function function) {
    if (rows == 0) return DREAMFLASH_CPU_OK;
    const uint32_t available = std::thread::hardware_concurrency();
    const size_t requested = requested_threads == 0 ? (available == 0 ? 1 : available) : requested_threads;
    const size_t worker_count = std::min(rows, std::max<size_t>(1, requested));
    if (worker_count == 1) {
        for (size_t row = 0; row < rows; ++row) function(row);
        return DREAMFLASH_CPU_OK;
    }
    std::vector<std::thread> workers;
    workers.reserve(worker_count);
    try {
        for (size_t worker = 0; worker < worker_count; ++worker) {
            const size_t begin = rows * worker / worker_count;
            const size_t end = rows * (worker + 1) / worker_count;
            workers.emplace_back([=, &function] {
                for (size_t row = begin; row < end; ++row) function(row);
            });
        }
    } catch (...) {
        for (std::thread &worker : workers) worker.join();
        return DREAMFLASH_CPU_INVALID_ARGUMENT;
    }
    for (std::thread &worker : workers) worker.join();
    return DREAMFLASH_CPU_OK;
}

bool valid_matrix(const dreamflash_quant_matrix_t *matrix) {
    return matrix && matrix->data && block_size(matrix->type) != 0 && matrix->cols != 0 &&
           matrix->cols % block_elements(matrix->type) == 0;
}

} // namespace

extern "C" {

size_t dreamflash_quant_block_size(dreamflash_quant_type_t type) {
    return block_size(type);
}

size_t dreamflash_quant_block_elements(dreamflash_quant_type_t type) {
    return block_elements(type);
}

int dreamflash_cpu_isa_available(dreamflash_cpu_isa_t isa) {
    if (isa == DREAMFLASH_CPU_ISA_AUTO || isa == DREAMFLASH_CPU_ISA_SCALAR) return 1;
    return valid_isa(isa) ? 1 : 0;
}

const char *dreamflash_cpu_isa_name(dreamflash_cpu_isa_t isa) {
    switch (isa) {
        case DREAMFLASH_CPU_ISA_AUTO: return "auto";
        case DREAMFLASH_CPU_ISA_SCALAR: return "scalar";
        case DREAMFLASH_CPU_ISA_AVX2: return "avx2";
        case DREAMFLASH_CPU_ISA_AVX512: return "avx512";
    }
    return "unknown";
}

int dreamflash_dequantize_row(
    dreamflash_quant_type_t type,
    const void *data,
    size_t block_count,
    float *output,
    size_t output_elements
) {
    const size_t elements = block_elements(type);
    const size_t bytes = block_size(type);
    if (!data || !output || elements == 0 || bytes == 0 ||
        block_count > std::numeric_limits<size_t>::max() / elements ||
        block_count * elements > output_elements) return DREAMFLASH_CPU_INVALID_ARGUMENT;
    const unsigned char *blocks = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < block_count; ++i) {
        dequant_block(type, blocks + i * bytes, output + i * elements);
    }
    return DREAMFLASH_CPU_OK;
}

int dreamflash_gemv(
    dreamflash_quant_type_t type,
    const void *weights,
    size_t rows,
    size_t cols,
    const float *input,
    float *output,
    uint32_t thread_count,
    dreamflash_cpu_isa_t isa
) {
    const size_t elements = block_elements(type);
    const size_t bytes = block_size(type);
    if (!weights || !input || !output || elements == 0 || bytes == 0 || cols == 0 ||
        cols % elements != 0 || rows > std::numeric_limits<size_t>::max() / (cols / elements) ||
        rows * (cols / elements) > std::numeric_limits<size_t>::max() / bytes) {
        return DREAMFLASH_CPU_INVALID_ARGUMENT;
    }
    const dreamflash_cpu_isa_t selected = select_isa(isa);
    if (!valid_isa(selected)) return DREAMFLASH_CPU_UNSUPPORTED_ISA;
    const size_t blocks_per_row = cols / elements;
    const size_t row_bytes = blocks_per_row * bytes;
    const unsigned char *matrix = static_cast<const unsigned char *>(weights);
    return parallel_rows(rows, thread_count, [&](size_t row) {
        const unsigned char *row_weights = matrix + row * row_bytes;
        float sum = 0.0f;
        for (size_t block = 0; block < blocks_per_row; ++block) {
            sum += dot_quant_block(type, row_weights + block * bytes,
                                   input + block * elements, selected);
        }
        output[row] = sum;
    });
}

int dreamflash_mlp_forward(
    const dreamflash_quant_matrix_t *gate,
    const dreamflash_quant_matrix_t *up,
    const dreamflash_quant_matrix_t *down,
    const float *input,
    float *output,
    uint32_t thread_count,
    dreamflash_cpu_isa_t isa
) {
    if (!valid_matrix(gate) || !valid_matrix(up) || !valid_matrix(down) || !input || !output ||
        gate->rows != up->rows || gate->cols != up->cols || down->cols != gate->rows) {
        return DREAMFLASH_CPU_INVALID_ARGUMENT;
    }
    const dreamflash_cpu_isa_t selected = select_isa(isa);
    if (!valid_isa(selected)) return DREAMFLASH_CPU_UNSUPPORTED_ISA;
    const size_t gate_bytes = block_size(gate->type);
    const size_t up_bytes = block_size(up->type);
    const size_t gate_blocks = gate->cols / block_elements(gate->type);
    const size_t up_blocks = up->cols / block_elements(up->type);
    const size_t gate_row_bytes = gate_blocks * gate_bytes;
    const size_t up_row_bytes = up_blocks * up_bytes;
    const unsigned char *gate_data = static_cast<const unsigned char *>(gate->data);
    const unsigned char *up_data = static_cast<const unsigned char *>(up->data);
    std::vector<float> hidden(gate->rows);
    const int gate_up_status = parallel_rows(gate->rows, thread_count, [&](size_t row) {
        float gate_value = 0.0f;
        float up_value = 0.0f;
        for (size_t block = 0; block < gate_blocks; ++block) {
            gate_value += dot_quant_block(gate->type,
                                          gate_data + row * gate_row_bytes + block * gate_bytes,
                                          input + block * block_elements(gate->type), selected);
            up_value += dot_quant_block(up->type,
                                        up_data + row * up_row_bytes + block * up_bytes,
                                        input + block * block_elements(up->type), selected);
        }
        const float sigmoid = 1.0f / (1.0f + std::exp(-gate_value));
        hidden[row] = gate_value * sigmoid * up_value;
    });
    if (gate_up_status != DREAMFLASH_CPU_OK) return gate_up_status;
    return dreamflash_gemv(down->type, down->data, down->rows, down->cols, hidden.data(), output,
                           thread_count, selected);
}

} // extern "C"
