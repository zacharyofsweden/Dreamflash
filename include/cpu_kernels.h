/** Runtime-dispatched CPU kernels for DeepSeek-V4-Flash expert weights. */

#ifndef DREAMFLASH_CPU_KERNELS_H
#define DREAMFLASH_CPU_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    DREAMFLASH_QUANT_IQ2_XXS = 0,
    DREAMFLASH_QUANT_Q2_K = 1,
    DREAMFLASH_QUANT_IQ3_XXS = 2,
    DREAMFLASH_QUANT_Q4_K_M = 3,
    DREAMFLASH_QUANT_Q8_0 = 4
} dreamflash_quant_type_t;

typedef enum {
    DREAMFLASH_CPU_ISA_AUTO = 0,
    DREAMFLASH_CPU_ISA_SCALAR = 1,
    DREAMFLASH_CPU_ISA_AVX2 = 2,
    DREAMFLASH_CPU_ISA_AVX512 = 3
} dreamflash_cpu_isa_t;

typedef struct {
    const void *data;
    size_t rows;
    size_t cols;
    dreamflash_quant_type_t type;
} dreamflash_quant_matrix_t;

#define DREAMFLASH_CPU_OK 0
#define DREAMFLASH_CPU_INVALID_ARGUMENT (-1)
#define DREAMFLASH_CPU_UNSUPPORTED_ISA (-2)

size_t dreamflash_quant_block_size(dreamflash_quant_type_t type);
size_t dreamflash_quant_block_elements(dreamflash_quant_type_t type);

int dreamflash_cpu_isa_available(dreamflash_cpu_isa_t isa);
const char *dreamflash_cpu_isa_name(dreamflash_cpu_isa_t isa);

/** Dequantize block_count contiguous GGUF blocks into output. */
int dreamflash_dequantize_row(
    dreamflash_quant_type_t type,
    const void *data,
    size_t block_count,
    float *output,
    size_t output_elements
);

/** Fused dequantized GEMV for a row-major quantized matrix. */
int dreamflash_gemv(
    dreamflash_quant_type_t type,
    const void *weights,
    size_t rows,
    size_t cols,
    const float *input,
    float *output,
    uint32_t thread_count,
    dreamflash_cpu_isa_t isa
);

/** Gate/up projection, SiLU gating, and down projection in one CPU call. */
int dreamflash_mlp_forward(
    const dreamflash_quant_matrix_t *gate,
    const dreamflash_quant_matrix_t *up,
    const dreamflash_quant_matrix_t *down,
    const float *input,
    float *output,
    uint32_t thread_count,
    dreamflash_cpu_isa_t isa
);

#ifdef __cplusplus
}
#endif

#endif /* DREAMFLASH_CPU_KERNELS_H */
