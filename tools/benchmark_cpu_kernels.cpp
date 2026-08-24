/** Small JSON benchmark driver for CPU expert GEMV. */

#include "cpu_kernels.h"
#include "expert_io.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct Options {
    dreamflash_quant_type_t type = DREAMFLASH_QUANT_Q8_0;
    dreamflash_cpu_isa_t isa = DREAMFLASH_CPU_ISA_AUTO;
    size_t rows = 256;
    size_t cols = 4096;
    uint32_t threads = 0;
    size_t iterations = 20;
    std::string weights_file;
};

const char *type_name(dreamflash_quant_type_t type) {
    switch (type) {
        case DREAMFLASH_QUANT_IQ2_XXS: return "IQ2_XXS";
        case DREAMFLASH_QUANT_Q2_K: return "Q2_K";
        case DREAMFLASH_QUANT_IQ3_XXS: return "IQ3_XXS";
        case DREAMFLASH_QUANT_Q4_K_M: return "Q4_K_M";
        case DREAMFLASH_QUANT_Q8_0: return "Q8_0";
    }
    return "unknown";
}

bool parse_type(const char *value, dreamflash_quant_type_t &type) {
    const std::string name(value);
    if (name == "IQ2_XXS") type = DREAMFLASH_QUANT_IQ2_XXS;
    else if (name == "Q2_K") type = DREAMFLASH_QUANT_Q2_K;
    else if (name == "IQ3_XXS") type = DREAMFLASH_QUANT_IQ3_XXS;
    else if (name == "Q4_K_M" || name == "Q4_K") type = DREAMFLASH_QUANT_Q4_K_M;
    else if (name == "Q8_0") type = DREAMFLASH_QUANT_Q8_0;
    else return false;
    return true;
}

bool parse_isa(const char *value, dreamflash_cpu_isa_t &isa) {
    const std::string name(value);
    if (name == "auto") isa = DREAMFLASH_CPU_ISA_AUTO;
    else if (name == "scalar") isa = DREAMFLASH_CPU_ISA_SCALAR;
    else if (name == "avx2") isa = DREAMFLASH_CPU_ISA_AVX2;
    else if (name == "avx512") isa = DREAMFLASH_CPU_ISA_AVX512;
    else return false;
    return true;
}

bool parse_size(const char *value, size_t &out) {
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (!end || *end != '\0' || parsed == 0) return false;
    out = static_cast<size_t>(parsed);
    return true;
}

bool parse_u32(const char *value, uint32_t &out) {
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (!end || *end != '\0' || parsed > UINT32_MAX) return false;
    out = static_cast<uint32_t>(parsed);
    return true;
}

bool parse_options(int argc, char **argv, Options &options) {
    for (int i = 1; i < argc; ++i) {
        if (i + 1 >= argc) return false;
        const char *key = argv[i++];
        const char *value = argv[i];
        if (std::strcmp(key, "--type") == 0) {
            if (!parse_type(value, options.type)) return false;
        } else if (std::strcmp(key, "--isa") == 0) {
            if (!parse_isa(value, options.isa)) return false;
        } else if (std::strcmp(key, "--rows") == 0) {
            if (!parse_size(value, options.rows)) return false;
        } else if (std::strcmp(key, "--cols") == 0) {
            if (!parse_size(value, options.cols)) return false;
        } else if (std::strcmp(key, "--threads") == 0) {
            if (!parse_u32(value, options.threads)) return false;
        } else if (std::strcmp(key, "--iterations") == 0) {
            if (!parse_size(value, options.iterations)) return false;
        } else if (std::strcmp(key, "--weights-file") == 0) {
            options.weights_file = value;
        } else {
            return false;
        }
    }
    return true;
}

uint16_t one_half() {
    return 0x3c00;
}

void fill_block(dreamflash_quant_type_t type, unsigned char *block) {
    const size_t bytes = dreamflash_quant_block_size(type);
    std::memset(block, 0, bytes);
    const uint16_t scale = one_half();
    std::memcpy(block, &scale, sizeof(scale));
    if (type == DREAMFLASH_QUANT_Q8_0) {
        std::memset(block + 2, 1, bytes - 2);
    } else if (type == DREAMFLASH_QUANT_Q2_K) {
        std::memset(block + 4, 1, 16);
        std::memset(block + 20, 1, bytes - 20);
    } else if (type == DREAMFLASH_QUANT_Q4_K_M) {
        std::memset(block + 4, 1, 12);
        std::memset(block + 16, 0x11, bytes - 16);
    }
}

} // namespace

int main(int argc, char **argv) {
    Options options;
    if (!parse_options(argc, argv, options) || options.cols % dreamflash_quant_block_elements(options.type) != 0 ||
        !dreamflash_cpu_isa_available(options.isa)) {
        std::fprintf(stderr, "usage: benchmark_cpu_kernels [--type TYPE] [--isa auto|scalar|avx2|avx512] "
                             "[--rows N] [--cols N] [--threads N] [--iterations N] "
                             "[--weights-file PATH]\n");
        return 2;
    }

    const size_t block_bytes = dreamflash_quant_block_size(options.type);
    const size_t blocks_per_row = options.cols / dreamflash_quant_block_elements(options.type);
    const size_t row_bytes = blocks_per_row * block_bytes;
    std::vector<unsigned char> weights(options.rows * row_bytes);
    for (size_t row = 0; row < options.rows; ++row) {
        for (size_t block = 0; block < blocks_per_row; ++block) {
            fill_block(options.type, weights.data() + row * row_bytes + block * block_bytes);
        }
    }
    std::vector<float> input(options.cols, 1.0f);
    std::vector<float> output(options.rows, 0.0f);
    expert_io_context_t *io = nullptr;
    void *io_weights = nullptr;
    const unsigned char *weight_data = weights.data();
    if (!options.weights_file.empty()) {
        if (weights.size() % EXPERT_IO_ALIGNMENT != 0) {
            std::fprintf(stderr, "--weights-file requires a 4096-byte-sized weight image\n");
            return 2;
        }
        io = expert_io_init(options.weights_file.c_str(), EXPERT_IO_BACKEND_PREAD, 1);
        io_weights = expert_io_alloc_aligned(weights.size());
        if (!io || !io_weights) {
            std::fprintf(stderr, "could not open or allocate --weights-file\n");
            expert_io_free_aligned(io_weights);
            expert_io_close(io);
            return 1;
        }
        weight_data = static_cast<const unsigned char *>(io_weights);
    }

    auto run_call = [&]() {
        if (io) {
            expert_io_request_t request{};
            request.length_bytes = weights.size();
            request.destination_buffer = io_weights;
            if (expert_io_submit(io, &request) != 0 ||
                (!request.is_completed && expert_io_wait(io, &request, 30000) != 0) ||
                request.bytes_transferred != weights.size()) return false;
        }
        return dreamflash_gemv(options.type, weight_data, options.rows, options.cols, input.data(),
                               output.data(), options.threads, options.isa) == 0;
    };

    if (!run_call()) {
        std::fprintf(stderr, "GEMV or weight-file read rejected the selected configuration\n");
        expert_io_free_aligned(io_weights);
        expert_io_close(io);
        return 1;
    }
    for (size_t i = 0; i < options.iterations; ++i) {
        if (!run_call()) {
            std::fprintf(stderr, "GEMV or weight-file read failed during warmup\n");
            expert_io_free_aligned(io_weights);
            expert_io_close(io);
            return 1;
        }
    }

    const auto start = std::chrono::steady_clock::now();
    for (size_t i = 0; i < options.iterations; ++i) {
        if (!run_call()) {
            std::fprintf(stderr, "GEMV or weight-file read failed during measurement\n");
            expert_io_free_aligned(io_weights);
            expert_io_close(io);
            return 1;
        }
    }
    const auto stop = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(stop - start).count();
    const double per_call_us = total_ms * 1000.0 / options.iterations;
    const double weight_bytes = static_cast<double>(weights.size());
    expert_io_free_aligned(io_weights);
    expert_io_close(io);
    std::printf(
        "{\"type\":\"%s\",\"isa\":\"%s\",\"rows\":%zu,\"cols\":%zu,"
        "\"threads\":%u,\"iterations\":%zu,\"weight_bytes\":%.0f,"
        "\"gemv_us\":%.6f,\"io_included\":%s,\"output_checksum\":%.9g}\n",
        type_name(options.type), dreamflash_cpu_isa_name(options.isa), options.rows, options.cols,
        options.threads, options.iterations, weight_bytes, per_call_us,
        options.weights_file.empty() ? "false" : "true", output[0]);
    return 0;
}
