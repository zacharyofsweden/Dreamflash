#include "ftw1.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(condition, message)                                             \
    do {                                                                      \
        ++g_checks;                                                           \
        if (!(condition)) {                                                   \
            printf("  FAIL: %s (%s:%d)\n", (message), __FILE__, __LINE__);   \
            ++g_failures;                                                     \
        }                                                                     \
    } while (0)

static void test_write_open_lookup_and_read(void) {
    printf("test_write_open_lookup_and_read\n");
    const char *path = "ftw1_test_image.ftw";
    const unsigned char gate_data[] = {1, 2, 3, 4, 5, 6};
    const unsigned char down_data[] = {9, 8, 7, 6};
    const ftw1_tensor_input_t tensors[] = {
        {"ffn_gate", gate_data, sizeof(gate_data), 14},
        {"ffn_down", down_data, sizeof(down_data), 12},
    };
    const ftw1_expert_input_t experts[] = {
        {0, 0, 3, tensors, 2},
    };

    CHECK(ftw1_write_file(path, 2, 4, experts, 1, FTW1_FLAG_HOT_CLUSTERED) == 0,
          "writer should create a valid FTW1 file");

    ftw1_file_t *file = NULL;
    CHECK(ftw1_open(path, EXPERT_IO_BACKEND_PREAD, 4, &file) == 0 && file != NULL,
          "loader should open the generated file");
    if (!file) {
        remove(path);
        return;
    }

    ftw1_header_info_t header;
    CHECK(ftw1_get_header(file, &header) == 0, "header should be readable");
    CHECK(header.layer_count == 2 && header.experts_per_layer == 4,
          "header should preserve expert geometry");
    CHECK(header.alignment_bytes == FTW1_ALIGNMENT_BYTES,
          "FTW1 alignment must be 4 KiB");

    ftw1_expert_info_t info;
    CHECK(ftw1_lookup_expert(file, 0, 0, &info) == 0, "present expert should be found");
    CHECK((info.block_offset % FTW1_ALIGNMENT_BYTES) == 0,
          "expert block offset must be sector aligned");
    CHECK((info.block_bytes % FTW1_ALIGNMENT_BYTES) == 0,
          "expert block length must be sector aligned");
    CHECK(info.tensor_count == 2 && info.cluster_rank == 3,
          "index should preserve tensor count and hot rank");
    CHECK(ftw1_lookup_expert(file, 1, 1, &info) == FTW1_NOT_FOUND,
          "empty expert slot should be an O(1) miss");

    void *block = ftw1_alloc_aligned(info.block_bytes);
    CHECK(block != NULL, "aligned expert buffer should allocate");
    size_t bytes_read = 0;
    CHECK(block != NULL && ftw1_read_expert_block(file, 0, 0, block, info.block_bytes,
                                                  &bytes_read) == 0,
          "aligned expert block read should succeed");
    CHECK(bytes_read == info.block_bytes, "full block should be read");

    ftw1_block_view_t view;
    CHECK(ftw1_block_view_init(block, bytes_read, &view) == 0,
          "block view should parse");
    CHECK(view.tensor_count == 2, "block should contain both tensors");
    ftw1_tensor_info_t tensor;
    CHECK(ftw1_block_find_tensor(&view, "ffn_down", &tensor) == 0,
          "tensor lookup should work inside a contiguous block");
    CHECK(tensor.byte_length == sizeof(down_data) && tensor.tensor_type == 12,
          "tensor descriptor should preserve raw data metadata");
    CHECK(memcmp((const unsigned char *)block + tensor.data_offset, down_data,
                 sizeof(down_data)) == 0,
          "tensor bytes should remain contiguous and intact");

    ftw1_free_aligned(block);
    ftw1_close(file);
    remove(path);
}

static void test_rejects_invalid_geometry(void) {
    printf("test_rejects_invalid_geometry\n");
    const char *path = "ftw1_invalid.ftw";
    CHECK(ftw1_write_file(path, 0, 4, NULL, 0, 0) != 0,
          "zero-layer files must be rejected");
    remove(path);
}

int main(void) {
    test_write_open_lookup_and_read();
    test_rejects_invalid_geometry();
    printf("\n%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
