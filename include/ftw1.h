/**
 * DREAMFLASH-FTW1 fast weight container.
 *
 * FTW1 stores one contiguous, 4 KiB-aligned block per expert. The fixed-size
 * row-major index makes an expert lookup one bounded read and the block
 * descriptor table lets callers find gate/up/down tensors without additional
 * file seeks.
 */

#ifndef DREAMFLASH_FTW1_H
#define DREAMFLASH_FTW1_H

#include "expert_io.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FTW1_MAGIC_TEXT "DREAMFLASH-FTW1"
#define FTW1_MAGIC_BYTES 16u
#define FTW1_FORMAT_VERSION 1u
#define FTW1_HEADER_BYTES 4096u
#define FTW1_ALIGNMENT_BYTES EXPERT_IO_ALIGNMENT
#define FTW1_INDEX_ENTRY_BYTES 64u
#define FTW1_BLOCK_HEADER_BYTES 64u
#define FTW1_TENSOR_DESC_BYTES 64u

#define FTW1_FLAG_HOT_CLUSTERED 0x00000001u

#define FTW1_OK 0
#define FTW1_ERROR (-1)
#define FTW1_NOT_FOUND 1

typedef struct {
    const char *name;
    const void *data;
    uint64_t byte_length;
    uint32_t tensor_type;
} ftw1_tensor_input_t;

typedef struct {
    uint32_t layer_idx;
    uint32_t expert_idx;
    uint32_t cluster_rank;
    const ftw1_tensor_input_t *tensors;
    uint32_t tensor_count;
} ftw1_expert_input_t;

typedef struct {
    uint32_t version;
    uint32_t flags;
    uint32_t alignment_bytes;
    uint32_t layer_count;
    uint32_t experts_per_layer;
    uint64_t total_experts;
    uint64_t total_tensors;
    uint64_t index_offset;
    uint64_t index_bytes;
    uint64_t data_offset;
    uint64_t file_bytes;
} ftw1_header_info_t;

typedef struct {
    uint32_t layer_idx;
    uint32_t expert_idx;
    uint32_t tensor_count;
    uint32_t cluster_rank;
    uint64_t block_offset;
    uint64_t block_bytes;
    uint64_t payload_bytes;
    uint32_t flags;
} ftw1_expert_info_t;

typedef struct {
    uint64_t name_hash;
    uint64_t data_offset;
    uint64_t byte_length;
    uint32_t name_offset;
    uint32_t name_length;
    uint32_t tensor_type;
    uint32_t flags;
} ftw1_tensor_info_t;

typedef struct {
    const unsigned char *base;
    size_t block_bytes;
    uint32_t layer_idx;
    uint32_t expert_idx;
    uint32_t tensor_count;
    uint32_t cluster_rank;
} ftw1_block_view_t;

typedef struct ftw1_file ftw1_file_t;

/** Write an FTW1 file. Input order is the physical hot/cold clustering order. */
int ftw1_write_file(
    const char *path,
    uint32_t layer_count,
    uint32_t experts_per_layer,
    const ftw1_expert_input_t *experts,
    uint64_t expert_count,
    uint32_t flags
);

/** Open and validate an FTW1 file using the existing aligned expert-I/O backend. */
int ftw1_open(
    const char *path,
    expert_io_backend_type_t backend_type,
    uint32_t max_queue_depth,
    ftw1_file_t **out_file
);

void ftw1_close(ftw1_file_t *file);

int ftw1_get_header(const ftw1_file_t *file, ftw1_header_info_t *out_header);

/** O(1) row-major expert lookup; returns FTW1_NOT_FOUND for an empty slot. */
int ftw1_lookup_expert(
    const ftw1_file_t *file,
    uint32_t layer_idx,
    uint32_t expert_idx,
    ftw1_expert_info_t *out_info
);

/** Read the full aligned expert block, including its descriptor table and padding. */
int ftw1_read_expert_block(
    ftw1_file_t *file,
    uint32_t layer_idx,
    uint32_t expert_idx,
    void *destination,
    size_t destination_bytes,
    size_t *out_bytes_read
);

int ftw1_block_view_init(
    const void *block,
    size_t block_bytes,
    ftw1_block_view_t *out_view
);

int ftw1_block_find_tensor(
    const ftw1_block_view_t *view,
    const char *name,
    ftw1_tensor_info_t *out_info
);

void *ftw1_alloc_aligned(size_t bytes);
void ftw1_free_aligned(void *ptr);

#ifdef __cplusplus
}
#endif

#endif /* DREAMFLASH_FTW1_H */
