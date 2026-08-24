/** DREAMFLASH-FTW1 writer and aligned random-access loader. */

#if !defined(_WIN32) && !defined(_WIN64)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#endif

#include "ftw1.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32) || defined(_WIN64)
#include <io.h>
#else
#include <sys/types.h>
#endif

#define FTW1_BLOCK_MAGIC 0x314b4c42u /* "BLK1" in little endian. */
#define FTW1_EMPTY_CLUSTER UINT32_MAX

struct ftw1_file {
    expert_io_context_t *io;
    ftw1_header_info_t header;
};

static uint32_t get_u32(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t get_u64(const unsigned char *p) {
    uint64_t value = 0;
    for (unsigned i = 0; i < 8; ++i) value |= (uint64_t)p[i] << (8u * i);
    return value;
}

static void put_u32(unsigned char *p, uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) p[i] = (unsigned char)(value >> (8u * i));
}

static void put_u64(unsigned char *p, uint64_t value) {
    for (unsigned i = 0; i < 8; ++i) p[i] = (unsigned char)(value >> (8u * i));
}

static int add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (UINT64_MAX - a < b) return -1;
    *out = a + b;
    return 0;
}

static int align_u64(uint64_t value, uint64_t alignment, uint64_t *out) {
    const uint64_t remainder = value % alignment;
    return remainder == 0 ? (*out = value, 0) : add_u64(value, alignment - remainder, out);
}

static uint64_t hash_name(const char *name) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (const unsigned char *p = (const unsigned char *)name; *p; ++p) {
        hash ^= *p;
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static int write_bytes(FILE *file, const void *data, size_t bytes) {
    return bytes == 0 || fwrite(data, 1, bytes, file) == bytes ? 0 : -1;
}

static int write_zeros(FILE *file, uint64_t bytes) {
    static const unsigned char zeros[4096] = {0};
    while (bytes != 0) {
        const size_t chunk = bytes > sizeof(zeros) ? sizeof(zeros) : (size_t)bytes;
        if (write_bytes(file, zeros, chunk) != 0) return -1;
        bytes -= chunk;
    }
    return 0;
}

static int seek_file(FILE *file, uint64_t offset) {
#if defined(_WIN32) || defined(_WIN64)
    return _fseeki64(file, (__int64)offset, SEEK_SET);
#else
    return fseeko(file, (off_t)offset, SEEK_SET);
#endif
}

static int tensor_table_bytes(uint64_t count, uint64_t *out) {
    return count > UINT64_MAX / FTW1_TENSOR_DESC_BYTES
               ? -1
               : (*out = (uint64_t)count * FTW1_TENSOR_DESC_BYTES, 0);
}

static int build_block(
    const ftw1_expert_input_t *expert,
    unsigned char **out_block,
    size_t *out_block_bytes,
    uint64_t *out_payload_bytes
) {
    if (!expert || !out_block || !out_block_bytes || !out_payload_bytes ||
        expert->tensor_count == 0 || !expert->tensors) return -1;

    uint64_t descriptor_bytes = 0;
    if (tensor_table_bytes(expert->tensor_count, &descriptor_bytes) != 0) return -1;

    uint64_t name_bytes = 0;
    for (uint32_t i = 0; i < expert->tensor_count; ++i) {
        const ftw1_tensor_input_t *tensor = &expert->tensors[i];
        if (!tensor->name || !tensor->data || strlen(tensor->name) > UINT32_MAX) return -1;
        if (add_u64(name_bytes, (uint64_t)strlen(tensor->name), &name_bytes) != 0) return -1;
    }

    uint64_t names_start = 0;
    if (add_u64(FTW1_BLOCK_HEADER_BYTES, descriptor_bytes, &names_start) != 0) return -1;
    uint64_t data_cursor = 0;
    if (add_u64(names_start, name_bytes, &data_cursor) != 0 ||
        align_u64(data_cursor, 64, &data_cursor) != 0) return -1;

    uint64_t payload_end = data_cursor;
    for (uint32_t i = 0; i < expert->tensor_count; ++i) {
        const ftw1_tensor_input_t *tensor = &expert->tensors[i];
        if (align_u64(payload_end, 64, &payload_end) != 0 ||
            add_u64(payload_end, tensor->byte_length, &payload_end) != 0) return -1;
    }

    uint64_t block_bytes_u64 = 0;
    if (align_u64(payload_end, FTW1_ALIGNMENT_BYTES, &block_bytes_u64) != 0 ||
        block_bytes_u64 > SIZE_MAX) return -1;
    unsigned char *block = (unsigned char *)calloc(1, (size_t)block_bytes_u64);
    if (!block) return -1;

    put_u32(block + 0, FTW1_BLOCK_MAGIC);
    put_u32(block + 4, FTW1_BLOCK_HEADER_BYTES);
    put_u32(block + 8, expert->layer_idx);
    put_u32(block + 12, expert->expert_idx);
    put_u32(block + 16, expert->tensor_count);
    put_u32(block + 20, 0);
    put_u32(block + 24, expert->cluster_rank);
    put_u64(block + 32, descriptor_bytes);
    put_u64(block + 40, name_bytes);
    put_u64(block + 48, payload_end);
    put_u64(block + 56, block_bytes_u64);

    uint64_t name_cursor = names_start;
    uint64_t tensor_data_cursor = data_cursor;
    for (uint32_t i = 0; i < expert->tensor_count; ++i) {
        const ftw1_tensor_input_t *tensor = &expert->tensors[i];
        unsigned char *descriptor = block + FTW1_BLOCK_HEADER_BYTES +
                                     (size_t)i * FTW1_TENSOR_DESC_BYTES;
        const uint32_t name_length = (uint32_t)strlen(tensor->name);
        if (align_u64(tensor_data_cursor, 64, &tensor_data_cursor) != 0) {
            free(block);
            return -1;
        }
        put_u64(descriptor + 0, hash_name(tensor->name));
        put_u64(descriptor + 8, tensor_data_cursor);
        put_u64(descriptor + 16, tensor->byte_length);
        put_u32(descriptor + 24, (uint32_t)name_cursor);
        put_u32(descriptor + 28, name_length);
        put_u32(descriptor + 32, tensor->tensor_type);
        put_u32(descriptor + 36, 0);
        memcpy(block + name_cursor, tensor->name, name_length);
        if (tensor->byte_length != 0) {
            memcpy(block + tensor_data_cursor, tensor->data, (size_t)tensor->byte_length);
        }
        if (add_u64(name_cursor, name_length, &name_cursor) != 0 ||
            add_u64(tensor_data_cursor, tensor->byte_length, &tensor_data_cursor) != 0) {
            free(block);
            return -1;
        }
    }

    *out_block = block;
    *out_block_bytes = (size_t)block_bytes_u64;
    *out_payload_bytes = payload_end;
    return 0;
}

static void fill_header(
    unsigned char *header,
    uint32_t flags,
    uint32_t layer_count,
    uint32_t experts_per_layer,
    uint64_t total_tensors,
    uint64_t index_bytes,
    uint64_t data_offset,
    uint64_t file_bytes
) {
    memset(header, 0, FTW1_HEADER_BYTES);
    memcpy(header, FTW1_MAGIC_TEXT, strlen(FTW1_MAGIC_TEXT));
    put_u32(header + 16, FTW1_FORMAT_VERSION);
    put_u32(header + 20, FTW1_HEADER_BYTES);
    put_u32(header + 24, flags);
    put_u32(header + 28, FTW1_ALIGNMENT_BYTES);
    put_u32(header + 32, layer_count);
    put_u32(header + 36, experts_per_layer);
    put_u64(header + 40, total_tensors);
    put_u64(header + 48, (uint64_t)layer_count * experts_per_layer);
    put_u64(header + 56, FTW1_HEADER_BYTES);
    put_u64(header + 64, index_bytes);
    put_u64(header + 72, data_offset);
    put_u64(header + 80, file_bytes);
}

int ftw1_write_file(
    const char *path,
    uint32_t layer_count,
    uint32_t experts_per_layer,
    const ftw1_expert_input_t *experts,
    uint64_t expert_count,
    uint32_t flags
) {
    if (!path || layer_count == 0 || experts_per_layer == 0 ||
        expert_count > (uint64_t)layer_count * experts_per_layer ||
        (expert_count != 0 && !experts)) return -1;

    const uint64_t slot_count_u64 = (uint64_t)layer_count * experts_per_layer;
    if (slot_count_u64 > SIZE_MAX / FTW1_INDEX_ENTRY_BYTES) return -1;
    const size_t index_bytes = (size_t)slot_count_u64 * FTW1_INDEX_ENTRY_BYTES;
    unsigned char *index = (unsigned char *)calloc(1, index_bytes);
    unsigned char *seen = (unsigned char *)calloc(1, (size_t)slot_count_u64);
    if (!index || !seen) {
        free(index);
        free(seen);
        return -1;
    }

    uint64_t data_offset = 0;
    if (add_u64(FTW1_HEADER_BYTES, index_bytes, &data_offset) != 0 ||
        align_u64(data_offset, FTW1_ALIGNMENT_BYTES, &data_offset) != 0) {
        free(index);
        free(seen);
        return -1;
    }

    FILE *output = fopen(path, "wb+");
    if (!output) {
        free(index);
        free(seen);
        return -1;
    }

    int result = -1;
    unsigned char header[FTW1_HEADER_BYTES];
    fill_header(header, flags, layer_count, experts_per_layer, 0, index_bytes,
                data_offset, data_offset);
    if (write_bytes(output, header, sizeof(header)) != 0 ||
        write_bytes(output, index, index_bytes) != 0) goto cleanup;
    if (data_offset > FTW1_HEADER_BYTES + index_bytes &&
        write_zeros(output, data_offset - FTW1_HEADER_BYTES - index_bytes) != 0) goto cleanup;

    uint64_t cursor = data_offset;
    uint64_t total_tensors = 0;
    for (uint64_t i = 0; i < expert_count; ++i) {
        const ftw1_expert_input_t *expert = &experts[i];
        if (expert->layer_idx >= layer_count || expert->expert_idx >= experts_per_layer ||
            expert->tensor_count == 0) goto cleanup;
        const uint64_t slot = (uint64_t)expert->layer_idx * experts_per_layer + expert->expert_idx;
        if (seen[slot]) goto cleanup;
        seen[slot] = 1;

        unsigned char *block = NULL;
        size_t block_bytes = 0;
        uint64_t payload_bytes = 0;
        if (build_block(expert, &block, &block_bytes, &payload_bytes) != 0) goto cleanup;
        const uint64_t block_offset = cursor;
        unsigned char *entry = index + (size_t)slot * FTW1_INDEX_ENTRY_BYTES;
        put_u64(entry + 0, block_offset);
        put_u64(entry + 8, block_bytes);
        put_u64(entry + 16, payload_bytes);
        put_u32(entry + 24, expert->tensor_count);
        put_u32(entry + 28, expert->layer_idx);
        put_u32(entry + 32, expert->expert_idx);
        put_u32(entry + 36, expert->cluster_rank);
        put_u32(entry + 40, (flags & FTW1_FLAG_HOT_CLUSTERED) ? 1u : 0u);

        const int write_ok = write_bytes(output, block, block_bytes);
        free(block);
        if (write_ok != 0 || add_u64(total_tensors, expert->tensor_count, &total_tensors) != 0 ||
            add_u64(cursor, block_bytes, &cursor) != 0) goto cleanup;
    }

    fill_header(header, flags, layer_count, experts_per_layer, total_tensors, index_bytes,
                data_offset, cursor);
    if (seek_file(output, 0) != 0 || write_bytes(output, header, sizeof(header)) != 0 ||
        seek_file(output, FTW1_HEADER_BYTES) != 0 || write_bytes(output, index, index_bytes) != 0 ||
        fflush(output) != 0) goto cleanup;
    result = 0;

cleanup:
    fclose(output);
    free(index);
    free(seen);
    if (result != 0) remove(path);
    return result;
}

void *ftw1_alloc_aligned(size_t bytes) {
    return expert_io_alloc_aligned(bytes);
}

void ftw1_free_aligned(void *ptr) {
    expert_io_free_aligned(ptr);
}

static int read_bytes(
    ftw1_file_t *file,
    uint64_t offset,
    void *destination,
    size_t bytes
) {
    if (!file || !destination || bytes == 0 || offset > file->header.file_bytes ||
        (uint64_t)bytes > file->header.file_bytes - offset) return -1;

    const uint64_t delta = offset % FTW1_ALIGNMENT_BYTES;
    uint64_t aligned_offset = offset - delta;
    uint64_t request_bytes_u64 = 0;
    if (add_u64(delta, bytes, &request_bytes_u64) != 0 ||
        align_u64(request_bytes_u64, FTW1_ALIGNMENT_BYTES, &request_bytes_u64) != 0 ||
        request_bytes_u64 > SIZE_MAX) return -1;
    const size_t request_bytes = (size_t)request_bytes_u64;
    const int direct = delta == 0 && request_bytes == bytes &&
                       ((uintptr_t)destination % FTW1_ALIGNMENT_BYTES) == 0;
    void *buffer = direct ? destination : expert_io_alloc_aligned(request_bytes);
    if (!buffer) return -1;

    expert_io_request_t request;
    memset(&request, 0, sizeof(request));
    request.file_offset = aligned_offset;
    request.length_bytes = request_bytes;
    request.destination_buffer = buffer;
    int result = expert_io_submit(file->io, &request);
    if (result == 0 && !request.is_completed) result = expert_io_wait(file->io, &request, 30000);
    if (result == 0 && request.bytes_transferred < delta + bytes) result = -1;
    if (result == 0 && !direct) memcpy(destination, (unsigned char *)buffer + delta, bytes);
    if (!direct) expert_io_free_aligned(buffer);
    return result;
}

static int parse_header(const unsigned char *raw, ftw1_header_info_t *out) {
    if (memcmp(raw, FTW1_MAGIC_TEXT, strlen(FTW1_MAGIC_TEXT)) != 0 ||
        get_u32(raw + 16) != FTW1_FORMAT_VERSION ||
        get_u32(raw + 20) != FTW1_HEADER_BYTES ||
        get_u32(raw + 28) != FTW1_ALIGNMENT_BYTES) return -1;
    ftw1_header_info_t header;
    memset(&header, 0, sizeof(header));
    header.version = get_u32(raw + 16);
    header.flags = get_u32(raw + 24);
    header.alignment_bytes = get_u32(raw + 28);
    header.layer_count = get_u32(raw + 32);
    header.experts_per_layer = get_u32(raw + 36);
    header.total_tensors = get_u64(raw + 40);
    header.total_experts = get_u64(raw + 48);
    header.index_offset = get_u64(raw + 56);
    header.index_bytes = get_u64(raw + 64);
    header.data_offset = get_u64(raw + 72);
    header.file_bytes = get_u64(raw + 80);
    uint64_t slot_count = (uint64_t)header.layer_count * header.experts_per_layer;
    uint64_t expected_index_bytes = 0;
    if (header.layer_count == 0 || header.experts_per_layer == 0 ||
        header.total_experts != slot_count ||
        tensor_table_bytes(slot_count, &expected_index_bytes) != 0 ||
        header.index_offset != FTW1_HEADER_BYTES ||
        header.index_bytes != expected_index_bytes ||
        header.data_offset < header.index_offset + header.index_bytes ||
        header.data_offset % FTW1_ALIGNMENT_BYTES != 0 ||
        header.file_bytes < header.data_offset) return -1;
    *out = header;
    return 0;
}

int ftw1_open(
    const char *path,
    expert_io_backend_type_t backend_type,
    uint32_t max_queue_depth,
    ftw1_file_t **out_file
) {
    if (!path || !out_file) return -1;
    *out_file = NULL;
    ftw1_file_t *file = (ftw1_file_t *)calloc(1, sizeof(*file));
    if (!file) return -1;
    file->io = expert_io_init(path, backend_type, max_queue_depth);
    if (!file->io) {
        free(file);
        return -1;
    }
    void *header = expert_io_alloc_aligned(FTW1_HEADER_BYTES);
    if (!header) {
        ftw1_close(file);
        return -1;
    }
    expert_io_request_t request;
    memset(&request, 0, sizeof(request));
    request.file_offset = 0;
    request.length_bytes = FTW1_HEADER_BYTES;
    request.destination_buffer = header;
    int result = expert_io_submit(file->io, &request);
    if (result == 0 && !request.is_completed) result = expert_io_wait(file->io, &request, 30000);
    if (result == 0 && request.bytes_transferred != FTW1_HEADER_BYTES) result = -1;
    if (result == 0) result = parse_header((const unsigned char *)header, &file->header);
    expert_io_free_aligned(header);
    if (result != 0) {
        ftw1_close(file);
        return -1;
    }
    *out_file = file;
    return 0;
}

void ftw1_close(ftw1_file_t *file) {
    if (!file) return;
    expert_io_close(file->io);
    free(file);
}

int ftw1_get_header(const ftw1_file_t *file, ftw1_header_info_t *out_header) {
    if (!file || !out_header) return -1;
    *out_header = file->header;
    return 0;
}

int ftw1_lookup_expert(
    const ftw1_file_t *file,
    uint32_t layer_idx,
    uint32_t expert_idx,
    ftw1_expert_info_t *out_info
) {
    if (!file || !out_info || layer_idx >= file->header.layer_count ||
        expert_idx >= file->header.experts_per_layer) return -1;
    const uint64_t slot = (uint64_t)layer_idx * file->header.experts_per_layer + expert_idx;
    uint64_t entry_offset = 0;
    if (add_u64(file->header.index_offset, slot * FTW1_INDEX_ENTRY_BYTES, &entry_offset) != 0) return -1;
    unsigned char entry[FTW1_INDEX_ENTRY_BYTES];
    if (read_bytes((ftw1_file_t *)file, entry_offset, entry, sizeof(entry)) != 0) return -1;
    const uint64_t block_offset = get_u64(entry + 0);
    const uint64_t block_bytes = get_u64(entry + 8);
    if (block_offset == 0 || block_bytes == 0) return FTW1_NOT_FOUND;
    if (block_offset % FTW1_ALIGNMENT_BYTES != 0 || block_bytes % FTW1_ALIGNMENT_BYTES != 0 ||
        block_offset < file->header.data_offset || block_bytes > file->header.file_bytes - block_offset ||
        get_u32(entry + 28) != layer_idx || get_u32(entry + 32) != expert_idx) return -1;
    memset(out_info, 0, sizeof(*out_info));
    out_info->block_offset = block_offset;
    out_info->block_bytes = block_bytes;
    out_info->payload_bytes = get_u64(entry + 16);
    out_info->tensor_count = get_u32(entry + 24);
    out_info->layer_idx = get_u32(entry + 28);
    out_info->expert_idx = get_u32(entry + 32);
    out_info->cluster_rank = get_u32(entry + 36);
    out_info->flags = get_u32(entry + 40);
    return 0;
}

int ftw1_read_expert_block(
    ftw1_file_t *file,
    uint32_t layer_idx,
    uint32_t expert_idx,
    void *destination,
    size_t destination_bytes,
    size_t *out_bytes_read
) {
    if (!out_bytes_read) return -1;
    *out_bytes_read = 0;
    ftw1_expert_info_t info;
    const int lookup = ftw1_lookup_expert(file, layer_idx, expert_idx, &info);
    if (lookup != 0) return lookup;
    if (!destination || info.block_bytes > destination_bytes || info.block_bytes > SIZE_MAX) return -1;
    if (read_bytes(file, info.block_offset, destination, (size_t)info.block_bytes) != 0) return -1;
    *out_bytes_read = (size_t)info.block_bytes;
    return 0;
}

int ftw1_block_view_init(
    const void *block,
    size_t block_bytes,
    ftw1_block_view_t *out_view
) {
    if (!block || !out_view || block_bytes < FTW1_BLOCK_HEADER_BYTES) return -1;
    const unsigned char *raw = (const unsigned char *)block;
    const uint64_t descriptor_bytes = get_u64(raw + 32);
    const uint64_t name_bytes = get_u64(raw + 40);
    const uint64_t payload_bytes = get_u64(raw + 48);
    const uint64_t stored_block_bytes = get_u64(raw + 56);
    if (get_u32(raw + 0) != FTW1_BLOCK_MAGIC || get_u32(raw + 4) != FTW1_BLOCK_HEADER_BYTES ||
        stored_block_bytes > block_bytes || stored_block_bytes % FTW1_ALIGNMENT_BYTES != 0 ||
        descriptor_bytes != (uint64_t)get_u32(raw + 16) * FTW1_TENSOR_DESC_BYTES ||
        payload_bytes > stored_block_bytes || FTW1_BLOCK_HEADER_BYTES + descriptor_bytes > payload_bytes ||
        FTW1_BLOCK_HEADER_BYTES + descriptor_bytes + name_bytes > payload_bytes) return -1;
    memset(out_view, 0, sizeof(*out_view));
    out_view->base = raw;
    out_view->block_bytes = (size_t)stored_block_bytes;
    out_view->layer_idx = get_u32(raw + 8);
    out_view->expert_idx = get_u32(raw + 12);
    out_view->tensor_count = get_u32(raw + 16);
    out_view->cluster_rank = get_u32(raw + 24);
    return 0;
}

int ftw1_block_find_tensor(
    const ftw1_block_view_t *view,
    const char *name,
    ftw1_tensor_info_t *out_info
) {
    if (!view || !view->base || !name || !out_info) return -1;
    const unsigned char *raw = view->base;
    const size_t name_length = strlen(name);
    for (uint32_t i = 0; i < view->tensor_count; ++i) {
        const unsigned char *descriptor = raw + FTW1_BLOCK_HEADER_BYTES +
                                          (size_t)i * FTW1_TENSOR_DESC_BYTES;
        const uint64_t name_offset = get_u32(descriptor + 24);
        const uint64_t stored_name_length = get_u32(descriptor + 28);
        const uint64_t data_offset = get_u64(descriptor + 8);
        const uint64_t byte_length = get_u64(descriptor + 16);
        if (name_offset + stored_name_length > view->block_bytes ||
            data_offset > view->block_bytes || byte_length > view->block_bytes - data_offset) return -1;
        if (stored_name_length != name_length ||
            memcmp(raw + name_offset, name, name_length) != 0) continue;
        memset(out_info, 0, sizeof(*out_info));
        out_info->name_hash = get_u64(descriptor + 0);
        out_info->data_offset = data_offset;
        out_info->byte_length = byte_length;
        out_info->name_offset = (uint32_t)name_offset;
        out_info->name_length = (uint32_t)stored_name_length;
        out_info->tensor_type = get_u32(descriptor + 32);
        out_info->flags = get_u32(descriptor + 36);
        return 0;
    }
    return FTW1_NOT_FOUND;
}
