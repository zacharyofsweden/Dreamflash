/** Benchmark aligned GGUF and FTW1 reads with native Windows overlapped I/O. */

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32) || defined(_WIN64)
#define NOMINMAX
#include <Windows.h>
#include <malloc.h>
#else
int main() {
    std::fprintf(stderr, "benchmark_ftw1_qd requires Windows\n");
    return 2;
}
#endif

#if defined(_WIN32) || defined(_WIN64)
namespace {

constexpr uint64_t kAlignment = 4096;
constexpr size_t kDwordMax = 0xffffffffu;

struct Request {
    uint32_t layer;
    uint32_t expert;
    uint64_t logical_offset;
    uint64_t logical_length;
    uint64_t read_offset;
    uint64_t read_length;
};

struct Options {
    std::string gguf;
    std::string gguf_manifest;
    std::string ftw1;
    std::string ftw1_manifest;
    std::string output;
    size_t iterations = 20;
};

struct Stats {
    double p50_us;
    double p95_us;
    double p99_us;
    double wall_ms;
    double cpu_ms;
    uint64_t logical_bytes;
    uint64_t read_bytes;
    uint64_t batches;
    uint64_t requests;
};

struct HandleCloser {
    void operator()(HANDLE handle) const {
        if (handle && handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
    }
};

using UniqueHandle = std::unique_ptr<void, HandleCloser>;

struct AlignedBuffer {
    void *data = nullptr;

    explicit AlignedBuffer(size_t bytes) : data(_aligned_malloc(bytes, kAlignment)) {}
    ~AlignedBuffer() { _aligned_free(data); }
    AlignedBuffer(const AlignedBuffer &) = delete;
    AlignedBuffer &operator=(const AlignedBuffer &) = delete;
};

struct Slot {
    OVERLAPPED overlapped{};
    UniqueHandle event;
    std::unique_ptr<AlignedBuffer> buffer;
};

void fail(const std::string &message) {
    std::fprintf(stderr, "error: %s\n", message.c_str());
    std::exit(2);
}

size_t parse_positive(const char *value, const char *name) {
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (!end || *end != '\0' || parsed == 0) fail(std::string(name) + " must be positive");
    return static_cast<size_t>(parsed);
}

Options parse_options(int argc, char **argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        if (i + 1 >= argc) fail("missing option value");
        const std::string key = argv[i++];
        const std::string value = argv[i];
        if (key == "--gguf") options.gguf = value;
        else if (key == "--gguf-manifest") options.gguf_manifest = value;
        else if (key == "--ftw1") options.ftw1 = value;
        else if (key == "--ftw1-manifest") options.ftw1_manifest = value;
        else if (key == "--iterations") options.iterations = parse_positive(value.c_str(), "iterations");
        else if (key == "--output") options.output = value;
        else fail("unknown option: " + key);
    }
    if (options.gguf.empty() || options.gguf_manifest.empty() || options.ftw1.empty() ||
        options.ftw1_manifest.empty()) {
        fail("--gguf, --gguf-manifest, --ftw1, and --ftw1-manifest are required");
    }
    return options;
}

std::vector<Request> read_manifest(const std::string &path) {
    std::ifstream input(path);
    if (!input) fail("cannot open manifest: " + path);
    std::vector<Request> requests;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream row(line);
        Request request{};
        if (!(row >> request.layer >> request.expert >> request.logical_offset >>
              request.logical_length >> request.read_offset >> request.read_length)) {
            fail("malformed manifest row in " + path);
        }
        if (request.read_offset % kAlignment != 0 || request.read_length % kAlignment != 0 ||
            request.read_length == 0 || request.logical_length == 0 ||
            request.read_length > kDwordMax) {
            fail("manifest contains an invalid unbuffered-I/O range: " + path);
        }
        requests.push_back(request);
    }
    if (requests.empty()) fail("manifest is empty: " + path);
    return requests;
}

UniqueHandle open_unbuffered(const std::string &path, uint64_t &file_bytes) {
    HANDLE handle = CreateFileA(
        path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        fail("CreateFile(FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED) failed for " + path +
             ": " + std::to_string(GetLastError()));
    }
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(handle, &size)) fail("GetFileSizeEx failed for " + path);
    file_bytes = static_cast<uint64_t>(size.QuadPart);
    return UniqueHandle(handle);
}

bool probe_unaligned_rejection(HANDLE handle) {
    AlignedBuffer buffer(kAlignment);
    if (!buffer.data) fail("aligned allocation failed during direct-I/O probe");
    OVERLAPPED overlapped{};
    overlapped.Offset = 1;
    DWORD transferred = 0;
    const BOOL ok = ReadFile(handle, buffer.data, static_cast<DWORD>(kAlignment), &transferred,
                             &overlapped);
    if (ok) return false;
    const DWORD error = GetLastError();
    if (error == ERROR_INVALID_PARAMETER) return true;
    if (error != ERROR_IO_PENDING) return false;
    if (GetOverlappedResult(handle, &overlapped, &transferred, TRUE)) return false;
    return GetLastError() == ERROR_INVALID_PARAMETER;
}

double filetime_seconds(const FILETIME &value) {
    ULARGE_INTEGER ticks{};
    ticks.LowPart = value.dwLowDateTime;
    ticks.HighPart = value.dwHighDateTime;
    return static_cast<double>(ticks.QuadPart) / 10'000'000.0;
}

double process_cpu_seconds() {
    FILETIME creation{}, exit{}, kernel{}, user{};
    if (!GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &user)) {
        fail("GetProcessTimes failed");
    }
    return filetime_seconds(kernel) + filetime_seconds(user);
}

double percentile(std::vector<double> values, double fraction) {
    std::sort(values.begin(), values.end());
    const size_t index = std::min(values.size() - 1,
                                  static_cast<size_t>(fraction * (values.size() - 1)));
    return values[index];
}

Stats run_layout(HANDLE handle, const std::vector<Request> &requests, size_t iterations,
                 size_t queue_depth) {
    uint64_t max_read_length = 0;
    for (const Request &request : requests) max_read_length = std::max(max_read_length, request.read_length);
    std::vector<Slot> slots(queue_depth);
    for (Slot &slot : slots) {
        slot.event = UniqueHandle(CreateEventA(nullptr, TRUE, FALSE, nullptr));
        if (!slot.event) fail("overlapped event allocation failed");
        slot.buffer = std::make_unique<AlignedBuffer>(static_cast<size_t>(max_read_length));
        if (!slot.buffer->data) fail("aligned request buffer allocation failed");
    }

    std::vector<double> batch_latencies;
    batch_latencies.reserve(iterations * ((requests.size() + queue_depth - 1) / queue_depth));
    uint64_t logical_bytes = 0;
    uint64_t read_bytes = 0;
    uint64_t batches = 0;
    uint64_t completed_requests = 0;
    const double cpu_start = process_cpu_seconds();
    const auto wall_start = std::chrono::steady_clock::now();

    for (size_t iteration = 0; iteration < iterations; ++iteration) {
        for (size_t first = 0; first < requests.size(); first += queue_depth) {
            const size_t count = std::min(queue_depth, requests.size() - first);
            const auto batch_start = std::chrono::steady_clock::now();
            std::vector<DWORD> transferred(count, 0);
            for (size_t index = 0; index < count; ++index) {
                const Request &request = requests[first + index];
                Slot &slot = slots[index];
                slot.overlapped = {};
                slot.overlapped.hEvent = slot.event.get();
                ResetEvent(slot.event.get());
                slot.overlapped.Offset = static_cast<DWORD>(request.read_offset);
                slot.overlapped.OffsetHigh = static_cast<DWORD>(request.read_offset >> 32);
                const BOOL ok = ReadFile(handle, slot.buffer->data,
                                         static_cast<DWORD>(request.read_length), &transferred[index],
                                         &slot.overlapped);
                if (!ok) {
                    const DWORD error = GetLastError();
                    if (error != ERROR_IO_PENDING) {
                        fail("ReadFile failed with error " + std::to_string(error));
                    }
                }
                logical_bytes += request.logical_length;
                read_bytes += request.read_length;
            }
            for (size_t index = 0; index < count; ++index) {
                if (!GetOverlappedResult(handle, &slots[index].overlapped, &transferred[index], TRUE)) {
                    fail("GetOverlappedResult failed with error " +
                         std::to_string(GetLastError()));
                }
                const Request &request = requests[first + index];
                if (transferred[index] != request.read_length) {
                    fail("short direct-I/O read in benchmark at " + std::to_string(request.layer) +
                         ":" + std::to_string(request.expert) + " offset " +
                         std::to_string(request.read_offset) + ": got " +
                         std::to_string(transferred[index]) + " of " +
                         std::to_string(request.read_length));
                }
            }
            const auto batch_end = std::chrono::steady_clock::now();
            batch_latencies.push_back(
                std::chrono::duration<double, std::micro>(batch_end - batch_start).count());
            ++batches;
            completed_requests += count;
        }
    }

    const auto wall_end = std::chrono::steady_clock::now();
    const double wall_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
    const double cpu_ms = (process_cpu_seconds() - cpu_start) * 1000.0;
    return {percentile(batch_latencies, 0.50), percentile(batch_latencies, 0.95),
            percentile(batch_latencies, 0.99), wall_ms, cpu_ms, logical_bytes, read_bytes,
            batches, completed_requests};
}

void write_stats(std::ostream &output, bool &first_record, const char *layout,
                 size_t queue_depth, size_t iterations, uint64_t file_bytes,
                 bool alignment_rejected, const Stats &stats) {
    const double wall_seconds = stats.wall_ms / 1000.0;
    const double direct_mb = static_cast<double>(stats.read_bytes) / (1024.0 * 1024.0);
    const double logical_mb = static_cast<double>(stats.logical_bytes) / (1024.0 * 1024.0);
    if (!first_record) output << ",\n";
    first_record = false;
    output << std::fixed << std::setprecision(6)
           << "{\"layout\":\"" << layout << "\",\"qd\":" << queue_depth
           << ",\"iterations\":" << iterations << ",\"file_bytes\":" << file_bytes
           << ",\"requests\":" << stats.requests << ",\"batches\":" << stats.batches
           << ",\"logical_bytes\":" << stats.logical_bytes
           << ",\"read_bytes\":" << stats.read_bytes
           << ",\"latency_us\":{\"p50\":" << stats.p50_us
           << ",\"p95\":" << stats.p95_us << ",\"p99\":" << stats.p99_us << "}"
           << ",\"throughput_mb_s\":" << direct_mb / wall_seconds
           << ",\"logical_throughput_mb_s\":" << logical_mb / wall_seconds
           << ",\"wall_ms\":" << stats.wall_ms << ",\"cpu_ms\":" << stats.cpu_ms
           << ",\"cpu_util_percent\":" << 100.0 * stats.cpu_ms / stats.wall_ms
           << ",\"direct_io\":true,\"overlapped\":true,\"alignment_probe_rejected\":"
           << (alignment_rejected ? "true" : "false") << "}";
}

void run_one_layout(std::ostream &output, bool &first_record, const char *layout,
                    const std::string &path, const std::string &manifest_path,
                    size_t iterations) {
    const std::vector<Request> requests = read_manifest(manifest_path);
    uint64_t file_bytes = 0;
    const UniqueHandle file = open_unbuffered(path, file_bytes);
    for (const Request &request : requests) {
        if (request.read_offset > file_bytes || request.read_length > file_bytes - request.read_offset) {
            fail("manifest range exceeds file: " + manifest_path);
        }
    }
    const bool alignment_rejected = probe_unaligned_rejection(static_cast<HANDLE>(file.get()));
    if (!alignment_rejected) fail("unbuffered alignment rejection probe did not reject offset 1");

    for (size_t queue_depth : {size_t(1), size_t(4), size_t(8), size_t(16), size_t(32)}) {
        Stats stats = run_layout(static_cast<HANDLE>(file.get()), requests, iterations, queue_depth);
        write_stats(output, first_record, layout, queue_depth, iterations, file_bytes,
                    alignment_rejected, stats);
    }
}

} // namespace

int main(int argc, char **argv) {
    const Options options = parse_options(argc, argv);
    std::ofstream file_output;
    std::ostream *output = &std::cout;
    if (!options.output.empty()) {
        file_output.open(options.output, std::ios::binary);
        if (!file_output) fail("cannot open output: " + options.output);
        output = &file_output;
    }
    bool first_record = true;
    *output << "{\"alignment_bytes\":4096,\"layouts\":[\n";
    run_one_layout(*output, first_record, "gguf", options.gguf, options.gguf_manifest,
                   options.iterations);
    run_one_layout(*output, first_record, "ftw1", options.ftw1, options.ftw1_manifest,
                   options.iterations);
    *output << "]}\n";
    return 0;
}
#endif
