/** Measure GPU-resident and H2D-plus-launch latency for a byte-sized expert. */

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#if defined(_WIN32) || defined(_WIN64)
#define NOMINMAX
#include <Windows.h>
#endif

namespace {

struct Stats {
    double mean_us;
    double p50_us;
    double p95_us;
    double p99_us;
};

void check(hipError_t status, const char *operation) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s failed: %s\n", operation, hipGetErrorString(status));
        std::exit(2);
    }
}

__global__ void touch_kernel(const unsigned char *data, unsigned int *sink, size_t bytes) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned int sum = 0;
    for (size_t i = index; i < bytes; i += stride) sum += data[i];
    if (index == 0) *sink = sum;
}

void launch_touch(const unsigned char *device_data, unsigned int *sink, size_t bytes) {
    const unsigned int blocks = static_cast<unsigned int>(std::min<size_t>(256, (bytes + 255) / 256));
    hipLaunchKernelGGL(touch_kernel, dim3(std::max(1u, blocks)), dim3(256), 0, 0,
                       device_data, sink, bytes);
    check(hipGetLastError(), "hipLaunchKernelGGL");
    check(hipDeviceSynchronize(), "hipDeviceSynchronize");
}

double percentile(std::vector<double> values, double fraction) {
    std::sort(values.begin(), values.end());
    const size_t index = std::min(values.size() - 1,
                                  static_cast<size_t>(fraction * (values.size() - 1)));
    return values[index];
}

Stats measure(size_t iterations, const std::function<void()> &operation) {
    std::vector<double> samples;
    samples.reserve(iterations);
    double total_us = 0.0;
    for (size_t i = 0; i < iterations; ++i) {
        const auto start = std::chrono::steady_clock::now();
        operation();
        const auto stop = std::chrono::steady_clock::now();
        const double elapsed_us = std::chrono::duration<double, std::micro>(stop - start).count();
        samples.push_back(elapsed_us);
        total_us += elapsed_us;
    }
    return {total_us / iterations, percentile(samples, 0.50), percentile(samples, 0.95),
            percentile(samples, 0.99)};
}

size_t parse_size(const char *value) {
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (!end || *end != '\0' || parsed == 0) {
        std::fprintf(stderr, "invalid positive byte count: %s\n", value);
        std::exit(2);
    }
    return static_cast<size_t>(parsed);
}

size_t parse_iterations(const char *value) {
    const size_t iterations = parse_size(value);
    if (iterations < 5) {
        std::fprintf(stderr, "iterations must be at least 5\n");
        std::exit(2);
    }
    return iterations;
}

#if defined(_WIN32) || defined(_WIN64)
struct SsdReader {
    HANDLE handle = INVALID_HANDLE_VALUE;

    explicit SsdReader(const std::string &path) {
        handle = CreateFileA(path.c_str(), GENERIC_READ,
                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                             OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
        if (handle == INVALID_HANDLE_VALUE) {
            std::fprintf(stderr, "CreateFile(FILE_FLAG_NO_BUFFERING) failed: %lu\n", GetLastError());
            std::exit(2);
        }
    }

    ~SsdReader() {
        if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
    }

    void read(void *destination, size_t bytes) const {
        LARGE_INTEGER origin{};
        if (!SetFilePointerEx(handle, origin, nullptr, FILE_BEGIN)) {
            std::fprintf(stderr, "SetFilePointerEx failed: %lu\n", GetLastError());
            std::exit(2);
        }
        DWORD transferred = 0;
        if (!ReadFile(handle, destination, static_cast<DWORD>(bytes), &transferred, nullptr) ||
            transferred != bytes) {
            std::fprintf(stderr, "short FILE_FLAG_NO_BUFFERING read: got %lu of %zu\n",
                         static_cast<unsigned long>(transferred), bytes);
            std::exit(2);
        }
    }
};
#endif

} // namespace

int main(int argc, char **argv) {
    size_t bytes = 589824;
    size_t iterations = 100;
    std::string input_file;
    for (int i = 1; i < argc; ++i) {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "usage: benchmark_gpu_paths [--bytes N] [--iterations N] [--input-file PATH]\n");
            return 2;
        }
        const std::string key = argv[i++];
        if (key == "--bytes") bytes = parse_size(argv[i]);
        else if (key == "--iterations") iterations = parse_iterations(argv[i]);
        else if (key == "--input-file") input_file = argv[i];
        else {
            std::fprintf(stderr, "usage: benchmark_gpu_paths [--bytes N] [--iterations N] [--input-file PATH]\n");
            return 2;
        }
    }

    int device_count = 0;
    check(hipGetDeviceCount(&device_count), "hipGetDeviceCount");
    if (device_count == 0) {
        std::fprintf(stderr, "no HIP device is visible\n");
        return 2;
    }
    check(hipSetDevice(0), "hipSetDevice");

    unsigned char *host = nullptr;
    unsigned char *device = nullptr;
    unsigned int *sink = nullptr;
    check(hipHostMalloc(reinterpret_cast<void **>(&host), bytes, hipHostMallocDefault),
          "hipHostMalloc");
    check(hipMalloc(reinterpret_cast<void **>(&device), bytes), "hipMalloc");
    check(hipMalloc(reinterpret_cast<void **>(&sink), sizeof(*sink)), "hipMalloc sink");
    std::fill(host, host + bytes, 1);

#if defined(_WIN32) || defined(_WIN64)
    std::unique_ptr<SsdReader> ssd_reader;
    if (!input_file.empty()) {
        if (bytes % 4096 != 0 || reinterpret_cast<uintptr_t>(host) % 4096 != 0) {
            std::fprintf(stderr, "--input-file requires a 4096-byte-aligned size and host buffer\n");
            return 2;
        }
        ssd_reader = std::make_unique<SsdReader>(input_file);
    }
#else
    if (!input_file.empty()) {
        std::fprintf(stderr, "--input-file mode requires Windows\n");
        return 2;
    }
#endif

    auto copy_only = [&] {
        check(hipMemcpy(device, host, bytes, hipMemcpyHostToDevice), "hipMemcpy H2D");
        check(hipDeviceSynchronize(), "hipDeviceSynchronize H2D");
    };
    auto launch_only = [&] { launch_touch(device, sink, bytes); };
    auto copy_and_launch = [&] {
        copy_only();
        launch_only();
    };
#if defined(_WIN32) || defined(_WIN64)
    auto ssd_only = [&] { ssd_reader->read(host, bytes); };
    auto ssd_copy_and_launch = [&] {
        ssd_only();
        copy_and_launch();
    };
#endif

#if defined(_WIN32) || defined(_WIN64)
    if (ssd_reader) ssd_copy_and_launch();
#endif
    copy_only();
    launch_only();
    const Stats h2d = measure(iterations, copy_only);
    const Stats resident = measure(iterations, launch_only);
    const Stats transfer_and_launch = measure(iterations, copy_and_launch);
#if defined(_WIN32) || defined(_WIN64)
    const Stats *ssd = nullptr;
    const Stats *ssd_route = nullptr;
    Stats ssd_stats{};
    Stats ssd_route_stats{};
    if (ssd_reader) {
        ssd_stats = measure(iterations, ssd_only);
        ssd_route_stats = measure(iterations, ssd_copy_and_launch);
        ssd = &ssd_stats;
        ssd_route = &ssd_route_stats;
    }
#endif

    unsigned int checksum = 0;
    check(hipMemcpy(&checksum, sink, sizeof(checksum), hipMemcpyDeviceToHost), "hipMemcpy checksum");
    check(hipFree(sink), "hipFree sink");
    check(hipFree(device), "hipFree device");
    check(hipHostFree(host), "hipHostFree");

    std::printf(
        "{\"bytes\":%zu,\"iterations\":%zu,\"input_file\":\"%s\",\"h2d_only_us\":{\"mean\":%.6f,\"p50\":%.6f,\"p95\":%.6f,\"p99\":%.6f},"
        "\"gpu_resident_us\":{\"mean\":%.6f,\"p50\":%.6f,\"p95\":%.6f,\"p99\":%.6f},"
        "\"h2d_plus_launch_us\":{\"mean\":%.6f,\"p50\":%.6f,\"p95\":%.6f,\"p99\":%.6f},"
        "\"ssd_only_us\":%s,\"ssd_plus_h2d_plus_launch_us\":%s,\"checksum\":%u}\n",
        bytes, iterations, input_file.c_str(),
        h2d.mean_us, h2d.p50_us, h2d.p95_us, h2d.p99_us,
        resident.mean_us, resident.p50_us, resident.p95_us, resident.p99_us,
        transfer_and_launch.mean_us, transfer_and_launch.p50_us,
        transfer_and_launch.p95_us, transfer_and_launch.p99_us,
#if defined(_WIN32) || defined(_WIN64)
        ssd ? ("{\"mean\":" + std::to_string(ssd->mean_us) + ",\"p50\":" +
               std::to_string(ssd->p50_us) + ",\"p95\":" + std::to_string(ssd->p95_us) +
               ",\"p99\":" + std::to_string(ssd->p99_us) + "}").c_str() : "null",
        ssd_route ? ("{\"mean\":" + std::to_string(ssd_route->mean_us) + ",\"p50\":" +
                     std::to_string(ssd_route->p50_us) + ",\"p95\":" +
                     std::to_string(ssd_route->p95_us) + ",\"p99\":" +
                     std::to_string(ssd_route->p99_us) + "}").c_str() : "null",
#else
        "null", "null",
#endif
        checksum);
    return 0;
}
