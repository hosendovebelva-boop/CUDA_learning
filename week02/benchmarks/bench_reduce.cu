#include "cuda_check.cuh"
#include "device_buffer.cuh"
#include "reduce_naive.cuh"
#include "reduce_shared.cuh"
#include "reduce_shuffle.cuh"
#include "test_utils.cuh"

#include <algorithm>
#include <cstdio>
#include <vector>

/*
 * bench_reduce.cu
 *
 * Enhanced benchmark for three parallel reduction implementations.
 * Reports per-run statistics (avg/min/max), effective bandwidth,
 * and correctness status at three sizes: 1K, 1M, 64M.
 */

template <typename T>
struct BenchResult {
    T value;
    float avg_ms;
    float min_ms;
    float max_ms;
};

// Benchmark a single reduce function with per-run CUDA Event timing.
// Each invocation is individually timed for accurate min/max statistics.
template <typename T, typename ReduceFunc>
BenchResult<T> bench_one(ReduceFunc func, const T* d_input, int n,
                         int warmup = 5, int repeat = 20) {
    // Warmup runs (not timed)
    for (int i = 0; i < warmup; ++i) {
        func(d_input, n);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed runs: each invocation gets its own event pair
    std::vector<float> timings(repeat);
    T result = T(0);

    for (int i = 0; i < repeat; ++i) {
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        CUDA_CHECK(cudaEventRecord(start));
        result = func(d_input, n);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        timings[i] = ms;

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    }

    float sum = 0.0f;
    float min_ms = timings[0];
    float max_ms = timings[0];
    for (float t : timings) {
        sum += t;
        min_ms = std::min(min_ms, t);
        max_ms = std::max(max_ms, t);
    }

    return {result, sum / repeat, min_ms, max_ms};
}

// Compute effective bandwidth in GB/s.
// Reduction reads n * sizeof(T) bytes from global memory (each element read once).
static float bandwidth_gb_s(int n, std::size_t elem_size, float avg_ms) {
    if (avg_ms <= 0.0f) return 0.0f;
    double bytes = static_cast<double>(n) * static_cast<double>(elem_size);
    double seconds = static_cast<double>(avg_ms) * 1e-3;
    return static_cast<float>(bytes / seconds / 1e9);
}

template <typename T>
void run_benchmark(const char* type_name) {
    struct SizeEntry {
        const char* label;
        int n;
    };

    const SizeEntry sizes[] = {
        {"1K",  1024},              // Launch overhead observation
        {"1M",  1 << 20},           // Regular throughput
        {"64M", 1 << 26},           // Memory bandwidth saturation
    };

    // Wrapper functions to adapt 3-arg reduce signatures to 2-arg pointers.
    // The reduce functions have a default 3rd parameter (threads_per_block),
    // so we need thin wrappers with a 2-arg signature.
    struct KernelEntry {
        const char* name;
        T (*func)(const T*, int);
    };

    auto wrap_naive   = [](const T* d, int nn) -> T { return reduce_naive<T>(d, nn); };
    auto wrap_shared  = [](const T* d, int nn) -> T { return reduce_shared<T>(d, nn); };
    auto wrap_shuffle = [](const T* d, int nn) -> T { return reduce_shuffle<T>(d, nn); };

    KernelEntry kernels[] = {
        {"Naive",   +wrap_naive},
        {"Shared",  +wrap_shared},
        {"Shuffle", +wrap_shuffle},
    };

    std::printf("\n=== Benchmark <%s> ===\n", type_name);
    std::printf("%-7s | %-8s | %9s | %9s | %9s | %9s | %s\n",
                "N", "Kernel", "Avg(ms)", "Min(ms)", "Max(ms)", "BW(GB/s)", "Status");
    std::printf("--------+----------+-----------+-----------+-----------+-----------+-------\n");

    for (const auto& sz : sizes) {
        int n = sz.n;
        auto h_input = generate_input<T>(n);
        T cpu_ref = sum_reference<T>(h_input, n);

        DeviceBuffer<T> d_input(n);
        CUDA_CHECK(cudaMemcpy(d_input.get(), h_input.data(),
                              n * sizeof(T), cudaMemcpyHostToDevice));

        for (const auto& kern : kernels) {
            auto r = bench_one<T>([&](const T* d, int nn) {
                return kern.func(d, nn);
            }, d_input.get(), n);

            // Correctness check
            bool ok = true;
            if constexpr (std::is_floating_point_v<T>) {
                T denom = std::abs(cpu_ref) > T(1e-6) ? std::abs(cpu_ref) : T(1e-6);
                ok = std::abs(r.value - cpu_ref) / denom < T(1e-3);
            } else {
                ok = (r.value == cpu_ref);
            }

            float bw = bandwidth_gb_s(n, sizeof(T), r.avg_ms);

            std::printf("%-7s | %-8s | %9.3f | %9.3f | %9.3f | %9.2f | %s\n",
                        sz.label, kern.name,
                        r.avg_ms, r.min_ms, r.max_ms, bw,
                        ok ? "OK" : "!!");
        }

        // Separator between size groups
        std::printf("--------+----------+-----------+-----------+-----------+-----------+-------\n");
    }
}

int main() {
    std::printf("Parallel Reduce Benchmark (Enhanced)\n");
    std::printf("=====================================\n");
    std::printf("Warmup: 5 runs | Repeat: 20 runs per (size, kernel)\n");

    run_benchmark<float>("float");
    run_benchmark<int>("int");

    std::printf("\nDone.\n");
    return 0;
}
