#include "cuda_check.cuh"
#include "device_buffer.cuh"
#include "reduce_naive.cuh"
#include "reduce_shared.cuh"
#include "reduce_shuffle.cuh"
#include "test_utils.cuh"

#include <cstdio>
#include <vector>

/*
 * bench_reduce.cu
 *
 * 统一 benchmark，对比三种 reduce 实现在不同规模下的性能。
 * 使用 CUDA Event timing 测量 kernel 执行时间。
 *
 * 输出表格：N | Naive(ms) | Shared(ms) | Shuffle(ms) | CPU Reference
 */

// 用 CUDA Event 测量一个 reduce 函数的执行时间（毫秒）
// 返回结果和耗时
template <typename T>
struct BenchResult {
    T value;
    float ms;
};

template <typename T, typename ReduceFunc>
BenchResult<T> bench_one(ReduceFunc func, const T* d_input, int n, int warmup = 3, int repeat = 10) {
    // Warmup
    T result = T(0);
    for (int i = 0; i < warmup; ++i) {
        result = func(d_input, n);
    }

    // Timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < repeat; ++i) {
        result = func(d_input, n);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return {result, total_ms / repeat};
}

template <typename T>
void run_benchmark(const char* type_name) {
    const int sizes[] = {1 << 20, 1 << 22, 1 << 24};
    const char* size_names[] = {"2^20", "2^22", "2^24"};

    std::printf("\n=== Benchmark <%s> ===\n", type_name);
    std::printf("%-8s | %12s | %12s | %12s | %15s\n",
                "N", "Naive(ms)", "Shared(ms)", "Shuffle(ms)", "CPU Reference");
    std::printf("---------+--------------+--------------+--------------+-----------------\n");

    for (int i = 0; i < 3; ++i) {
        int n = sizes[i];
        auto h_input = generate_input<T>(n);
        T cpu_ref = sum_reference<T>(h_input, n);

        DeviceBuffer<T> d_input(n);
        CUDA_CHECK(cudaMemcpy(d_input.get(), h_input.data(),
                              n * sizeof(T), cudaMemcpyHostToDevice));

        // 用 lambda 包装各个 reduce 函数
        auto naive_func = [](const T* d, int nn) { return reduce_naive<T>(d, nn); };
        auto shared_func = [](const T* d, int nn) { return reduce_shared<T>(d, nn); };
        auto shuffle_func = [](const T* d, int nn) { return reduce_shuffle<T>(d, nn); };

        auto r_naive = bench_one<T>(naive_func, d_input.get(), n);
        auto r_shared = bench_one<T>(shared_func, d_input.get(), n);
        auto r_shuffle = bench_one<T>(shuffle_func, d_input.get(), n);

        // 验证正确性
        bool naive_ok = true, shared_ok = true, shuffle_ok = true;
        if constexpr (std::is_floating_point_v<T>) {
            auto rel_err = [](T gpu, T cpu) {
                T denom = std::abs(cpu) > T(1e-6) ? std::abs(cpu) : T(1e-6);
                return std::abs(gpu - cpu) / denom;
            };
            naive_ok = rel_err(r_naive.value, cpu_ref) < T(1e-3);
            shared_ok = rel_err(r_shared.value, cpu_ref) < T(1e-3);
            shuffle_ok = rel_err(r_shuffle.value, cpu_ref) < T(1e-3);
        } else {
            naive_ok = (r_naive.value == cpu_ref);
            shared_ok = (r_shared.value == cpu_ref);
            shuffle_ok = (r_shuffle.value == cpu_ref);
        }

        if constexpr (std::is_floating_point_v<T>) {
            std::printf("%-8s | %9.3f %s | %9.3f %s | %9.3f %s | %.4f\n",
                        size_names[i],
                        r_naive.ms, naive_ok ? "OK" : "!!",
                        r_shared.ms, shared_ok ? "OK" : "!!",
                        r_shuffle.ms, shuffle_ok ? "OK" : "!!",
                        static_cast<double>(cpu_ref));
        } else {
            std::printf("%-8s | %9.3f %s | %9.3f %s | %9.3f %s | %d\n",
                        size_names[i],
                        r_naive.ms, naive_ok ? "OK" : "!!",
                        r_shared.ms, shared_ok ? "OK" : "!!",
                        r_shuffle.ms, shuffle_ok ? "OK" : "!!",
                        static_cast<int>(cpu_ref));
        }
    }
}

int main() {
    std::printf("Parallel Reduce Benchmark\n");
    std::printf("=========================\n");

    run_benchmark<float>("float");
    run_benchmark<int>("int");

    std::printf("\nDone.\n");
    return 0;
}
