#include "cuda_check.cuh"
#include "device_buffer.cuh"
#include "test_utils.cuh"
#include "transpose_copy.cuh"
#include "transpose_naive.cuh"
#include "transpose_tiled.cuh"
#include "transpose_padded.cuh"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <vector>

/*
 * bench_transpose
 *
 * 对四个版本进行统一 benchmark：
 *   1. copy（baseline，不转置）
 *   2. naive transpose
 *   3. tiled transpose（shared memory，有 bank conflict）
 *   4. padded tiled transpose（shared memory，无 bank conflict）
 *
 * 每个版本测量有效带宽（GB/s）。
 * 转置操作读写各一次完整矩阵，所以：
 *   effective bytes = 2 × width × height × sizeof(float)
 */

struct BenchResult {
    float avg_ms;
    float min_ms;
    float max_ms;
    float bandwidth_gbs;
    bool correct;
};

using LaunchFunc = std::function<void(const float*, float*, int, int)>;

BenchResult bench_kernel(LaunchFunc launch, const float* d_in, float* d_out,
                         int width, int height, int warmup, int repeat) {
    // warmup
    for (int i = 0; i < warmup; ++i) {
        launch(d_in, d_out, width, height);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // timed runs
    std::vector<float> timings(repeat);

    for (int i = 0; i < repeat; ++i) {
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        CUDA_CHECK(cudaEventRecord(start));
        launch(d_in, d_out, width, height);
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
    float avg_ms = sum / static_cast<float>(repeat);

    double bytes = 2.0 * width * height * sizeof(float);
    double seconds = static_cast<double>(avg_ms) * 1e-3;
    float bw = static_cast<float>(bytes / seconds / 1e9);

    return {avg_ms, min_ms, max_ms, bw, false};
}

void run_benchmark(int width, int height, int warmup, int repeat) {
    std::size_t n = static_cast<std::size_t>(width) * height;

    std::printf("--- Matrix %d x %d ---\n", width, height);

    // 准备输入
    auto h_input = generate_matrix(width, height);

    DeviceBuffer<float> d_in(n);
    DeviceBuffer<float> d_out(n);
    CUDA_CHECK(cudaMemcpy(d_in.get(), h_input.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    // CPU 参考转置（用于验证）
    std::vector<float> cpu_ref(n);
    cpu_transpose(h_input.data(), cpu_ref.data(), width, height);

    // 定义 kernel 列表
    struct KernelInfo {
        const char* name;
        LaunchFunc launch;
        bool is_copy;  // copy 不做转置，用原始输入验证
    };

    KernelInfo kernels[] = {
        {"copy",   launch_copy_kernel,    true},
        {"naive",  launch_transpose_naive, false},
        {"tiled",  launch_transpose_tiled, false},
        {"padded", launch_transpose_padded, false},
    };

    std::printf("%-10s %10s %10s %10s %12s %7s\n",
                "Kernel", "Avg(ms)", "Min(ms)", "Max(ms)", "BW(GB/s)", "Check");

    for (auto& k : kernels) {
        // 清零输出
        CUDA_CHECK(cudaMemset(d_out.get(), 0, n * sizeof(float)));

        auto result = bench_kernel(k.launch, d_in.get(), d_out.get(),
                                   width, height, warmup, repeat);

        // 正确性验证（用最后一次 kernel 的输出）
        std::vector<float> h_out(n);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.get(), n * sizeof(float), cudaMemcpyDeviceToHost));

        const float* ref = k.is_copy ? h_input.data() : cpu_ref.data();
        bool correct = true;
        for (std::size_t i = 0; i < n; ++i) {
            if (std::fabs(h_out[i] - ref[i]) > 1e-5f) {
                correct = false;
                break;
            }
        }

        std::printf("%-10s %10.4f %10.4f %10.4f %12.2f %7s\n",
                    k.name, result.avg_ms, result.min_ms, result.max_ms,
                    result.bandwidth_gbs, correct ? "OK" : "FAIL");
    }

    std::printf("\n");
}

int main() {
    // 打印 GPU 信息
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s\n", prop.name);
    std::printf("Memory bandwidth (theoretical): %.1f GB/s\n",
                2.0 * prop.memoryClockRate * (prop.memoryBusWidth / 8) / 1.0e6);
    std::printf("Shared memory per block: %zu bytes\n\n", prop.sharedMemPerBlock);

    constexpr int warmup = 5;
    constexpr int repeat = 20;

    run_benchmark(1024, 1024, warmup, repeat);
    run_benchmark(4096, 4096, warmup, repeat);
    run_benchmark(2048, 3072, warmup, repeat);
    run_benchmark(1000, 1000, warmup, repeat);

    return 0;
}
