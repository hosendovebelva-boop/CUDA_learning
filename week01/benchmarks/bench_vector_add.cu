#include "cuda_check.cuh"
#include "device_buffer.cuh"
#include "vector_add.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

/*
 * benchmark 和 correctness test 分开：
 *
 *   tests/test_vector_add.cu       只关心结果是否正确。
 *   benchmarks/bench_vector_add.cu 关心 kernel 时间和有效带宽。
 *
 * 但 benchmark 里仍保留最小正确性检查。
 * GPU 程序里“算错但很快”没有意义。
 */

namespace {

bool check_result(const std::vector<float>& a, const std::vector<float>& b, const std::vector<float>& c) {
    constexpr float tolerance = 1e-5f;
    for (std::size_t i = 0; i < c.size(); ++i) {
        if (std::fabs(c[i] - (a[i] + b[i])) > tolerance) {
            return false;
        }
    }
    return true;
}

float benchmark_kernel_once(DeviceBuffer<float>& d_a,
                            DeviceBuffer<float>& d_b,
                            DeviceBuffer<float>& d_c,
                            int n,
                            int repeat) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    /*
     * warm-up：
     * 第一次 kernel launch 可能包含 CUDA context 初始化等额外开销。
     * 它不代表稳定状态下的 kernel 时间，所以不计入统计。
     */
    launch_vector_add_kernel(d_a.get(), d_b.get(), d_c.get(), n);
    CUDA_CHECK(cudaDeviceSynchronize());

    /*
     * CUDA event 记录的是 GPU 时间线。
     * 这里测的是 kernel-only 时间，不包含 Host to Device / Device to Host 拷贝。
     */
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < repeat; ++i) {
        launch_vector_add_kernel(d_a.get(), d_b.get(), d_c.get(), n);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(start));

    return elapsed_ms / static_cast<float>(repeat);
}

void run_benchmark(int n, int repeat) {
    std::vector<float> a(n);
    std::vector<float> b(n);
    std::vector<float> c(n, 0.0f);

    for (int i = 0; i < n; ++i) {
        a[i] = static_cast<float>(i % 97) * 0.1f;
        b[i] = static_cast<float>(i % 53) * 0.2f;
    }

    DeviceBuffer<float> d_a(a.size());
    DeviceBuffer<float> d_b(b.size());
    DeviceBuffer<float> d_c(c.size());

    CUDA_CHECK(cudaMemcpy(d_a.get(), a.data(), d_a.bytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b.get(), b.data(), d_b.bytes(), cudaMemcpyHostToDevice));

    const float kernel_ms = benchmark_kernel_once(d_a, d_b, d_c, n, repeat);

    CUDA_CHECK(cudaMemcpy(c.data(), d_c.get(), d_c.bytes(), cudaMemcpyDeviceToHost));
    const bool correct = check_result(a, b, c);

    /*
     * vector add 每个元素大约：
     *   读取 a: 4 bytes
     *   读取 b: 4 bytes
     *   写入 c: 4 bytes
     *
     * 所以有效数据量约为 3 * n * sizeof(float)。
     */
    const double bytes = 3.0 * static_cast<double>(n) * sizeof(float);
    const double seconds = static_cast<double>(kernel_ms) / 1000.0;
    const double bandwidth_gbs = bytes / seconds / 1.0e9;

    std::cout << std::setw(12) << n
              << std::setw(14) << std::fixed << std::setprecision(4) << kernel_ms
              << std::setw(20) << std::fixed << std::setprecision(2) << bandwidth_gbs
              << std::setw(10) << (correct ? "PASS" : "FAIL")
              << "\n";
}

}  // namespace

int main() {
    try {
        constexpr int repeat = 100;

        std::cout << std::setw(12) << "N"
                  << std::setw(14) << "Kernel(ms)"
                  << std::setw(20) << "Bandwidth(GB/s)"
                  << std::setw(10) << "Check"
                  << "\n";

        run_benchmark(1 << 20, repeat);
        run_benchmark(1 << 22, repeat);
        run_benchmark(1 << 24, repeat);

        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "bench_vector_add: FAIL\n" << error.what() << "\n";
        return EXIT_FAILURE;
    }
}
