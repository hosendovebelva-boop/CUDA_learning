#include "reduce_naive.cuh"
#include "cuda_check.cuh"
#include "device_buffer.cuh"

#include <vector>

/*
 * Naive reduce kernel
 *
 * 每个 block 中只有线程 0 循环累加该 block 负责的所有元素。
 * 其余线程完全空闲 — 这是最 naive 的实现。
 *
 * 为什么这样设计？
 *   GPU 的 SM 上可能同时有数百个线程，但这个 kernel 让
 *   每个 block 只有 1 个线程在干活。block 内没有并行归约，
 *   所以性能很差。作为 baseline，帮助理解后续优化的价值。
 */
template <typename T>
__global__ void reduce_naive_kernel(const T* input, T* partial_sums, int n) {
    // 每个 block 负责 blockDim.x 个连续元素
    int block_start = blockIdx.x * blockDim.x;
    int block_end = min(block_start + blockDim.x, n);

    // 只有线程 0 做累加
    if (threadIdx.x == 0) {
        T sum = 0;
        for (int i = block_start; i < block_end; ++i) {
            sum += input[i];
        }
        partial_sums[blockIdx.x] = sum;
    }
}

template <typename T>
T reduce_naive(const T* d_input, int n, int threads_per_block) {
    if (n <= 0) return T(0);

    int num_blocks = (n + threads_per_block - 1) / threads_per_block;

    // 分配 partial sums 的设备内存
    DeviceBuffer<T> d_partial(num_blocks);

    // 启动 kernel
    reduce_naive_kernel<<<num_blocks, threads_per_block>>>(d_input, d_partial.get(), n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // 拷回 CPU 侧，累加得到最终结果
    std::vector<T> h_partial(num_blocks);
    CUDA_CHECK(cudaMemcpy(h_partial.data(), d_partial.get(),
                          num_blocks * sizeof(T), cudaMemcpyDeviceToHost));

    // CPU 侧用 double 累加（float 时避免精度丢失）
    if constexpr (std::is_floating_point_v<T>) {
        double total = 0.0;
        for (int i = 0; i < num_blocks; ++i) {
            total += static_cast<double>(h_partial[i]);
        }
        return static_cast<T>(total);
    } else {
        T total = 0;
        for (int i = 0; i < num_blocks; ++i) {
            total += h_partial[i];
        }
        return total;
    }
}

// 显式实例化
template float reduce_naive<float>(const float*, int, int);
template int reduce_naive<int>(const int*, int, int);
