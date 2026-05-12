#include "reduce_shared.cuh"
#include "cuda_check.cuh"
#include "device_buffer.cuh"

#include <vector>

/*
 * Shared memory reduce kernel
 *
 * 步骤：
 *   1. 每个线程从 global memory 读一个元素到 shared memory
 *   2. 越界线程写 0（identity element for sum）
 *   3. 二分归约：每轮将 stride 减半，前 stride 个线程做加法
 *   4. 线程 0 写出 block 的 partial sum
 *
 * 为什么用 shared memory？
 *   shared memory 是 on-chip SRAM，延迟约 20-30 cycles，
 *   而 global memory（DRAM）延迟约 400-800 cycles。
 *   block 内线程多次读写归约数据时，shared memory 快得多。
 *
 * 为什么需要 __syncthreads()？
 *   归约是分轮进行的。每轮中，线程 i 需要读取线程 i+stride 的值。
 *   如果不同步，线程 i 可能读到上一轮或下一轮的过期数据。
 *   __syncthreads() 确保 block 内所有线程都完成当前轮再进入下一轮。
 */

// 使用 extern __shared__ 动态分配，避免模板中使用固定大小数组
template <typename T>
__global__ void reduce_shared_kernel(const T* input, T* partial_sums, int n) {
    extern __shared__ char shared_raw[];
    T* sdata = reinterpret_cast<T*>(shared_raw);

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // 从 global memory 读入 shared memory，越界写 0
    sdata[tid] = (gid < n) ? input[gid] : T(0);
    __syncthreads();

    // 二分归约
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    // 线程 0 写出该 block 的 partial sum
    if (tid == 0) {
        partial_sums[blockIdx.x] = sdata[0];
    }
}

template <typename T>
T reduce_shared(const T* d_input, int n, int threads_per_block) {
    if (n <= 0) return T(0);

    int num_blocks = (n + threads_per_block - 1) / threads_per_block;

    DeviceBuffer<T> d_partial(num_blocks);

    // 动态 shared memory 大小 = threads_per_block * sizeof(T)
    size_t shared_bytes = threads_per_block * sizeof(T);
    reduce_shared_kernel<<<num_blocks, threads_per_block, shared_bytes>>>(
        d_input, d_partial.get(), n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<T> h_partial(num_blocks);
    CUDA_CHECK(cudaMemcpy(h_partial.data(), d_partial.get(),
                          num_blocks * sizeof(T), cudaMemcpyDeviceToHost));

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
template float reduce_shared<float>(const float*, int, int);
template int reduce_shared<int>(const int*, int, int);
