#include "reduce_shuffle.cuh"
#include "cuda_check.cuh"
#include "device_buffer.cuh"

#include <vector>

/*
 * Warp shuffle reduce
 *
 * Warp 是 GPU 上真正的 SIMD 执行单元（32 个线程）。
 * 同一 warp 内的线程天然同步（lockstep 执行），可以用
 * __shfl_down_sync 直接交换寄存器值，无需经过 shared memory。
 *
 * 优势：
 *   - 不需要 shared memory 作为中间存储
 *   - 不需要 __syncthreads()（warp 内天然同步）
 *   - 延迟更低：寄存器到寄存器，约 1 cycle
 *
 * 两层归约：
 *   1. warp 内：__shfl_down_sync 做 5 轮（32 → 1）
 *   2. warp 间：每个 warp 的 lane 0 写入 shared memory，
 *      再由前几个线程做一次 warp_reduce_sum
 */

// --- Warp 级别归约（device 函数）---
template <typename T>
__device__ T warp_reduce_sum(T val) {
    // 5 轮 shuffle：offset = 16, 8, 4, 2, 1
    // 0xffffffff 表示所有 32 个 lane 都参与
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// --- Block 级别 kernel ---
template <typename T>
__global__ void reduce_shuffle_kernel(const T* input, T* partial_sums, int n) {
    // 每个 block 最多 blockDim.x / 32 个 warp
    extern __shared__ char shared_raw[];
    T* sdata = reinterpret_cast<T*>(shared_raw);

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // 读取输入，越界为 0
    T val = (gid < n) ? input[gid] : T(0);

    // 第一层：warp 内归约
    val = warp_reduce_sum(val);

    // 每个 warp 的 lane 0 写入 shared memory
    int lane = tid % warpSize;
    int warp_id = tid / warpSize;

    if (lane == 0) {
        sdata[warp_id] = val;
    }
    __syncthreads();

    // 第二层：前 num_warps 个线程读 shared memory，再做一次 warp 归约
    int num_warps = blockDim.x / warpSize;
    val = (tid < num_warps) ? sdata[tid] : T(0);

    // 只需要第一个 warp 做归约
    if (warp_id == 0) {
        val = warp_reduce_sum(val);
    }

    // 线程 0 写出 block 的 partial sum
    if (tid == 0) {
        partial_sums[blockIdx.x] = val;
    }
}

template <typename T>
T reduce_shuffle(const T* d_input, int n, int threads_per_block) {
    if (n <= 0) return T(0);

    int num_blocks = (n + threads_per_block - 1) / threads_per_block;

    DeviceBuffer<T> d_partial(num_blocks);

    // shared memory 大小 = 每个 block 的 warp 数 * sizeof(T)
    int num_warps = threads_per_block / 32;
    size_t shared_bytes = num_warps * sizeof(T);
    reduce_shuffle_kernel<<<num_blocks, threads_per_block, shared_bytes>>>(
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
template float reduce_shuffle<float>(const float*, int, int);
template int reduce_shuffle<int>(const int*, int, int);
