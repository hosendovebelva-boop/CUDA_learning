#include "matmul_tiled.cuh"
#include "cuda_check.cuh"
#include "device_buffer.cuh"

#include <cuda_runtime.h>

static constexpr int TILE = 16;  // block = 16x16 = 256 threads，一个 block 算一个 16x16 C tile

/*
 * tiled matmul kernel
 *
 * 每个 block 负责输出 C 的一个 TILE×TILE 子块：
 *   block 的左上角输出坐标 = (blockIdx.y*TILE, blockIdx.x*TILE)
 *   block 内线程 (threadIdx.y, threadIdx.x) 负责该子块里的一个元素。
 *
 * 沿 K 维把 K 切成 ceil(K/TILE) 个 k-tile，逐块累加：
 *   As[ty][tx] = A[row][t*TILE + tx]   —— 读 A 的当前 k-tile（一行片段）
 *   Bs[ty][tx] = B[t*TILE + ty][col]   —— 读 B 的当前 k-tile（一列片段）
 *   同步后：acc += sum_kk As[ty][kk] * Bs[kk][tx]
 *
 * 边界处理：M/N/K 不是 TILE 整数倍时，越界的 shared memory 槽位补 0，
 * 这样点积里多出来的项是 0，不影响结果，也避免读越界。
 *
 * 为什么比 naive 快：
 *   As/Bs 里每个元素被 block 内 TILE 个线程复用，global memory 访问量降为 1/TILE。
 *   matmul 的算术强度 O(N) 足够高 —— 一旦把访存压下来，瓶颈才显出 compute 的一面。
 */
__global__ void matmul_tiled_kernel(const float* __restrict__ A,
                                    const float* __restrict__ B,
                                    float* __restrict__ C,
                                    int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    float acc = 0.0f;

    int num_tiles = (K + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE + tx;  // A 当前 tile 的列
        int b_row = t * TILE + ty;  // B 当前 tile 的行

        // 协作载入（越界补 0）
        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;

        __syncthreads();

        // 用 shared memory 里的 tile 累加部分积
        #pragma unroll
        for (int kk = 0; kk < TILE; ++kk) {
            acc += As[ty][kk] * Bs[kk][tx];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

void launch_matmul_tiled(const float* dA, const float* dB, float* dC, int M, int N, int K) {
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);

    matmul_tiled_kernel<<<grid, block>>>(dA, dB, dC, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}

std::vector<float> matmul_tiled(const std::vector<float>& A, const std::vector<float>& B,
                                int M, int N, int K) {
    DeviceBuffer<float> dA(static_cast<std::size_t>(M) * K);
    DeviceBuffer<float> dB(static_cast<std::size_t>(K) * N);
    DeviceBuffer<float> dC(static_cast<std::size_t>(M) * N);

    CUDA_CHECK(cudaMemcpy(dA.get(), A.data(), dA.bytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB.get(), B.data(), dB.bytes(), cudaMemcpyHostToDevice));

    launch_matmul_tiled(dA.get(), dB.get(), dC.get(), M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> result(static_cast<std::size_t>(M) * N);
    CUDA_CHECK(cudaMemcpy(result.data(), dC.get(), dC.bytes(), cudaMemcpyDeviceToHost));
    return result;
}
