#include "matmul_naive.cuh"
#include "cuda_check.cuh"
#include "device_buffer.cuh"

#include <cuda_runtime.h>

static constexpr int BLOCK = 16;  // 16x16 = 256 threads / block

/*
 * naive matmul kernel
 *
 * 每个线程算一个 C[row][col]：
 *   acc = sum_{k=0..K-1} A[row*K + k] * B[k*N + col]
 *
 * 访存分析（warp 视角）：
 *   - 同一个 warp 内，threadIdx.x 连续 → col 连续。
 *     读 B[k*N + col]：连续线程读连续地址 → coalesced ✓
 *     读 A[row*K + k]：同一 warp 内 row 相同、k 相同 → 32 个线程读同一地址（broadcast）。
 *   - 但每个 k 都要重新从 global memory 取数，没有 shared memory / register 缓存，
 *     A 行被重复读 N 次、B 列被重复读 M 次，带宽被严重浪费。
 */
__global__ void matmul_naive_kernel(const float* __restrict__ A,
                                    const float* __restrict__ B,
                                    float* __restrict__ C,
                                    int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) {
        return;
    }

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = acc;
}

void launch_matmul_naive(const float* dA, const float* dB, float* dC, int M, int N, int K) {
    dim3 block(BLOCK, BLOCK);
    dim3 grid((N + BLOCK - 1) / BLOCK, (M + BLOCK - 1) / BLOCK);

    matmul_naive_kernel<<<grid, block>>>(dA, dB, dC, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}

std::vector<float> matmul_naive(const std::vector<float>& A, const std::vector<float>& B,
                                int M, int N, int K) {
    DeviceBuffer<float> dA(static_cast<std::size_t>(M) * K);
    DeviceBuffer<float> dB(static_cast<std::size_t>(K) * N);
    DeviceBuffer<float> dC(static_cast<std::size_t>(M) * N);

    CUDA_CHECK(cudaMemcpy(dA.get(), A.data(), dA.bytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB.get(), B.data(), dB.bytes(), cudaMemcpyHostToDevice));

    launch_matmul_naive(dA.get(), dB.get(), dC.get(), M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> result(static_cast<std::size_t>(M) * N);
    CUDA_CHECK(cudaMemcpy(result.data(), dC.get(), dC.bytes(), cudaMemcpyDeviceToHost));
    return result;
}
