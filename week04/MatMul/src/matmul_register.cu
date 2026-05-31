#include "matmul_register.cuh"
#include "cuda_check.cuh"
#include "device_buffer.cuh"

#include <cuda_runtime.h>

// Block tile：一个 block 算 C 的 64×64 子块；沿 K 每次处理 BK=8。
static constexpr int BM = 64;
static constexpr int BN = 64;
static constexpr int BK = 8;
// Thread tile：一个线程算 TM×TN = 4×4 个输出。
static constexpr int TM = 4;
static constexpr int TN = 4;
// 线程数 = (BM/TM) * (BN/TN) = 16 * 16 = 256。
static constexpr int THREADS = (BM / TM) * (BN / TN);

/*
 * register-blocked matmul kernel
 *
 * shared memory 布局：
 *   As[BK][BM]：A block-tile，转置存放（行=k，列=m），方便内层按 k 取一整列 A。
 *   Bs[BK][BN]：B block-tile（行=k，列=n）。
 *
 * 一轮 k-tile 的流程：
 *   1) 256 个线程协作把 As、Bs 从 global 载入 shared（各 512 个元素，每线程搬 2 个，越界补 0）。
 *   2) __syncthreads()
 *   3) 内层 for kk in [0,BK)：把 As[kk] 的 TM 个值、Bs[kk] 的 TN 个值取进寄存器，
 *      做 TM×TN 外积累加到 acc。
 *   4) __syncthreads()
 */
__global__ void matmul_register_kernel(const float* __restrict__ A,
                                       const float* __restrict__ B,
                                       float* __restrict__ C,
                                       int M, int N, int K) {
    __shared__ float As[BK][BM];
    __shared__ float Bs[BK][BN];

    int block_row = blockIdx.y * BM;  // 本 block 输出子块左上角的行
    int block_col = blockIdx.x * BN;  // 本 block 输出子块左上角的列

    int tx = threadIdx.x;             // 0..15
    int ty = threadIdx.y;             // 0..15
    int tid = ty * (BN / TN) + tx;    // 线性线程号 0..255

    // 本线程负责的 TM×TN micro-tile 在 block 子块内的起始偏移
    int row_in_block = ty * TM;       // 0,4,...,60
    int col_in_block = tx * TN;       // 0,4,...,60

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            acc[i][j] = 0.0f;

    float regA[TM];
    float regB[TN];

    int num_tiles = (K + BK - 1) / BK;
    for (int t = 0; t < num_tiles; ++t) {
        // ---- 载入 As[BK][BM]（512 个元素，每线程搬 2 个）----
        #pragma unroll
        for (int i = 0; i < (BK * BM) / THREADS; ++i) {
            int idx = tid + i * THREADS;   // 0..511
            int k = idx / BM;              // 0..BK-1
            int m = idx % BM;              // 0..BM-1
            int g_row = block_row + m;     // A 的全局行
            int g_col = t * BK + k;        // A 的全局列
            As[k][m] = (g_row < M && g_col < K) ? A[g_row * K + g_col] : 0.0f;
        }

        // ---- 载入 Bs[BK][BN]（512 个元素，每线程搬 2 个）----
        #pragma unroll
        for (int i = 0; i < (BK * BN) / THREADS; ++i) {
            int idx = tid + i * THREADS;   // 0..511
            int k = idx / BN;              // 0..BK-1
            int n = idx % BN;              // 0..BN-1
            int g_row = t * BK + k;        // B 的全局行
            int g_col = block_col + n;     // B 的全局列
            Bs[k][n] = (g_row < K && g_col < N) ? B[g_row * N + g_col] : 0.0f;
        }

        __syncthreads();

        // ---- 用寄存器复用做外积累加 ----
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) regA[i] = As[kk][row_in_block + i];
            #pragma unroll
            for (int j = 0; j < TN; ++j) regB[j] = Bs[kk][col_in_block + j];

            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] += regA[i] * regB[j];
        }

        __syncthreads();
    }

    // ---- 写回 C（逐元素边界保护）----
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int g_row = block_row + row_in_block + i;
        if (g_row >= M) continue;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int g_col = block_col + col_in_block + j;
            if (g_col < N) {
                C[g_row * N + g_col] = acc[i][j];
            }
        }
    }
}

void launch_matmul_register(const float* dA, const float* dB, float* dC, int M, int N, int K) {
    dim3 block(BN / TN, BM / TM);  // (16, 16)
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);

    matmul_register_kernel<<<grid, block>>>(dA, dB, dC, M, N, K);
    CUDA_CHECK(cudaGetLastError());
}

std::vector<float> matmul_register(const std::vector<float>& A, const std::vector<float>& B,
                                   int M, int N, int K) {
    DeviceBuffer<float> dA(static_cast<std::size_t>(M) * K);
    DeviceBuffer<float> dB(static_cast<std::size_t>(K) * N);
    DeviceBuffer<float> dC(static_cast<std::size_t>(M) * N);

    CUDA_CHECK(cudaMemcpy(dA.get(), A.data(), dA.bytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB.get(), B.data(), dB.bytes(), cudaMemcpyHostToDevice));

    launch_matmul_register(dA.get(), dB.get(), dC.get(), M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> result(static_cast<std::size_t>(M) * N);
    CUDA_CHECK(cudaMemcpy(result.data(), dC.get(), dC.bytes(), cudaMemcpyDeviceToHost));
    return result;
}
