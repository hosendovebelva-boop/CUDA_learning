#include "transpose_tiled.cuh"
#include "cuda_check.cuh"
#include "device_buffer.cuh"

#include <cuda_runtime.h>

static constexpr int TILE_DIM = 32;
static constexpr int BLOCK_ROWS = 8;

/*
 * shared memory tiled transpose kernel
 *
 * 每个 block 处理输入矩阵的一个 32×32 tile。
 *
 * 读阶段（global → shared）：
 *   x_in = blockIdx.x * TILE_DIM + threadIdx.x   （输入列）
 *   y_in = blockIdx.y * TILE_DIM + threadIdx.y    （输入行）
 *   tile[threadIdx.y + j][threadIdx.x] = in[y_in * width + x_in]
 *   连续 threadIdx.x → 连续内存 → coalesced read ✓
 *
 * 写阶段（shared → global）：
 *   x_out = blockIdx.y * TILE_DIM + threadIdx.x   （输出列）
 *   y_out = blockIdx.x * TILE_DIM + threadIdx.y    （输出行）
 *   out[y_out * height + x_out] = tile[threadIdx.x][threadIdx.y + j]
 *   连续 threadIdx.x → 连续内存 → coalesced write ✓
 *
 * 注意 blockIdx 在写阶段做了交换：输入 tile (bx, by) 映射到输出 tile (by, bx)。
 *
 * Bank conflict 分析：
 *   写阶段读取 tile[threadIdx.x][threadIdx.y + j]。
 *   shared memory 有 32 个 bank，每 4 bytes 一个 bank。
 *   tile 的行宽 = TILE_DIM = 32，stride = 32。
 *   连续 threadIdx.x 访问 tile[0][c], tile[1][c], ..., tile[31][c]。
 *   地址间隔 = 32 * 4 = 128 bytes，对应 bank 间隔 = 32 → 全部落在同一个 bank。
 *   这就是 32-way bank conflict。
 */

__global__ void transpose_tiled_kernel(const float* in, float* out, int width, int height) {
    __shared__ float tile[TILE_DIM][TILE_DIM];

    // 读阶段：从 global memory coalesced 读入 shared memory
    int x_in = blockIdx.x * TILE_DIM + threadIdx.x;
    int y_in = blockIdx.y * TILE_DIM + threadIdx.y;

    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x_in < width && (y_in + j) < height) {
            tile[threadIdx.y + j][threadIdx.x] = in[(y_in + j) * width + x_in];
        }
    }

    __syncthreads();

    // 写阶段：从 shared memory 读出，coalesced 写回 global memory
    // 注意 blockIdx 交换：输入的列方向变成输出的行方向
    int x_out = blockIdx.y * TILE_DIM + threadIdx.x;
    int y_out = blockIdx.x * TILE_DIM + threadIdx.y;

    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x_out < height && (y_out + j) < width) {
            out[(y_out + j) * height + x_out] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

void launch_transpose_tiled(const float* d_in, float* d_out, int width, int height) {
    dim3 block(TILE_DIM, BLOCK_ROWS);
    dim3 grid((width + TILE_DIM - 1) / TILE_DIM,
              (height + TILE_DIM - 1) / TILE_DIM);

    transpose_tiled_kernel<<<grid, block>>>(d_in, d_out, width, height);
    CUDA_CHECK(cudaGetLastError());
}

std::vector<float> transpose_tiled(const std::vector<float>& input, int width, int height) {
    std::size_t n = static_cast<std::size_t>(width) * height;

    DeviceBuffer<float> d_in(n);
    DeviceBuffer<float> d_out(n);

    CUDA_CHECK(cudaMemcpy(d_in.get(), input.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    launch_transpose_tiled(d_in.get(), d_out.get(), width, height);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> result(n);
    CUDA_CHECK(cudaMemcpy(result.data(), d_out.get(), n * sizeof(float), cudaMemcpyDeviceToHost));
    return result;
}
