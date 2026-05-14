#include "transpose_padded.cuh"
#include "cuda_check.cuh"
#include "device_buffer.cuh"

#include <cuda_runtime.h>

static constexpr int TILE_DIM = 32;
static constexpr int BLOCK_ROWS = 8;

/*
 * padded tiled transpose kernel
 *
 * 和 tiled 版本完全一样，唯一区别是 shared memory 的声明：
 *   tile[TILE_DIM][TILE_DIM + 1]    ← 多了一列 padding
 *
 * padding 改变了 shared memory 中相邻行之间的地址间隔：
 *   原来：每行 32 个 float = 128 bytes → 行间隔 = 32 banks → 同一列全在同一个 bank。
 *   现在：每行 33 个 float = 132 bytes → 行间隔 = 33 banks → 33 % 32 = 1 → 错开一个 bank。
 *
 * 所以写阶段读取 tile[threadIdx.x][threadIdx.y + j] 时，
 * 连续 threadIdx.x 访问 tile[0][c], tile[1][c], ..., tile[31][c]，
 * 每次访问的 bank 都不同 → 无 bank conflict。
 */

__global__ void transpose_padded_kernel(const float* in, float* out, int width, int height) {
    __shared__ float tile[TILE_DIM][TILE_DIM + 1];  // +1 padding

    // 读阶段：coalesced global read → shared memory
    int x_in = blockIdx.x * TILE_DIM + threadIdx.x;
    int y_in = blockIdx.y * TILE_DIM + threadIdx.y;

    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x_in < width && (y_in + j) < height) {
            tile[threadIdx.y + j][threadIdx.x] = in[(y_in + j) * width + x_in];
        }
    }

    __syncthreads();

    // 写阶段：shared memory → coalesced global write
    int x_out = blockIdx.y * TILE_DIM + threadIdx.x;
    int y_out = blockIdx.x * TILE_DIM + threadIdx.y;

    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x_out < height && (y_out + j) < width) {
            out[(y_out + j) * height + x_out] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

void launch_transpose_padded(const float* d_in, float* d_out, int width, int height) {
    dim3 block(TILE_DIM, BLOCK_ROWS);
    dim3 grid((width + TILE_DIM - 1) / TILE_DIM,
              (height + TILE_DIM - 1) / TILE_DIM);

    transpose_padded_kernel<<<grid, block>>>(d_in, d_out, width, height);
    CUDA_CHECK(cudaGetLastError());
}

std::vector<float> transpose_padded(const std::vector<float>& input, int width, int height) {
    std::size_t n = static_cast<std::size_t>(width) * height;

    DeviceBuffer<float> d_in(n);
    DeviceBuffer<float> d_out(n);

    CUDA_CHECK(cudaMemcpy(d_in.get(), input.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    launch_transpose_padded(d_in.get(), d_out.get(), width, height);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> result(n);
    CUDA_CHECK(cudaMemcpy(result.data(), d_out.get(), n * sizeof(float), cudaMemcpyDeviceToHost));
    return result;
}
