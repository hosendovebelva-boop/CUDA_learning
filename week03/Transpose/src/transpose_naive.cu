#include "transpose_naive.cuh"
#include "cuda_check.cuh"
#include "device_buffer.cuh"

#include <cuda_runtime.h>

static constexpr int TILE_DIM = 32;
static constexpr int BLOCK_ROWS = 8;

/*
 * naive transpose kernel
 *
 * 输入矩阵：height 行 × width 列，行优先存储。
 * 输出矩阵：width 行 × height 列，行优先存储。
 *
 * out[x * height + (y+j)] = in[(y+j) * width + x]
 *
 * 读是 coalesced 的：相邻线程的 x 连续，读取连续地址。
 * 写是 uncoalesced 的：相邻线程的 x 连续，但写入地址间隔 height。
 * 这导致 memory transaction 数量远超理想值。
 */

__global__ void transpose_naive_kernel(const float* in, float* out, int width, int height) {
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < width && (y + j) < height) {
            out[x * height + (y + j)] = in[(y + j) * width + x];
        }
    }
}

void launch_transpose_naive(const float* d_in, float* d_out, int width, int height) {
    dim3 block(TILE_DIM, BLOCK_ROWS);
    dim3 grid((width + TILE_DIM - 1) / TILE_DIM,
              (height + TILE_DIM - 1) / TILE_DIM);

    transpose_naive_kernel<<<grid, block>>>(d_in, d_out, width, height);
    CUDA_CHECK(cudaGetLastError());
}

std::vector<float> transpose_naive(const std::vector<float>& input, int width, int height) {
    std::size_t n = static_cast<std::size_t>(width) * height;

    DeviceBuffer<float> d_in(n);
    DeviceBuffer<float> d_out(n);

    CUDA_CHECK(cudaMemcpy(d_in.get(), input.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    launch_transpose_naive(d_in.get(), d_out.get(), width, height);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> result(n);
    CUDA_CHECK(cudaMemcpy(result.data(), d_out.get(), n * sizeof(float), cudaMemcpyDeviceToHost));
    return result;
}
