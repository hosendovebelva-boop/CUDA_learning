#include "transpose_copy.cuh"
#include "cuda_check.cuh"
#include "device_buffer.cuh"

#include <cuda_runtime.h>

/*
 * TILE_DIM = 32：一个 tile 的边长，也是 warp size。
 * BLOCK_ROWS = 8：block 的 y 方向线程数。
 *
 * 每个 block 处理一个 32×32 的 tile。
 * block 维度 = (32, 8) = 256 threads。
 * 每个线程处理 TILE_DIM / BLOCK_ROWS = 4 个元素（y 方向循环）。
 *
 * 这个 copy kernel 的读和写都是 coalesced 的，
 * 因为相邻线程（连续 threadIdx.x）访问的是连续内存地址。
 */

static constexpr int TILE_DIM = 32;
static constexpr int BLOCK_ROWS = 8;

__global__ void copy_kernel(const float* in, float* out, int width, int height) {
    int x = blockIdx.x * TILE_DIM + threadIdx.x;
    int y = blockIdx.y * TILE_DIM + threadIdx.y;

    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS) {
        if (x < width && (y + j) < height) {
            out[(y + j) * width + x] = in[(y + j) * width + x];
        }
    }
}

void launch_copy_kernel(const float* d_in, float* d_out, int width, int height) {
    dim3 block(TILE_DIM, BLOCK_ROWS);
    dim3 grid((width + TILE_DIM - 1) / TILE_DIM,
              (height + TILE_DIM - 1) / TILE_DIM);

    copy_kernel<<<grid, block>>>(d_in, d_out, width, height);
    CUDA_CHECK(cudaGetLastError());
}

std::vector<float> copy_matrix(const std::vector<float>& input, int width, int height) {
    std::size_t n = static_cast<std::size_t>(width) * height;

    DeviceBuffer<float> d_in(n);
    DeviceBuffer<float> d_out(n);

    CUDA_CHECK(cudaMemcpy(d_in.get(), input.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    launch_copy_kernel(d_in.get(), d_out.get(), width, height);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> result(n);
    CUDA_CHECK(cudaMemcpy(result.data(), d_out.get(), n * sizeof(float), cudaMemcpyDeviceToHost));
    return result;
}
