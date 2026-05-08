#include "vector_add.cuh"

#include "cuda_check.cuh"
#include "device_buffer.cuh"

#include <cuda_runtime.h>

#include <stdexcept>
#include <vector>

/*
 * vector_add_kernel
 *
 * __global__ 表示这个函数是 CUDA kernel：
 *   - 由 CPU 侧代码发起调用。
 *   - 在 GPU 上执行。
 *   - 返回类型必须是 void。
 *
 * 每个线程负责一个数组元素：
 *
 *   idx = blockIdx.x * blockDim.x + threadIdx.x
 *
 * 这个公式把“第几个 block + block 内第几个 thread”转换成一维数组下标。
 */
__global__ void vector_add_kernel(const float* a, const float* b, float* c, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    /*
     * 线程总数通常会向上取整。
     *
     * 例如 n = 1000，threads_per_block = 256：
     *   blocks = 4
     *   总线程数 = 4 * 256 = 1024
     *
     * 多出来的 24 个线程没有合法元素要处理，所以必须用 idx < n 保护。
     */
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

void launch_vector_add_kernel(const float* d_a,
                              const float* d_b,
                              float* d_c,
                              int n,
                              int threads_per_block) {
    const int blocks = (n + threads_per_block - 1) / threads_per_block;

    vector_add_kernel<<<blocks, threads_per_block>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());
}

std::vector<float> vector_add(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("vector_add requires input vectors with the same size");
    }

    if (a.empty()) {
        return {};
    }

    const int n = static_cast<int>(a.size());
    std::vector<float> c(a.size(), 0.0f);

    /*
     * h_ 表示 host，即 CPU 内存。
     * d_ 表示 device，即 GPU 显存。
     *
     * a、b、c 是 host vector；d_a、d_b、d_c 是 GPU 显存上的副本。
     */
    DeviceBuffer<float> d_a(a.size());
    DeviceBuffer<float> d_b(b.size());
    DeviceBuffer<float> d_c(c.size());

    /*
     * cudaMemcpy 的第三个参数是字节数，不是元素个数。
     * 所以这里使用 d_a.bytes()，避免手写 a.size() * sizeof(float)。
     */
    CUDA_CHECK(cudaMemcpy(d_a.get(), a.data(), d_a.bytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b.get(), b.data(), d_b.bytes(), cudaMemcpyHostToDevice));

    /*
     * kernel launch 语法：
     *
     *   vector_add_kernel<<<blocks, threads_per_block>>>(...)
     *
     * 它看起来像函数调用，但实际是在 GPU 上启动一个 grid。
     */
    launch_vector_add_kernel(d_a.get(), d_b.get(), d_c.get(), n);

    /*
     * launch_vector_add_kernel 内部会检查 kernel launch 是否成功。
     * cudaDeviceSynchronize 等待 GPU 执行完成，并暴露运行期错误。
     */
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(c.data(), d_c.get(), d_c.bytes(), cudaMemcpyDeviceToHost));
    return c;
}
