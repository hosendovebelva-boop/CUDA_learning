#pragma once

#include <vector>

/*
 * Host 侧 API。
 *
 * 调用者只需要传入 CPU 端 std::vector<float>。
 * 函数内部负责：
 *   1. 申请 GPU 显存。
 *   2. Host to Device 拷贝。
 *   3. 启动 vector_add_kernel。
 *   4. Device to Host 拷回结果。
 *
 * 这样 tests/ 和 benchmarks/ 可以复用同一份实现。
 */
std::vector<float> vector_add(const std::vector<float>& a, const std::vector<float>& b);

/*
 * 低一层的 kernel launch 封装。
 *
 * benchmarks/ 需要测 kernel-only 时间，所以它会提前准备好 device memory，
 * 然后在 CUDA event 计时区间内重复调用这个 launch 函数。
 *
 * 参数必须是 device pointer，不能传 std::vector::data() 这样的 host pointer。
 */
void launch_vector_add_kernel(const float* d_a,
                              const float* d_b,
                              float* d_c,
                              int n,
                              int threads_per_block = 256);
