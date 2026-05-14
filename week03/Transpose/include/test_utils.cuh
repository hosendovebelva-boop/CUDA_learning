#pragma once

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

/*
 * test_utils.cuh
 *
 * 矩阵转置测试工具：
 *   generate_matrix(width, height)  - 生成随机测试矩阵（固定种子 42）。
 *   cpu_transpose(in, out, w, h)    - CPU 参考转置。
 *   check_matrix(gpu, cpu, n, name) - 逐元素比较 GPU 输出和 CPU 参考。
 */

inline std::vector<float> generate_matrix(int width, int height) {
    std::vector<float> data(static_cast<std::size_t>(width) * height);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (auto& v : data) {
        v = dist(rng);
    }
    return data;
}

inline void cpu_transpose(const float* in, float* out, int width, int height) {
    for (int r = 0; r < height; ++r) {
        for (int c = 0; c < width; ++c) {
            out[c * height + r] = in[r * width + c];
        }
    }
}

inline bool check_matrix(const float* gpu, const float* cpu, std::size_t n, const char* name) {
    for (std::size_t i = 0; i < n; ++i) {
        if (std::fabs(gpu[i] - cpu[i]) > 1e-5f) {
            std::printf("[FAIL] %s  index=%zu  gpu=%.6f  cpu=%.6f\n",
                        name, i,
                        static_cast<double>(gpu[i]),
                        static_cast<double>(cpu[i]));
            return false;
        }
    }
    std::printf("[PASS] %s\n", name);
    return true;
}
