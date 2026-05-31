#pragma once

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

/*
 * test_utils.cuh
 *
 * MatMul 测试工具：
 *   generate_matrix(rows, cols)         - 生成随机矩阵（固定种子 42，row-major）。
 *   cpu_matmul(A, B, C, M, N, K)        - CPU 参考矩阵乘法 C[M,N] = A[M,K] * B[K,N]。
 *   check_matrix(gpu, cpu, n, name)     - 用相对误差比较 GPU 输出和参考结果。
 *
 * 关于容差（tolerance）：
 *   transpose 只是搬运数据，逐元素严格相等（1e-5）即可。
 *   但 matmul 在 K 维上做了 K 次浮点累加，FP32 的舍入误差会随 K 增长累积。
 *   K=1024 时绝对误差很容易超过 1e-5，用严格阈值会 false-fail。
 *   所以这里改用 *相对误差*：|gpu - ref| / (|ref| + eps) < rel_tol。
 *   GPU 和 CPU 累加顺序不同，结果本来就不会逐位相等，相对误差才是正确的判据。
 */

inline std::vector<float> generate_matrix(int rows, int cols) {
    std::vector<float> data(static_cast<std::size_t>(rows) * cols);
    std::mt19937 rng(42);
    // 用较小的取值范围，降低大 K 累加时的数值膨胀，便于相对误差判定。
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : data) {
        v = dist(rng);
    }
    return data;
}

/*
 * CPU 参考实现：朴素三重循环。
 *   A: [M, K] row-major
 *   B: [K, N] row-major
 *   C: [M, N] row-major，C[m][n] = sum_k A[m][k] * B[k][n]
 *
 * 注意：M=N=K=4096 时这个函数会非常慢（~1.3e11 次乘加），
 * 只用于中小 shape 的正确性验证；大 shape 在 benchmark 里用 cuBLAS 结果做参考。
 */
inline void cpu_matmul(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;  // 用 double 累加，让 CPU 参考尽量准确
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(A[m * K + k]) * static_cast<double>(B[k * N + n]);
            }
            C[m * N + n] = static_cast<float>(acc);
        }
    }
}

inline bool check_matrix(const float* gpu, const float* ref, std::size_t n,
                         const char* name, float rel_tol = 2e-2f) {
    for (std::size_t i = 0; i < n; ++i) {
        float diff = std::fabs(gpu[i] - ref[i]);
        float denom = std::fabs(ref[i]) + 1e-4f;
        if (diff / denom > rel_tol) {
            std::printf("[FAIL] %s  index=%zu  gpu=%.6f  ref=%.6f  rel=%.4f\n",
                        name, i,
                        static_cast<double>(gpu[i]),
                        static_cast<double>(ref[i]),
                        static_cast<double>(diff / denom));
            return false;
        }
    }
    std::printf("[PASS] %s\n", name);
    return true;
}
