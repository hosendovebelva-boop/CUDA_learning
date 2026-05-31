#pragma once

#include <vector>

/*
 * cuBLAS baseline —— 工业级库的 SGEMM，作为性能上限参考。
 *
 * 注意 row-major / column-major 陷阱（本周第一大坑）：
 *   我们的 A/B/C 都是 row-major，而 cuBLAS 的接口是 column-major 约定。
 *   一个 row-major 的 M×K 矩阵，按 column-major 解读时就是它的转置 (K×M)。
 *   利用 Cᵀ = (A·B)ᵀ = Bᵀ·Aᵀ，可以不做任何显式转置，
 *   直接让 cuBLAS 计算出我们想要的 row-major C（详见 .cu 里的注释）。
 *
 * 在 GTX 1660 SUPER（Turing，无可用 Tensor Core）上，cuBLAS 走的是高度优化的
 * FP32 SGEMM；我们的 kernel 追不上它，差距来自多层 tiling、指令调度、库级工程优化，
 * 这是"为什么打不赢 cuBLAS"的具体答案，而不是失败。
 */

void launch_matmul_cublas(const float* dA, const float* dB, float* dC, int M, int N, int K);

std::vector<float> matmul_cublas(const std::vector<float>& A, const std::vector<float>& B,
                                 int M, int N, int K);
