#pragma once

#include <vector>

/*
 * Naive CUDA matmul —— 每个线程计算 C 的一个元素。
 *
 *   C[M, N] = A[M, K] * B[K, N]，全部 row-major，FP32。
 *
 * 线程映射：
 *   row = blockIdx.y * blockDim.y + threadIdx.y
 *   col = blockIdx.x * blockDim.x + threadIdx.x
 *   一个线程负责 C[row][col]，沿 K 维做一个长度为 K 的点积。
 *
 * 为什么慢？
 *   - 计算 C[row][col] 需要读 A 的第 row 行（K 个元素）和 B 的第 col 列（K 个元素）。
 *   - A 的第 row 行被该行所有 N 个输出列重复读了 N 次。
 *   - B 的第 col 列被该列所有 M 个输出行重复读了 M 次。
 *   - 所有读取都直接打到 global memory，没有任何复用，算术强度极低 → memory-bound。
 */

void launch_matmul_naive(const float* dA, const float* dB, float* dC, int M, int N, int K);

std::vector<float> matmul_naive(const std::vector<float>& A, const std::vector<float>& B,
                                int M, int N, int K);
