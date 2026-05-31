#pragma once

#include <vector>

/*
 * Shared memory tiled matmul —— 一个 block 计算 C 的一个 TILE×TILE 子块。
 *
 * 核心思想：数据复用（data reuse）。
 *   naive 版本里 A 的一行、B 的一列会被反复从 global memory 读取。
 *   tiled 版本把 A、B 的一个小 tile 先搬进 shared memory，
 *   block 内 256 个线程共享这块 shared memory，
 *   每个从 global 读进来的元素被复用 TILE 次 → 算术强度提升 TILE 倍。
 *
 * 流程（沿 K 维分块循环）：
 *   for each k-tile:
 *     1. 协作把 A 的 tile 和 B 的 tile 载入 shared memory（越界补 0）
 *     2. __syncthreads()
 *     3. 用 shared memory 里的数据累加部分积
 *     4. __syncthreads()（保证下一轮覆盖前所有线程都用完了当前 tile）
 *
 * shared memory 用量：2 * TILE * TILE * sizeof(float)。
 *   TILE=16 → 2*16*16*4 = 2 KB / block，远小于硬件上限，occupancy 不受限。
 */

void launch_matmul_tiled(const float* dA, const float* dB, float* dC, int M, int N, int K);

std::vector<float> matmul_tiled(const std::vector<float>& A, const std::vector<float>& B,
                                int M, int N, int K);
