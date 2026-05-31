#pragma once

#include <vector>

/*
 * Register blocking toy —— 在 shared memory tiling 之上再加一层 register tiling。
 *
 * tiled 版本里一个线程只算 C 的一个元素；这里一个线程算一个 TM×TN 的小块（4×4 = 16 个元素），
 * 累加器 acc[TM][TN] 全部放在寄存器里。
 *
 * 为什么要 register blocking？
 *   shared memory 虽然比 global 快，但每次 As[k][m]、Bs[k][n] 仍是一次 shared load。
 *   如果一个线程算 4×4 个输出，在内层 k 循环里：
 *     - 读 TM=4 个 A 值、TN=4 个 B 值（共 8 次 shared load）
 *     - 做 TM*TN=16 次乘加
 *   计算/访存比从 1:2（tiled）提升到 16:8 = 2:1，shared memory 带宽不再是瓶颈，
 *   A/B 的值在寄存器里被复用，真正逼近 compute-bound。
 *
 * 代价：寄存器压力。
 *   acc[4][4] + regA[4] + regB[4] = 24 个寄存器只是累加器，加上索引/地址寄存器更多。
 *   每个线程占的寄存器越多，一个 SM 能同时驻留的 warp 越少 → occupancy 下降。
 *   寄存器复用（更快）和 occupancy（更能掩盖延迟）之间需要权衡，这就是调参的核心张力。
 *
 * 这是入门级 toy：固定 BM=BN=64, BK=8, TM=TN=4，带完整边界保护，
 * 对 16×16×16 这种小 shape 和非对齐 shape 都能算对，但不追求极致性能。
 */

void launch_matmul_register(const float* dA, const float* dB, float* dC, int M, int N, int K);

std::vector<float> matmul_register(const std::vector<float>& A, const std::vector<float>& B,
                                   int M, int N, int K);
