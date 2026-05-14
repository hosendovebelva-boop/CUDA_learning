#pragma once

#include <vector>

/*
 * Shared memory tiled transpose — 用 shared memory tile 重排访存。
 *
 * 核心思路：
 *   1. 从 global memory coalesced 读入 shared memory tile。
 *   2. __syncthreads()。
 *   3. 从 shared memory 读出（转置后的顺序），coalesced 写回 global memory。
 *
 * shared memory 充当了一个"访存模式转换器"：
 *   global 读连续 → shared memory → global 写连续。
 *
 * 注意：这个版本的 shared memory 声明为 tile[TILE_DIM][TILE_DIM]，
 * 写出时读取 tile[threadIdx.x][...] 会产生 bank conflict。
 * padded 版本用 tile[TILE_DIM][TILE_DIM+1] 解决这个问题。
 */

void launch_transpose_tiled(const float* d_in, float* d_out, int width, int height);

std::vector<float> transpose_tiled(const std::vector<float>& input, int width, int height);
