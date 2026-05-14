#pragma once

#include <vector>

/*
 * Padded tiled transpose — 在 shared memory tile 加 +1 padding 消除 bank conflict。
 *
 * 唯一区别：shared memory 声明从 tile[TILE_DIM][TILE_DIM]
 *            变成 tile[TILE_DIM][TILE_DIM + 1]。
 *
 * 为什么有效：
 *   原来：stride = 32，连续线程访问的 bank 间隔 = 32 % 32 = 0 → 同一个 bank。
 *   加 padding 后：stride = 33，bank 间隔 = 33 % 32 = 1 → 每个线程访问不同 bank。
 *   bank conflict 从 32-way 降为 0。
 */

void launch_transpose_padded(const float* d_in, float* d_out, int width, int height);

std::vector<float> transpose_padded(const std::vector<float>& input, int width, int height);
