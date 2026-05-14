#pragma once

#include <vector>

/*
 * Naive transpose — 直接在 global memory 上转置。
 *
 * 访存分析：
 *   读 in[(y+j) * width + x]：连续 threadIdx.x → 连续地址 → coalesced read。
 *   写 out[x * height + (y+j)]：连续 threadIdx.x → 间隔 height → uncoalesced write。
 *
 * 这就是为什么 naive transpose 比 copy 慢很多。
 */

void launch_transpose_naive(const float* d_in, float* d_out, int width, int height);

std::vector<float> transpose_naive(const std::vector<float>& input, int width, int height);
