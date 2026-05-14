#pragma once

#include <vector>

/*
 * Copy kernel — 不做转置，只拷贝矩阵。
 * 用来测量 global memory 的理想带宽 baseline。
 * 所有后续 transpose 版本都和它对比。
 */

void launch_copy_kernel(const float* d_in, float* d_out, int width, int height);

std::vector<float> copy_matrix(const std::vector<float>& input, int width, int height);
