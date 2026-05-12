#pragma once

/*
 * reduce_shuffle.cuh
 *
 * Day3: Warp shuffle parallel reduction — 利用 warp 级别 shuffle 指令。
 * 两层归约：先 warp 内用 __shfl_down_sync，再跨 warp 用 shared memory。
 */

template <typename T>
T reduce_shuffle(const T* d_input, int n, int threads_per_block = 256);
