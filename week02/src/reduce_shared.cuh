#pragma once

/*
 * reduce_shared.cuh
 *
 * Day2: Shared memory parallel reduction — block 内二分归约。
 * 利用 shared memory 在 block 内做树形归约，比 naive 快得多。
 */

template <typename T>
T reduce_shared(const T* d_input, int n, int threads_per_block = 256);
