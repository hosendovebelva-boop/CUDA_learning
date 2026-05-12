#pragma once

/*
 * reduce_naive.cuh
 *
 * Day1: Naive parallel reduction — 每个 block 内只有线程 0 循环累加。
 * 目的：建立 baseline，体会没有 block 内并行归约的低效。
 */

template <typename T>
T reduce_naive(const T* d_input, int n, int threads_per_block = 256);
