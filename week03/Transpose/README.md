# Week 3 — Matrix Transpose + Memory Coalescing

用矩阵转置理解 memory coalescing、shared memory tile、bank conflict 和 padding。

## 学习目标

1. 理解 memory coalescing 对 CUDA 性能的影响。
2. 实现 naive transpose，观察 uncoalesced write 的性能代价。
3. 用 shared memory tile 重排访存模式，使 global memory 读写都 coalesced。
4. 理解 shared memory bank conflict，用 padding 消除它。

## 文件阅读顺序

建议按以下顺序阅读源码：

1. `include/cuda_check.cuh` — CUDA 错误检查宏。
2. `include/device_buffer.cuh` — GPU 显存 RAII 封装。
3. `src/transpose_copy.cu` — Copy kernel，理想带宽 baseline。
4. `src/transpose_naive.cu` — Naive transpose，coalesced read + uncoalesced write。
5. `src/transpose_tiled.cu` — Shared memory tiled transpose，解决 global memory coalescing，但引入 bank conflict。
6. `src/transpose_padded.cu` — Padded tiled transpose，用 +1 padding 消除 bank conflict。

## 四个版本的访存分析

| 版本 | Global Read | Global Write | Shared Memory | Bank Conflict |
|------|------------|-------------|---------------|---------------|
| copy | coalesced | coalesced | 不使用 | 无 |
| naive | coalesced | **uncoalesced** | 不使用 | 无 |
| tiled | coalesced | coalesced | 使用 | **有（32-way）** |
| padded | coalesced | coalesced | 使用 | **无** |

## Kernel 设计

所有 kernel 使用相同的 block/grid 配置：

- `TILE_DIM = 32`（tile 边长，等于 warp size）
- `BLOCK_ROWS = 8`（block y 方向线程数）
- Block: `(32, 8)` = 256 threads
- 每个线程处理 `TILE_DIM / BLOCK_ROWS = 4` 个元素

## 构建和运行

```bash
make            # 构建
make test       # 运行所有正确性测试
make bench      # 运行 benchmark
make clean      # 清理
```

单独测试或 profiling：

```bash
make test-naive
make profile-tiled
```

## 面试要点

- **Memory coalescing 为什么重要？** 一个 warp 的 32 个线程同时访存，如果地址连续可以合并为少数 memory transaction；如果地址分散，transaction 数量会大幅增加。
- **Naive transpose 的问题？** 读 coalesced 但写 uncoalesced，相邻线程写入的地址间隔 height，无法合并。
- **Shared memory 为什么能帮助？** 它充当访存模式转换器：先 coalesced 读入 shared memory，再用不同索引 coalesced 写回 global memory。
- **Bank conflict 是什么？** Shared memory 分为 32 个 bank，如果同一 warp 内多个线程访问同一个 bank，这些访问会串行化。
- **Padding 为什么有效？** 加 +1 padding 改变了行间距从 32 到 33，使得同一列的元素落在不同 bank 上（33 % 32 = 1）。
- **Transpose 是 memory-bound 还是 compute-bound？** Memory-bound，计算只有一次读和一次写，没有算术运算。
