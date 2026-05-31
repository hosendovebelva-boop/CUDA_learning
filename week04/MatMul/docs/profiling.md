# Profiling Report — MatMul

本文件是 Nsight Compute 分析模板。Benchmark 的墙钟/TFLOPS 已在 `benchmark.md` 给出；
这里用 Nsight 指标解释**为什么**是这个排序，把结论建立在 metric 上而不是只看 TFLOPS。

## 环境

```
GPU:           NVIDIA GeForce GTX 1660 SUPER (Turing, sm_75)
理论 FP32 峰值: 5.03 TFLOPS
CUDA Toolkit:  13.2
Driver:
OS:
```

## 如何采集

先确认正确性与基准吞吐：

```bash
make test
make bench
```

对每个版本采集一份 Nsight Compute 报告（`ncu` 可能需要 sudo 或
`--target-processes all`，且需要把 profiling 权限打开）：

```bash
make profile-naive       # 等价于 ncu --set full ./build/test_matmul_naive
make profile-tiled
make profile-register
make profile-cublas
```

如果只想要某个 shape，可单独跑 benchmark 二进制并指定 kernel 过滤：

```bash
ncu --set full -k matmul_tiled_kernel ./build/bench_matmul
```

要记录的核心指标：

```text
sm__throughput.avg.pct_of_peak_sustained_elapsed          # SM 利用率
sm__warps_active.avg.pct_of_peak_sustained_active         # achieved occupancy
dram__throughput.avg.pct_of_peak_sustained_elapsed        # memory throughput
l1tex__t_bytes.sum                                        # L1/shared 访存量
launch__registers_per_thread                              # 每线程寄存器数
launch__shared_mem_per_block_static                       # 每 block shared memory
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct   # 访存依赖 stall
smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct      # MIO/shared 节流 stall
```

指标名在不同 Nsight/GPU 版本可能略有差异，查询用：

```bash
ncu --query-metrics | grep -E "throughput|warps_active|registers_per_thread|stalled"
```

## 待填表格（1024 × 1024 × 1024）

| Kernel   | SM util % | Achieved occ % | DRAM tput % | Reg/thread | Shmem/block | 主要 stall reason |
|----------|----------:|---------------:|------------:|-----------:|------------:|-------------------|
| naive    |           |                |             |            | 0           |                   |
| tiled    |           |                |             |            | 2048 B      |                   |
| register |           |                |             |            | 4096 B      |                   |
| cublas   |           |                |             |            |             |                   |

## 预期 pattern（用 metric 验证下列假设）

- **naive**：DRAM throughput 高但 SM utilization 低，主要 stall 是 `long_scoreboard`
  （等 global memory load）。算术强度低 → memory-bound。
- **tiled**：DRAM throughput 显著下降（global 访存量降为 1/TILE），SM utilization 上升；
  stall 从 global 依赖部分转移到 shared memory 访问（`mio_throttle`）和 `__syncthreads` 等待。
- **register**：每线程寄存器数明显上升（acc[4][4] 等），shared load 次数下降，
  SM utilization 进一步上升。注意观察 achieved occupancy 是否因寄存器压力而下降 ——
  这正是 register blocking 的代价。
- **cublas**：SM utilization 接近饱和，stall 被多层 tiling + double buffering 充分掩盖，
  最接近 roofline 的 compute 上限。

## Roofline 判断

- ridge point = 峰值算力 / 峰值带宽 ≈ 5.03 TFLOPS / 336 GB/s ≈ **15 FLOP/Byte**。
- naive 的有效算术强度远低于 ridge point（复用差），落在 **memory-bound** 区。
- tiling + register blocking 把有效算术强度推高，逐步越过 ridge point，
  使 kernel 从 memory-bound 走向 **compute-bound**；cuBLAS 基本工作在 compute 屋顶下。
- 结论：matmul 的优化本质是**提升数据复用 → 抬高算术强度 → 把瓶颈从带宽换到算力**。

## 结论（采集数据后补全）

- naive 的瓶颈：（用 `long_scoreboard` stall % 和 DRAM throughput 佐证）
- tiled 相对 naive 的改善来源：（用 DRAM 访存量下降佐证）
- register 的收益与代价：（用 reg/thread ↑、shared load ↓、occupancy 变化佐证）
- 与 cuBLAS 的差距来源：（用 SM utilization 和 stall 结构对比佐证）
