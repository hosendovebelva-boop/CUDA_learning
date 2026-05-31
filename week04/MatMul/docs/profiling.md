# Profiling Report — MatMul

本文件记录 Nsight Compute 实测结果。Benchmark 的墙钟/TFLOPS 已在 `benchmark.md` 给出；
这里用 Nsight 指标解释**为什么**是这个排序，把结论建立在 metric 上而不是只看 TFLOPS。

## 环境

```
GPU:           NVIDIA GeForce GTX 1660 SUPER (Turing, sm_75)
理论 FP32 峰值: 5.03 TFLOPS
CUDA Toolkit:  13.2
Driver:        595.71.05
Nsight Compute: 2026.1.1
OS:            Ubuntu 22.04.5 LTS, Linux 6.8.0-111-generic
```

## 如何采集

先确认正确性与基准吞吐：

```bash
make test
make bench
```

对每个版本采集一份 Nsight Compute 报告（当前机器普通用户没有 performance counters 权限，
所以用 `sudo ncu` 临时采集；不需要持久修改系统配置）：

```bash
make profile-bench-naive
make profile-bench-tiled
make profile-bench-register
make profile-bench-cublas
```

这些目标只采集 1024×1024×1024 的一个正式 kernel launch。`bench_matmul --profile`
会先 warmup，再用 `cudaProfilerStart/Stop` 包住目标 kernel，避免 Nsight 把其它 shape 或
其它 kernel 混进报告。

如果需要改 shape，可覆盖 Makefile 变量：

```bash
make profile-bench-tiled PROFILE_M=2048 PROFILE_N=2048 PROFILE_K=2048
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
sudo ncu --query-metrics | grep -E "throughput|warps_active|registers_per_thread|stalled"
```

## 实测表格（1024 × 1024 × 1024）

| Kernel   | Duration | SM throughput % | Achieved occ % | DRAM tput % | Reg/thread | Shmem/block | 主要 stall reason |
|----------|---------:|----------------:|---------------:|------------:|-----------:|------------:|-------------------|
| naive    | 5.64 ms  | 61.53 | 99.12 | 15.26 | 52 | 0 B | LG memory queue：29.9 cycles / 67.8% |
| tiled    | 3.52 ms  | 73.91 | 99.26 | 24.41 | 39 | 2.05 KB | MIO/shared：15.4 cycles / 45.9% |
| register | 1.68 ms  | 26.61 | 92.43 | 9.81  | 64 | 4.10 KB | MIO/shared：17.8 cycles / 46.7% |
| cublas   | 780.61 us | 55.27 | 90.98 | 17.57 | 57 | 16.38 KB | MIO/shared：8.7 cycles / 47.4% |

说明：

- `SM throughput %` 对应 Nsight Compute 的 `Compute (SM) Throughput`，不是直接的 FP32
  TFLOPS 占峰值比例；FP32 roofline 比例分别约为 naive 8%、tiled 12%、register 26%、
  cuBLAS 55%。
- Nsight `--set full` 会多 pass 重放 kernel，表中 Duration 用于同一份 profile 内对比，
  最终性能判断仍以 `benchmark.md` 的 cuda event 计时为准。

## 实测 pattern

- **naive**：achieved occupancy 接近 100%，但每个 warp 平均 29.9 cycles 卡在 LG memory queue。
  问题不是没有足够 warp 驻留，而是 global load 太频繁、可发射 warp 太少，issue slot busy 只有
  17.93%。这验证了 naive 的低数据复用会把执行拖进 memory pipeline stall。
- **tiled**：耗时从 naive profile 的 5.64 ms 降到 3.52 ms。shared memory tiling 减少了重复
  global load，但主要 stall 转为 MIO/shared memory queue（15.4 cycles，占 45.9%），说明瓶颈
  从 DRAM 等待转移到 shared memory / 同步相关压力。
- **register**：耗时继续降到 1.68 ms，FP32 roofline 达到 26%，符合 benchmark 中约 1.4 TFLOPS
  的水平。代价是 reg/thread 上升到 64、occupancy 从 ~99% 降到 92.43%；Nsight 还提示 global
  load/store coalescing 不理想和 partial wave tail，这些是下一步优化点。
- **cuBLAS**：内部 kernel 是 `volta_sgemm_32x128_nn`，FP32 roofline 达到 55%，和 benchmark
  的 2.9 TFLOPS / 5.03 TFLOPS 基本一致。它也有 MIO stall，但每次 issue 间隔降到 18.3 cycles，
  明显低于 toy register 版本的 38.2 cycles。

## Roofline 判断

- ridge point = 峰值算力 / 峰值带宽 ≈ 5.03 TFLOPS / 336 GB/s ≈ **15 FLOP/Byte**。
- naive 的有效算术强度远低于 ridge point（复用差），落在 **memory-bound** 区。
- tiling + register blocking 把有效算术强度推高，逐步越过 ridge point，
  使 kernel 从 memory-bound 走向 **compute-bound**；cuBLAS 基本工作在 compute 屋顶下。
- 结论：matmul 的优化本质是**提升数据复用 → 抬高算术强度 → 把瓶颈从带宽换到算力**。

## 结论

- naive 的瓶颈是重复 global memory load 导致的 memory pipeline stall。occupancy 已经很高，
  再堆线程不能解决根因，必须提高数据复用。
- tiled 的改善来自 shared memory tile 复用 A/B 数据，减少重复 global load；新瓶颈变成
  shared memory / MIO queue 和同步开销。
- register blocking 的收益是用寄存器复用 A/B 值、减少 shared load 频率；代价是寄存器数升到
  64/thread，occupancy 下降到 92.43%，并暴露出 global coalescing 和 block wave tail 问题。
- cuBLAS 的差距来自更成熟的 block/warp/thread 多层 tiling、访存合并、指令调度和库级调参。
  在这张 GTX 1660 SUPER 上没有可用 Tensor Core，cuBLAS 仍能把 FP32 roofline 推到 55%。
