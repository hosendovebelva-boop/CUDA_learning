# Week02 Nsight Compute Profiling Template

使用 Nsight Compute (ncu) 对三种 reduce kernel 进行性能分析。
每个 kernel 变体（3 kernels × {float, int}）各一节，记录关键指标和分析结论。

## 使用方法

```bash
# 运行 Nsight Compute profiling
make profile-naive
make profile-shared
make profile-shuffle

# 或手动指定参数
ncu --set full ./build/test_reduce_naive
ncu --set full --target-processes all -o report_naive ./build/test_reduce_naive
```

---

## Kernel: reduce_naive_kernel<float>

- **Shape**: gridDim=..., blockDim=256
- **GPU**: (e.g. T4 / A100 / RTX 3090)
- **CUDA**: (toolkit version)
- **N**: 64M (67108864)

### Timing
- Kernel time: ... ms
- Effective bandwidth: ... GB/s
- Peak memory bandwidth: ... GB/s
- Bandwidth utilization: ...%

### Nsight Key Metrics
| Metric | Value |
|--------|-------|
| Memory Throughput | |
| Achieved Occupancy | |
| Warp Stall Reasons (top 3) | |
| Registers per Thread | |
| Shared Memory per Block | |
| L1/L2 Hit Rate | |

### Analysis
- **Bottleneck**: (e.g. compute-bound / memory-bound / latency-bound)
- **Next optimization**: (what to try next)

---

## Kernel: reduce_naive_kernel<int>

- **Shape**: gridDim=..., blockDim=256
- **GPU**: (e.g. T4 / A100 / RTX 3090)
- **CUDA**: (toolkit version)
- **N**: 64M (67108864)

### Timing
- Kernel time: ... ms
- Effective bandwidth: ... GB/s
- Peak memory bandwidth: ... GB/s
- Bandwidth utilization: ...%

### Nsight Key Metrics
| Metric | Value |
|--------|-------|
| Memory Throughput | |
| Achieved Occupancy | |
| Warp Stall Reasons (top 3) | |
| Registers per Thread | |
| Shared Memory per Block | |
| L1/L2 Hit Rate | |

### Analysis
- **Bottleneck**: (e.g. compute-bound / memory-bound / latency-bound)
- **Next optimization**: (what to try next)

---

## Kernel: reduce_shared_kernel<float>

- **Shape**: gridDim=..., blockDim=256
- **GPU**: (e.g. T4 / A100 / RTX 3090)
- **CUDA**: (toolkit version)
- **N**: 64M (67108864)

### Timing
- Kernel time: ... ms
- Effective bandwidth: ... GB/s
- Peak memory bandwidth: ... GB/s
- Bandwidth utilization: ...%

### Nsight Key Metrics
| Metric | Value |
|--------|-------|
| Memory Throughput | |
| Achieved Occupancy | |
| Warp Stall Reasons (top 3) | |
| Registers per Thread | |
| Shared Memory per Block | |
| L1/L2 Hit Rate | |

### Analysis
- **Bottleneck**: (e.g. compute-bound / memory-bound / latency-bound)
- **Next optimization**: (what to try next)

---

## Kernel: reduce_shared_kernel<int>

- **Shape**: gridDim=..., blockDim=256
- **GPU**: (e.g. T4 / A100 / RTX 3090)
- **CUDA**: (toolkit version)
- **N**: 64M (67108864)

### Timing
- Kernel time: ... ms
- Effective bandwidth: ... GB/s
- Peak memory bandwidth: ... GB/s
- Bandwidth utilization: ...%

### Nsight Key Metrics
| Metric | Value |
|--------|-------|
| Memory Throughput | |
| Achieved Occupancy | |
| Warp Stall Reasons (top 3) | |
| Registers per Thread | |
| Shared Memory per Block | |
| L1/L2 Hit Rate | |

### Analysis
- **Bottleneck**: (e.g. compute-bound / memory-bound / latency-bound)
- **Next optimization**: (what to try next)

---

## Kernel: reduce_shuffle_kernel<float>

- **Shape**: gridDim=..., blockDim=256
- **GPU**: (e.g. T4 / A100 / RTX 3090)
- **CUDA**: (toolkit version)
- **N**: 64M (67108864)

### Timing
- Kernel time: ... ms
- Effective bandwidth: ... GB/s
- Peak memory bandwidth: ... GB/s
- Bandwidth utilization: ...%

### Nsight Key Metrics
| Metric | Value |
|--------|-------|
| Memory Throughput | |
| Achieved Occupancy | |
| Warp Stall Reasons (top 3) | |
| Registers per Thread | |
| Shared Memory per Block | |
| L1/L2 Hit Rate | |

### Analysis
- **Bottleneck**: (e.g. compute-bound / memory-bound / latency-bound)
- **Next optimization**: (what to try next)

---

## Kernel: reduce_shuffle_kernel<int>

- **Shape**: gridDim=..., blockDim=256
- **GPU**: (e.g. T4 / A100 / RTX 3090)
- **CUDA**: (toolkit version)
- **N**: 64M (67108864)

### Timing
- Kernel time: ... ms
- Effective bandwidth: ... GB/s
- Peak memory bandwidth: ... GB/s
- Bandwidth utilization: ...%

### Nsight Key Metrics
| Metric | Value |
|--------|-------|
| Memory Throughput | |
| Achieved Occupancy | |
| Warp Stall Reasons (top 3) | |
| Registers per Thread | |
| Shared Memory per Block | |
| L1/L2 Hit Rate | |

### Analysis
- **Bottleneck**: (e.g. compute-bound / memory-bound / latency-bound)
- **Next optimization**: (what to try next)

---

## Cross-Kernel Comparison

| Kernel | Type | Kernel Time (ms) | Eff. BW (GB/s) | BW Util (%) | Occupancy |
|--------|------|-------------------|-----------------|-------------|-----------|
| Naive | float | | | | |
| Naive | int | | | | |
| Shared | float | | | | |
| Shared | int | | | | |
| Shuffle | float | | | | |
| Shuffle | int | | | | |

## Key Takeaways

1. (Which kernel is memory-bound vs. latency-bound?)
2. (How does occupancy differ across kernels?)
3. (What are the dominant warp stall reasons for each?)
4. (What is the next optimization to try?)

## Nsight Compute Cheat Sheet

```bash
# Full profiling (all metrics)
ncu --set full ./build/test_reduce_naive

# Save report to file
ncu --set full -o report_name ./build/test_reduce_naive

# Profile specific kernel by name
ncu --kernel-name reduce_naive_kernel --set full ./build/test_reduce_naive

# Memory throughput only
ncu --metrics l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum.per_second ./build/test_reduce_naive

# Occupancy metrics
ncu --metrics sm__warps_active.avg.pct_of_peak_sustained_active ./build/test_reduce_naive

# Open saved report in GUI
ncu-ui report_name.ncu-rep
```
