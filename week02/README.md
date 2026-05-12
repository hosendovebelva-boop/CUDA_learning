# Week02 — Parallel Reduction

通过三种 parallel reduction（求和）实现，学习 GPU 归约技术：从 naive 到 shared memory 到 warp shuffle。

## 学习目标

1. **Day 1 — Naive Reduce**: 建立 baseline，理解没有 block 内并行归约的低效
2. **Day 2 — Shared Memory Reduce**: 学习 shared memory 和 block 内树形归约
3. **Day 3 — Warp Shuffle Reduce**: 学习 warp 级别 shuffle 指令，最高效的线程间通信
4. **Day 4 — Enhanced Benchmark**: 完善 benchmark，学习有效带宽、per-run 统计（avg/min/max）
5. **Day 5 — Nsight Compute Profiling**: 使用 Nsight Compute 分析 kernel 性能瓶颈

## 核心概念

### GPU 内存层级

```
Register (per thread)     ~1 cycle      最快，只有当前线程可见
    ↓
Shared Memory (per block) ~20-30 cycles  block 内所有线程共享
    ↓
L1/L2 Cache (per SM/GPU)  ~30-200 cycles 硬件管理
    ↓
Global Memory (DRAM)      ~400-800 cycles 所有线程可见，最慢
```

### 三种归约策略

| 策略 | 并行度 | 存储 | 同步 |
|------|--------|------|------|
| Naive | 无（线程 0 循环） | Global memory | 无 |
| Shared Memory | Block 内二分 | Shared memory | `__syncthreads()` |
| Warp Shuffle | Warp 内 + 跨 warp | Register + Shared | 天然同步 + `__syncthreads()` |

## 构建与运行

```bash
# 构建全部
make build

# 运行全部测试
make test

# 运行单个测试
make test-naive
make test-shared
make test-shuffle

# 运行性能对比（含 avg/min/max/bandwidth）
make bench

# Nsight Compute profiling
make profile-naive
make profile-shared
make profile-shuffle

# 清理
make clean

# 指定 GPU 架构（默认 sm_75）
make build CUDA_ARCH=86
```

## 项目结构

```
ParallelReduce/
├── include/
│   ├── cuda_check.cuh      # CUDA 错误检查宏（复用 Week01）
│   ├── device_buffer.cuh    # RAII 设备内存封装（复用 Week01）
│   └── test_utils.cuh       # 输入生成 + CPU reference + 验证
├── src/
│   ├── reduce_naive.cuh/cu  # Day1: naive reduce
│   ├── reduce_shared.cuh/cu # Day2: shared memory reduce
│   └── reduce_shuffle.cuh/cu# Day3: warp shuffle reduce
├── tests/                   # 每天的正确性测试
├── benchmarks/              # 统一性能对比（含有效带宽统计）
└── docs/                    # 问答 + 练习 + profiling 模板
```

## 进一步学习

- [NVIDIA Parallel Reduction Whitepaper](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf)
- [CUB Library — DeviceReduce](https://nvlabs.github.io/cub/structcub_1_1_device_reduce.html)
- `docs/questions.md` — 必答问题与参考答案
- `docs/exercises.md` — 渐进式练习
- `docs/profiling.md` — Nsight Compute profiling 记录模板
