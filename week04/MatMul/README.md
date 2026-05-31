# Week 4 — MatMul v0 (naive → tiled → register blocking → cuBLAS)

用矩阵乘法 `C[M,N] = A[M,K] · B[K,N]`（row-major, FP32）建立一套**性能分析框架**：
从 naive 一路走到 shared memory tiling、register blocking，并用 cuBLAS 做 baseline。
本周重点不是打赢 cuBLAS，而是**能解释每个版本为什么快或慢**。

## 学习目标

1. 能写 CPU reference matmul、naive CUDA matmul。
2. 能写 shared memory tiled matmul，理解数据复用。
3. 能写 register blocking toy，理解寄存器复用与寄存器压力的权衡。
4. 能用 cuBLAS 做 baseline，并解释差距来源。
5. 能用 TFLOPS + roofline thinking 判断 compute-bound / memory-bound。

## 文件阅读顺序

1. `include/cuda_check.cuh` — CUDA 错误检查宏。
2. `include/device_buffer.cuh` — GPU 显存 RAII 封装。
3. `include/test_utils.cuh` — CPU 参考实现 + 相对误差校验。
4. `src/matmul_naive.cu` — 每线程一个 C 元素，无复用。
5. `src/matmul_tiled.cu` — shared memory tile，数据复用。
6. `src/matmul_register.cu` — 在 tiling 之上加 register blocking（4×4 micro-tile）。
7. `src/matmul_cublas.cu` — cuBLAS SGEMM baseline，含 row/column-major 转换技巧。

## 四个版本对比

| 版本 | 每线程输出 | Global 复用 | Shared memory | 寄存器累加器 | 计算/访存比 |
|------|-----------|-------------|---------------|--------------|------------|
| naive | 1 个 C 元素 | 无 | 不用 | 1 | 低（memory-bound） |
| tiled | 1 个 C 元素 | tile 内复用 TILE 次 | `2·16·16·4`=2KB | 1 | 中 |
| register | 4×4=16 个 C 元素 | tile + 寄存器复用 | `2·8·64·4`=4KB | 16 | 高（趋向 compute-bound） |
| cuBLAS | — | 多层 tiling | 库内部 | — | 接近峰值 |

## Benchmark 结果（GTX 1660 SUPER, sm_75, 理论 FP32 峰值 5.03 TFLOPS）

1024³ 标准 shape 的 TFLOPS（完整数据见 `docs/benchmark.md`）：

| 版本 | TFLOPS | 相对 cuBLAS | 相对峰值 |
|------|-------:|-----------:|--------:|
| naive | 0.32 | 11% | 6% |
| tiled | 0.59 | 20% | 12% |
| register | 1.38 | 47% | 27% |
| cuBLAS | 2.92 | 100% | 58% |

排序符合预期：**cuBLAS > register > tiled > naive**。每一步优化都把瓶颈往后推一层。

## 构建和运行

```bash
make            # 配置 + 构建（默认 sm_75，可用 make CUDA_ARCH=86 覆盖）
make test       # 运行四个版本的正确性测试
make bench      # 运行 benchmark，打印 TFLOPS 表
make clean      # 清理
```

单独测试 / profiling：

```bash
make test-tiled
make profile-tiled   # 需要 Nsight Compute (ncu)，可能需要权限
make profile-bench-tiled   # 采集 1024³ benchmark kernel 的 Nsight 指标
```

## 面试要点（本周必答）

- **为什么 naive matmul 慢？** 每个线程算一个 `C[row][col]`，沿 K 维直接从 global memory
  读 A 的一行和 B 的一列。A 的每一行被同一行的 N 个输出列重复读 N 次，B 的每一列被 M 个
  输出行重复读 M 次。算术强度极低、带宽被浪费，是 memory-bound。

- **shared memory tile 存了什么？** 存 A 和 B 的一个小方块（`TILE×TILE`）。
  block 内 256 个线程共享这块 shared memory，从 global 读进来的每个元素被复用 `TILE` 次，
  global 访问量降为 1/TILE。shared memory 在这里是一个"高复用缓存"。

- **register blocking 是为了什么？** 让一个线程算多个输出（这里 4×4=16 个），
  累加器放寄存器。内层 k 循环里读 4 个 A、4 个 B（8 次 shared load）就能做 16 次乘加，
  计算/访存比从 ~1:2 提升到 2:1，shared memory 带宽不再是瓶颈，A/B 值在寄存器里被复用。

- **register 压力为什么可能反而变慢？** 累加器 + 临时寄存器占用很多寄存器，
  每线程寄存器越多，一个 SM 能同时驻留的 warp 越少 → occupancy 下降 →
  掩盖访存/指令延迟的能力变弱。复用收益和 occupancy 损失之间有一个平衡点。

- **为什么 Tensor Core 快？** 它是专门做小矩阵块 MMA（如 16×16×16）的硬件单元，
  一条指令完成一个矩阵块乘加，吞吐远高于标量 FP32 FMA。
  （本卡 GTX 1660 SUPER 无可用 Tensor Core，所以 cuBLAS 走 FP32 SGEMM。）

- **为什么打不赢 cuBLAS？** cuBLAS 用了多层 tiling（block/warp/thread）、
  double buffering、向量化访存、精细的指令调度和针对每个架构的手工/自动调优。
  我们的 toy 只做了单层 shared tiling + 一层 register tiling，差距是工程深度的差距，不是失败。

- **为什么 matmul 比 vector add / transpose 更 compute-bound？**
  matmul 的算术强度是 O(N)：搬 O(N²) 数据做 O(N³) 计算。一旦 tiling 把访存压下来，
  计算就成为主导，因此它能逼近 FP32 峰值；而 transpose/vector add 只有 O(1) 算术强度，
  永远是 memory-bound。

- **roofline thinking 怎么判断瓶颈？** 算出 kernel 的算术强度（FLOPs/Byte），
  与硬件的 ridge point（峰值算力 / 峰值带宽）比较：左侧 memory-bound，右侧 compute-bound。
  naive 因为复用差、实际算术强度低，落在 memory-bound 区；优化的目标就是把算术强度推过
  ridge point，让 kernel 受算力而非带宽限制。
