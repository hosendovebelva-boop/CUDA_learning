# Benchmark — MatMul v0

## 环境

```
GPU:                NVIDIA GeForce GTX 1660 SUPER (Turing, sm_75)
SMs / FP32 cores:   22 / 1408
Boost clock:        1.785 GHz
理论 FP32 峰值:      5.03 TFLOPS   (= 2 × 1408 × 1.785e9)
Shared mem / block: 49152 bytes
CUDA Toolkit:       13.2
```

指标定义：

```text
FLOPs  = 2 * M * N * K
TFLOPS = FLOPs / time_seconds / 1e12
```

正确性（Check）列：每个 kernel 的输出与 cuBLAS 结果按相对误差 `2e-2` 比较，`OK` 表示通过。

复现命令：

```bash
make bench
```

## 结果（实测，warmup/repeat 见每个 shape）

### 128 × 128 × 128（小规模，启动开销主导，仅供参考）

| Kernel   | Avg(ms) | Min(ms) | Max(ms) | TFLOPS | Check |
|----------|--------:|--------:|--------:|-------:|:-----:|
| naive    | 0.0178  | 0.0168  | 0.0184  | 0.24   | OK |
| tiled    | 0.0137  | 0.0126  | 0.0143  | 0.31   | OK |
| register | 0.0209  | 0.0205  | 0.0219  | 0.20   | OK |
| cublas   | 0.0142  | 0.0124  | 0.0164  | 0.29   | OK |

> 这么小的矩阵下，kernel launch + 调度开销远大于实际计算，TFLOPS 没有参考意义。
> register 版本反而最慢：64×64 的 block tile 对 128×128 来说几乎没有并行度（只有 4 个 block）。

### 256 × 256 × 256

| Kernel   | Avg(ms) | Min(ms) | Max(ms) | TFLOPS | Check |
|----------|--------:|--------:|--------:|-------:|:-----:|
| naive    | 0.1097  | 0.1086  | 0.1106  | 0.31   | OK |
| tiled    | 0.0721  | 0.0717  | 0.0733  | 0.47   | OK |
| register | 0.0532  | 0.0527  | 0.0532  | 0.63   | OK |
| cublas   | 0.0284  | 0.0267  | 0.0321  | 1.18   | OK |

### 1024 × 1024 × 1024（标准 benchmark）

| Kernel   | Avg(ms) | Min(ms) | Max(ms) | TFLOPS | 相对 cuBLAS | 相对峰值 |
|----------|--------:|--------:|--------:|-------:|-----------:|--------:|
| naive    | 6.6449  | 6.4924  | 6.6929  | 0.32   | 11% | 6%  |
| tiled    | 3.6260  | 3.2930  | 4.0193  | 0.59   | 20% | 12% |
| register | 1.5572  | 1.5544  | 1.5617  | 1.38   | 47% | 27% |
| cublas   | 0.7345  | 0.7329  | 0.7373  | 2.92   | 100% | 58% |

### 1024 × 4096 × 4096（LLM-like，M 小 N/K 大）

| Kernel   | Avg(ms)  | Min(ms)  | Max(ms)  | TFLOPS | Check |
|----------|---------:|---------:|---------:|-------:|:-----:|
| naive    | 81.8768  | 81.6763  | 82.2874  | 0.42   | OK |
| tiled    | 51.9963  | 51.8004  | 52.4598  | 0.66   | OK |
| register | 24.0414  | 23.9940  | 24.1655  | 1.43   | OK |
| cublas   | 12.0112  | 11.9988  | 12.0579  | 2.86   | OK |

### 4096 × 4096 × 4096（大规模，naive 太慢已跳过）

| Kernel   | Avg(ms)   | Min(ms)   | Max(ms)   | TFLOPS | Check |
|----------|----------:|----------:|----------:|-------:|:-----:|
| naive    | —         | —         | —         | —      | skip |
| tiled    | 207.8860  | 207.5223  | 208.1812  | 0.66   | OK |
| register | 95.1724   | 95.1568   | 95.1855   | 1.44   | OK |
| cublas   | 47.2809   | 46.8556   | 47.5695   | 2.91   | OK |

## 观察与解释

1. **排序稳定**：在所有有意义的 shape 上都是 `cuBLAS > register > tiled > naive`。
   每一层优化都把 TFLOPS 抬高一截：
   - naive → tiled：shared memory 把 global 访存量降为 1/TILE（≈ +84%）。
   - tiled → register：register blocking 把计算/访存比再翻一倍多（≈ ×2.3）。
   - register → cuBLAS：剩下约 2× 的差距来自多层 tiling、double buffering、
     向量化访存、指令调度等库级工程优化。

2. **cuBLAS ≈ 2.9 TFLOPS，约为理论峰值的 58%**。FP32 SGEMM 受寄存器/共享内存容量和
   访存调度限制，58% 已经是这张卡上很高的利用率。我们的 register toy 到 ~1.4 TFLOPS
   （峰值 27%），作为单层 register tiling 的入门版本，差距合理。

3. **shape 越大越能体现稳态吞吐**：128³ 上 launch 开销主导、结论失真；
   从 1024³ 起各版本进入稳态，TFLOPS 趋于一致（register 在 1.37→1.44 之间稳定）。

4. **下一步优化方向**（见 `docs/profiling.md` 用 Nsight 验证）：
   增大 register tile / 做 warp-tiling、shared memory double buffering、
   向量化 `float4` 访存；要逼近 cuBLAS 还需 Tensor Core（本卡不支持）或 CUTLASS。
