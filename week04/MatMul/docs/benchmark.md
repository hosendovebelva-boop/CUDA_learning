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
| naive    | 0.0178  | 0.0166  | 0.0203  | 0.24   | OK |
| tiled    | 0.0135  | 0.0125  | 0.0143  | 0.31   | OK |
| register | 0.0208  | 0.0205  | 0.0218  | 0.20   | OK |
| cublas   | 0.0145  | 0.0129  | 0.0163  | 0.29   | OK |

> 这么小的矩阵下，kernel launch + 调度开销远大于实际计算，TFLOPS 没有参考意义。
> register 版本反而最慢：64×64 的 block tile 对 128×128 来说几乎没有并行度（只有 4 个 block）。

### 256 × 256 × 256

| Kernel   | Avg(ms) | Min(ms) | Max(ms) | TFLOPS | Check |
|----------|--------:|--------:|--------:|-------:|:-----:|
| naive    | 0.1094  | 0.1085  | 0.1106  | 0.31   | OK |
| tiled    | 0.0722  | 0.0715  | 0.0736  | 0.46   | OK |
| register | 0.0530  | 0.0521  | 0.0532  | 0.63   | OK |
| cublas   | 0.0286  | 0.0268  | 0.0333  | 1.17   | OK |

### 1024 × 1024 × 1024（标准 benchmark）

| Kernel   | Avg(ms) | Min(ms) | Max(ms) | TFLOPS | 相对 cuBLAS | 相对峰值 |
|----------|--------:|--------:|--------:|-------:|-----------:|--------:|
| naive    | 6.6465  | 6.4996  | 6.7042  | 0.32   | 11% | 6%  |
| tiled    | 4.0165  | 4.0141  | 4.0189  | 0.53   | 18% | 11% |
| register | 1.5655  | 1.5564  | 1.5731  | 1.37   | 47% | 27% |
| cublas   | 0.7346  | 0.7325  | 0.7370  | 2.92   | 100% | 58% |

### 1024 × 4096 × 4096（LLM-like，M 小 N/K 大）

| Kernel   | Avg(ms)  | Min(ms)  | Max(ms)  | TFLOPS | Check |
|----------|---------:|---------:|---------:|-------:|:-----:|
| naive    | 81.6890  | 81.3301  | 82.1509  | 0.42   | OK |
| tiled    | 52.1617  | 51.9508  | 52.4798  | 0.66   | OK |
| register | 24.0456  | 23.9923  | 24.2092  | 1.43   | OK |
| cublas   | 12.0280  | 11.9828  | 12.0856  | 2.86   | OK |

### 4096 × 4096 × 4096（大规模，naive 太慢已跳过）

| Kernel   | Avg(ms)   | Min(ms)   | Max(ms)   | TFLOPS | Check |
|----------|----------:|----------:|----------:|-------:|:-----:|
| naive    | —         | —         | —         | —      | skip |
| tiled    | 208.3151  | 208.1862  | 208.4946  | 0.66   | OK |
| register | 95.1785   | 95.1726   | 95.1861   | 1.44   | OK |
| cublas   | 47.2954   | 46.8576   | 47.6195   | 2.91   | OK |

## 观察与解释

1. **排序稳定**：在所有有意义的 shape 上都是 `cuBLAS > register > tiled > naive`。
   每一层优化都把 TFLOPS 抬高一截：
   - naive → tiled：shared memory 把 global 访存量降为 1/TILE（≈ +65%）。
   - tiled → register：register blocking 把计算/访存比再翻一倍多（≈ ×2.6）。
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
