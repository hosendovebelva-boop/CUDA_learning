# RMSNorm Kickoff — `torch-triton-rmsnorm` 起步任务

本文件是下一个项目的起步说明：定义 PyTorch 参考实现、shape/dtype 测试矩阵，
以及拆解后的实现 TODO。目标是让 `torch-triton-rmsnorm` 一开工就有明确的正确性基准和任务边界。

## 1. RMSNorm 是什么

RMSNorm（Root Mean Square Layer Normalization）是 LLaMA 等 LLM 常用的归一化层，
比 LayerNorm 更省：**不减均值、无 bias**，只用均方根做缩放。

对最后一维（hidden dim，长度 `H`）：

```text
rms(x) = sqrt( mean(x_i^2) + eps )          # 在 H 维上求
y_i    = x_i / rms(x) * weight_i            # weight 是可学习的 per-channel 缩放
```

它是 row-wise reduction（每行一个归约）+ 逐元素缩放，
正好复用本周 reduction（Week02）和 Triton block 编程（本周 `triton_intro.md`）的知识。

## 2. PyTorch 参考实现（ground truth）

```python
import torch

def rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    x:      [..., H]  最后一维是 hidden dim
    weight: [H]       per-channel 缩放
    返回:    与 x 同 shape
    在 fp32 下做归约以保证数值稳定，再 cast 回原 dtype（与主流实现一致）。
    """
    orig_dtype = x.dtype
    x_fp32 = x.float()
    var = x_fp32.pow(2).mean(dim=-1, keepdim=True)      # [..., 1]
    x_norm = x_fp32 * torch.rsqrt(var + eps)
    return (x_norm.to(orig_dtype)) * weight
```

这份实现作为 Triton kernel 的对拍基准（正确性用相对误差比较，dtype 相关容差见下）。

## 3. Shape / dtype 测试矩阵

行数 `M`（= batch×seq 展平）和 hidden `H` 覆盖从 debug 到 LLM 常见尺寸：

| M (rows) | H (hidden) | 用途 | 说明 |
|---------:|-----------:|------|------|
| 4 | 8 | debug | 手算可验证 |
| 128 | 768 | 小模型 | BERT-base 量级 |
| 2048 | 4096 | LLM-like | LLaMA-7B hidden |
| 4096 | 4096 | 大 batch | 占满 SM |
| 1 | 8192 | 单行长向量 | 测单 block 内大归约 |
| 4096 | 333 | 非对齐 H | 测 mask 边界（H 不是 BLOCK 整数倍） |

dtype 矩阵与建议容差：

| dtype | 归约累加 | 相对容差 | 备注 |
|-------|----------|---------:|------|
| fp32 | fp32 | 1e-5 | 基准 |
| fp16 | fp32 | 1e-2 | 累加必须升 fp32，否则归约溢出/精度差 |
| bf16 | fp32 | 2e-2 | 同上，bf16 尾数更短，容差更松 |

**关键约定**：无论输入 dtype，平方和归约一律在 fp32 下做（与 `rmsnorm_ref` 一致），
只有最后乘 weight 再 cast 回原 dtype。这是对拍能过的前提。

## 4. 实现 TODO（按依赖排序）

1. **[ref]** 落地 `rmsnorm_ref` + 一个 `generate_inputs(M, H, dtype)`（固定种子）。
2. **[test harness]** 写对拍框架：对 shape/dtype 矩阵逐项跑，按 dtype 容差比较。
   先用 `torch` 的 naive 实现（甚至纯 PyTorch）跑通 harness，再换 Triton。
3. **[triton v0]** 一个 program 处理一行：
   - `pid = program_id(0)` → 第 pid 行；
   - `cols = arange(0, BLOCK_SIZE)`，`mask = cols < H`；
   - `x = tl.load(row_ptr + cols, mask=mask, other=0.0)`；
   - 在 program 内对 `x*x` 做归约得到 mean，`rsqrt(mean+eps)` 缩放，乘 weight，masked store。
   - 约束：`H <= BLOCK_SIZE`（单 block 装下一行）先跑通；H 更大再做分块归约。
4. **[boundary]** 用 `H=333`、`M=1` 等用例验证 mask 边界与单行长向量。
5. **[dtype]** 接 fp16 / bf16，确认 fp32 累加 + cast 回原 dtype 的对拍通过。
6. **[bench]** 测带宽（RMSNorm 是 memory-bound：读 x、读 weight、写 y）：
   `effective_bytes ≈ (2 * M*H + H) * sizeof(dtype)`，报告 GB/s，和 `torch` 内置对比。
7. **[tune]** 扫 `BLOCK_SIZE` / `num_warps`，记录对带宽的影响（呼应 `triton_intro.md`）。

## 5. 验收标准

- shape/dtype 矩阵全部对拍通过（按各自容差）。
- Triton v0 在 LLM-like shape（2048×4096）上带宽接近 `torch` 内置 RMSNorm 的同量级。
- README 能说明：为什么 RMSNorm 是 memory-bound、为什么归约要在 fp32 下做、
  `BLOCK_SIZE`/`num_warps` 如何影响带宽。

## 6. 与本周的衔接

- **归约**：复用 Week02 ParallelReduce 的 block 内归约思想（这里是 row-wise 归约）。
- **Triton 模型**：直接用本周 `triton_intro.md` 的 `program_id` / `mask` / `BLOCK_SIZE`。
- **roofline**：RMSNorm 算术强度低 → memory-bound，优化目标是打满带宽而非算力，
  与本周 matmul（compute-bound）形成对照，正好巩固 roofline thinking。
