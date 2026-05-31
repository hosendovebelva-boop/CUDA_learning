# Triton 入门 — program id / mask load-store / BLOCK_SIZE

本周对 Triton 只做**最小心智模型**的建立，不做 matmul autotune。目标是能解释：
一个 Triton program 对应哪块 tile、mask 怎么处理非整除边界、`BLOCK_SIZE` / `num_warps`
为什么影响性能。下面用一个最小的 vector-add kernel 作为载体。

## CUDA 与 Triton 的心智模型对照

| 概念 | CUDA | Triton |
|------|------|--------|
| 并行单位 | thread（标量） | program（处理一个 tile/向量块） |
| 索引 | `blockIdx`, `threadIdx` | `tl.program_id(axis)` |
| 一个并行单位处理的数据 | 1 个元素（典型） | `BLOCK_SIZE` 个元素 |
| 边界处理 | `if (i < n)` 守卫 | `mask = offsets < n` 传给 load/store |
| 访存 | 手写 `arr[i]`，自己保证 coalescing | `tl.load(ptr + offsets, mask=...)`，编译器负责向量化/合并 |
| block/warp 配置 | `<<<grid, block>>>` | `grid` + `num_warps`（编译期 meta 参数） |

关键差异：**CUDA 是 per-thread 标量编程，Triton 是 per-program 的 block 级（tile）编程**。
在 Triton 里你写的是"这个 program 负责的一整块怎么算"，warp 内的标量分解交给编译器。

## 最小 Triton kernel（带注释，示意，未在本机运行）

```python
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # 1) program id：当前 program 在第几个 block。
    #    一维 grid 下，pid ∈ [0, ceil(n/BLOCK_SIZE))。
    #    对应 CUDA 的 blockIdx.x。
    pid = tl.program_id(axis=0)

    # 2) 这个 program 负责的 tile = [pid*BLOCK_SIZE, pid*BLOCK_SIZE + BLOCK_SIZE)
    #    offsets 是一个长度为 BLOCK_SIZE 的向量（不是标量！）。
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # 3) mask：最后一个 tile 可能越过 n_elements 边界。
    #    mask 是逐元素的布尔向量，越界的 lane 不参与 load/store。
    mask = offsets < n_elements

    # 4) masked load：越界位置不读内存（可选填默认值），避免越界访问。
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    out = x + y

    # 5) masked store：同理，越界位置不写回。
    tl.store(out_ptr + offsets, out, mask=mask)


def add(x, y):
    out = torch.empty_like(x)
    n = x.numel()
    # grid 是 program 的数量；lambda 接收 meta 参数（含 BLOCK_SIZE）。
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    add_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
```

## 三个必答问题

### 1. 一个 Triton program 对应哪块 tile？

一维情形：`pid = tl.program_id(0)`，该 program 负责
`offsets = pid*BLOCK_SIZE + arange(0, BLOCK_SIZE)` 这 `BLOCK_SIZE` 个连续元素。
矩阵情形会用 `pid_m = tl.program_id(0)`、`pid_n = tl.program_id(1)`（或一维 pid 拆成二维），
每个 program 负责输出的一个 `BLOCK_M × BLOCK_N` 子块 —— 这和我们 CUDA tiled matmul 里
"一个 block 算一个 C tile"是同一个思想，只是粒度从 thread 变成了 program。

### 2. mask 怎么处理非整除边界？

当 `n_elements` 不是 `BLOCK_SIZE` 整数倍时，最后一个 program 的 `offsets` 会超出数组。
`mask = offsets < n_elements` 是一个逐 lane 的布尔向量，传给 `tl.load/tl.store` 后，
越界的 lane**不访问内存**（load 可指定 `other=` 默认值）。
这等价于我们 CUDA kernel 里的 `if (row < M && col < N)` 守卫和 tiled 版本"越界补 0"的载入，
只是 Triton 把它表达成了向量化的 mask，而不是标量 if。

### 3. 为什么 `BLOCK_SIZE` / `num_warps` 影响性能？

- **`BLOCK_SIZE`**：决定一个 program 处理多少数据 = tile 大小。
  太小 → program 太多、每个工作量小，launch/调度开销占比高、访存不够 coalesced；
  太大 → 寄存器/共享内存占用上升，occupancy 下降，可能装不下。
  这与 CUDA 里 tile 大小、每线程工作量的权衡完全对应。
- **`num_warps`**：决定一个 program 用多少 warp 来执行这个 tile。
  warp 多 → 并行度高、更能掩盖访存延迟，但每 warp 分到的寄存器变少；
  warp 少 → 每 warp 资源多但延迟掩盖能力弱。
  它是 Triton 把 tile 映射到硬件 warp 的旋钮，作用类似 CUDA 里调 block 维度 / occupancy。

`BLOCK_SIZE` 和 `num_warps` 都是编译期 meta 参数，Triton 的 autotune 会在它们组成的
搜索空间里挑最优组合 —— 本周只需理解它们的作用，autotune 留到后续 matmul 专题。

## 与本周 CUDA 工作的衔接

我们在 CUDA 里手写的 tiling / 边界守卫 / occupancy 权衡，在 Triton 里分别对应
`program_id` 选 tile、`mask` 处理边界、`BLOCK_SIZE`/`num_warps` 调资源。
理解了 CUDA 版本，Triton 的执行模型就只是把"手动 thread 编程"抽象成了"tile 级编程"。
下一个项目 `torch-triton-rmsnorm` 会用上这套模型（见 `rmsnorm_kickoff.md`）。
