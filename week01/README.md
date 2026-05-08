# CUDA01 - Week 1 CUDA + Agent Workflow

这个项目根据 `9.培养方案/01.阶段计划/Week 1 - CUDA + Agent workflow.md` 生成。

Week 1 的核心不是写一个孤立的 `.cu` 文件，而是建立一个最小但完整的 GPU 开发闭环：

1. 用 CMake 组织 CUDA 项目。
2. 用 `vector add` 验证 CUDA 执行模型。
3. 用 correctness test 证明结果正确。
4. 用 CUDA event benchmark 证明性能。
5. 用 `CLAUDE.md` 约束 Agent 辅助开发边界。

## 项目结构

```text
CUDA01/
├── CMakeLists.txt
├── CLAUDE.md
├── Makefile
├── README.md
├── include/
│   ├── cuda_check.cuh
│   └── device_buffer.cuh
├── src/
│   ├── vector_add.cu
│   └── vector_add.cuh
├── tests/
│   └── test_vector_add.cu
├── benchmarks/
│   └── bench_vector_add.cu
└── docs/
    ├── agent_workflow.md
    └── exercises.md
```

## 构建、测试、Benchmark

当前机器没有检测到 `nvcc`，并且 `nvidia-smi` 无法连接 NVIDIA 驱动。因此我已经生成项目文件，但本机暂时不能实际编译运行。

CUDA Toolkit 和驱动可用后，在本目录执行：

```bash
cmake -S . -B build
cmake --build build
./build/test_vector_add
./build/bench_vector_add
```

也可以使用 Makefile 包装命令：

```bash
make
make test
make bench
make clean
```

GTX 1660 SUPER 的 compute capability 是 7.5，所以 Makefile 默认使用 `CUDA_ARCH=75`。

如果你之后换了显卡，可以覆盖这个值，例如：

```bash
make CUDA_ARCH=86
```

## 今天先读哪些文件

建议按这个顺序读：

1. [CLAUDE.md](CLAUDE.md)：先看 Agent 可以做什么、不能做什么。
2. [include/cuda_check.cuh](include/cuda_check.cuh)：理解 CUDA 错误检查。
3. [include/device_buffer.cuh](include/device_buffer.cuh)：理解 RAII 管理 GPU 显存。
4. [src/vector_add.cuh](src/vector_add.cuh)：理解对外 API。
5. [src/vector_add.cu](src/vector_add.cu)：重点理解 kernel、grid/block、Host/Device 拷贝。
6. [tests/test_vector_add.cu](tests/test_vector_add.cu)：理解 correctness test。
7. [benchmarks/bench_vector_add.cu](benchmarks/bench_vector_add.cu)：理解 warm-up、repeat、CUDA event、有效带宽。

## 今天必须理解的 CUDA 概念

- `host code`：运行在 CPU 上，负责准备数据、申请显存、启动 kernel、取回结果。
- `device code`：运行在 GPU 上，执行并行计算。
- `__global__`：标记一个由 CPU 调用、在 GPU 上执行的 kernel。
- `<<<grid, block>>>`：CUDA kernel launch 配置。
- `blockIdx.x * blockDim.x + threadIdx.x`：把 GPU 线程映射到一维数组下标。
- `cudaMalloc` / `cudaFree`：申请和释放 GPU 显存。
- `cudaMemcpyHostToDevice`：CPU 内存复制到 GPU 显存。
- `cudaMemcpyDeviceToHost`：GPU 显存复制回 CPU 内存。
- `cudaDeviceSynchronize`：等待 GPU 完成，并暴露 kernel 运行错误。
- CUDA event：在 GPU 时间线上计时，适合测 kernel-only 时间。

## 验收标准

Week 1 第一阶段至少满足：

- 项目包含 `include/`、`src/`、`tests/`、`benchmarks/`。
- `vector_add` 能对 `[1, 2, 3] + [4, 5, 6]` 输出 `[5, 7, 9]`。
- correctness test 覆盖小规模、非 block 对齐长度和大规模输入。
- benchmark 输出 `N`、`Kernel(ms)`、`Bandwidth(GB/s)`、`Check`。
- `CLAUDE.md` 写明构建命令、测试命令、benchmark 命令和安全边界。
