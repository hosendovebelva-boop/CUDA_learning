# CUDA01 Exercises

这些练习按从易到难排列。建议每完成一步都重新编译、运行、观察输出。

## 练习 1：跑通项目结构

先确认你知道每个目录的职责：

- `include/`：通用工具，例如错误检查和 RAII 显存封装。
- `src/`：kernel 与 host 侧封装。
- `tests/`：正确性测试。
- `benchmarks/`：性能测试。

CUDA 环境可用后执行：

```bash
cmake -S . -B build
cmake --build build
./build/test_vector_add
```

目标：看到 `test_vector_add: PASS`。

## 练习 2：修改测试规模

打开 `tests/test_vector_add.cu`，找到：

```cpp
std::vector<float> a(1000);
std::vector<float> b(1000);
```

把 `1000` 改成 `1025`，重新运行测试。

重点理解：

- `1025` 不能被 `256` 整除。
- kernel 里 `idx < n` 为什么必须存在。
- 最后一个 block 里大多数线程没有真实数据可处理。

## 练习 3：修改 block 大小

打开 `src/vector_add.cuh`，观察：

```cpp
int threads_per_block = 256
```

然后在 `src/vector_add.cu` 里给 `launch_vector_add_kernel` 增加一行临时打印，观察不同 block size 对 `blocks` 数量的影响。

你要理解的是：

- `threads_per_block` 变大，每个 block 处理的数据更多。
- `blocks` 通常会变小。
- 总线程数通常是 `blocks * threads_per_block`，它不一定刚好等于 `n`。

## 练习 4：把向量加法改成线性组合

当前 kernel 是：

```cpp
c[i] = a[i] + b[i];
```

把它改成：

```cpp
c[i] = 2.0f * a[i] + 3.0f * b[i];
```

同时也要修改 CPU 端的 expected 逻辑，否则验证会失败。

在这个工程里，CPU 端期望值分布在两个地方：

- `tests/test_vector_add.cu`
- `benchmarks/bench_vector_add.cu`

这个练习的重点是理解：

- GPU 代码和 CPU 验证代码要保持同一个数学定义。
- 验证失败不一定是 CUDA 错，也可能是 CPU 端期望值没同步修改。

## 练习 5：故意制造一个错误

打开 `src/vector_add.cu`，把其中一次 `cudaMemcpy` 的方向临时改错，例如把：

```cpp
cudaMemcpyHostToDevice
```

改成：

```cpp
cudaMemcpyDeviceToHost
```

重新运行，观察 `CUDA_CHECK` 打印的错误信息。

做完后把代码改回来。

这个练习的重点是理解：

- CUDA 错误检查不是装饰，它会帮你快速定位问题。
- 学 CUDA 初期，错误检查比代码短更重要。

## 练习 6：观察 benchmark 输出

CUDA 环境可用后执行：

```bash
./build/bench_vector_add
```

输出应该类似：

```text
           N    Kernel(ms)     Bandwidth(GB/s)     Check
     1048576        0.XXXX              XXX.XX      PASS
```

重点理解：

- `Kernel(ms)` 是 kernel-only 时间，不包含 Host/Device 拷贝。
- `Bandwidth(GB/s)` 使用 `3 * n * sizeof(float) / time` 估算。
- `Check` 必须保留，防止测到“错误但很快”的结果。

## 练习 7：增加一个新 kernel

新增一个 `scaleKernel`：

```cpp
__global__ void scaleKernel(float* data, float factor, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        data[i] *= factor;
    }
}
```

在 `launch_vector_add_kernel` 之后调用它，把 `d_c` 的每个元素乘以 `0.5f`。

然后修改 CPU 端验证逻辑：

```cpp
expected = (a[i] + b[i]) * 0.5f;
```

这个练习的重点是理解：

- 一个 CUDA 程序可以连续启动多个 kernel。
- 后一个 kernel 可以直接处理前一个 kernel 写在 GPU 显存里的结果。
