# Week02 渐进式练习

## Day 1: Naive Reduce

### 练习 1.1: 理解 baseline
运行 `make test-naive`，观察所有测试是否通过。然后思考：
- 每个 block 中有 256 个线程，但只有线程 0 在工作。其他 255 个线程在做什么？
- 这种实现的 GPU 利用率大概是多少？

### 练习 1.2: atomicAdd 变体
修改 naive kernel，让每个线程用 `atomicAdd` 把自己的元素加到 `partial_sums[blockIdx.x]`。
- 这样做会比线程 0 循环更快吗？为什么？
- 提示：atomicAdd 在 global memory 上的争用会导致串行化。

### 练习 1.3: 增大每个线程的工作量
修改 kernel，让每个线程负责多个元素（例如 4 个），然后线程 0 累加所有线程的局部和。
- 这会改善性能吗？
- 提示：减少了 block 数量，但每个线程做更多工作。

---

## Day 2: Shared Memory Reduce

### 练习 2.1: 观察加速
运行 `make bench`，对比 naive 和 shared 的性能。
- 加速比是多少？
- 加速比随 n 增大如何变化？

### 练习 2.2: bank conflict 分析
当前的二分归约中，stride 从 `blockDim.x/2` 开始每轮减半。思考：
- 当 stride = 16 时，线程 0 访问 sdata[0] 和 sdata[16]。这两个地址在同一个 bank 吗？
- 如果改用从 stride = 1 开始每轮翻倍的方式（即相邻线程合作），会有 bank conflict 吗？

### 练习 2.3: 循环展开
在归约循环的最后几轮（stride ≤ 32 时），block 内只有一个 warp 在工作。
- 这时还需要 `__syncthreads()` 吗？
- 尝试用 `#pragma unroll` 或手动展开最后 5 轮，观察性能变化。

### 练习 2.4: 每线程多元素
修改 shared memory kernel，让每个线程在加载阶段读取 2 个或 4 个元素（先局部累加，再写入 shared memory）。
- 这减少了 kernel launch 的 block 数量。
- 观察对性能的影响。

---

## Day 3: Warp Shuffle Reduce

### 练习 3.1: 理解 shuffle 指令
在 `warp_reduce_sum` 中加入调试打印（仅对一个 warp），输出每轮 shuffle 后每个 lane 的值。
- 观察值如何逐步汇聚到 lane 0。
- 提示：用 `if (blockIdx.x == 0 && threadIdx.x < 32)` 限制输出。

### 练习 3.2: 性能对比
运行 `make bench`，对比三种实现。
- shuffle 比 shared memory 快多少？
- 随 n 增大，差距如何变化？
- 为什么对于非常大的 n，三种实现的差距可能缩小？

### 练习 3.3: 只用 shuffle（不用 shared memory）
尝试实现一个完全不用 shared memory 的版本：
- 每个 warp 的 lane 0 用 atomicAdd 加到 partial_sums[blockIdx.x]。
- 与当前的两层归约相比，性能如何？

### 练习 3.4: __shfl_xor_sync
将 `__shfl_down_sync` 替换为 `__shfl_xor_sync`（butterfly pattern）。
- 两者的区别是什么？
- 在哪些场景下 xor 模式更有优势？

---

## 综合练习

### 练习 C1: 支持任意类型
将三种实现扩展到支持 `double` 类型。
- 需要注意什么？（提示：`atomicAdd` 对 double 的支持取决于 GPU 架构）

### 练习 C2: 多级归约
当前实现只做一级归约（GPU partial sums + CPU 最终累加）。
- 实现两级 GPU 归约：第一次 kernel 得到 partial sums，第二次 kernel 归约 partial sums。
- 对于非常大的 n，这会比 CPU 最终累加更快吗？

### 练习 C3: 与 CUB 对比
使用 NVIDIA CUB 库的 `cub::DeviceReduce::Sum` 作为性能参考。
- 你的最优实现与 CUB 的差距是多少？
- CUB 做了哪些你没做的优化？

---

## Day 4: Enhanced Benchmark

### 练习 4.1: 解读 benchmark 输出
运行 `make bench`，观察输出表格：
- 对比三种 kernel 在 1K/1M/64M 下的有效带宽（BW(GB/s)）。
- 1K 下三种 kernel 的带宽差距大吗？为什么？
- 64M 下哪个 kernel 的带宽最接近 GPU 峰值？

### 练习 4.2: Min/Max 分析
观察每个 (size, kernel) 组合的 Min(ms) 和 Max(ms)：
- Max/Min 的比值大约是多少？这反映了什么？
- 第一次 timed run 通常比后续慢吗？如果是，为什么？（提示：考虑 GPU 频率调节和 cache 冷启动）
- 修改 warmup 次数（从 5 改为 0 和 20），观察 Min/Max 的变化。

### 练习 4.3: 带宽利用率计算
查找你的 GPU 的峰值内存带宽（可用 `nvidia-smi -q -d MEMORY` 或查阅规格表）。
- 计算 64M float 下 shuffle reduce 的带宽利用率：`effective_bw / peak_bw * 100%`
- 如果利用率低于 50%，分析可能的原因（partial sums 写回、CPU 端最终累加等）。

### 练习 4.4: 自定义 benchmark 规模
在 bench_reduce.cu 中添加额外的测试规模（例如 256、4K、256K、4M、16M）。
- 画出 N vs. effective bandwidth 的曲线。
- 观察带宽在什么 N 值开始饱和。
- 这个"饱和点"与 GPU 的 SM 数量有什么关系？

---

## Day 5: Nsight Compute Profiling

### 练习 5.1: 首次 profiling
运行 `make profile-naive`，观察 Nsight Compute 输出。
- 找到 `reduce_naive_kernel` 的 kernel time。
- 与 benchmark 中报告的时间对比——有差异吗？（提示：profiling 会引入额外开销）
- 记录 achieved occupancy 和 memory throughput。

### 练习 5.2: 对比三种 kernel 的 profiling
分别运行 `make profile-naive`、`make profile-shared`、`make profile-shuffle`。
- 在 `docs/profiling.md` 中填写各 kernel 的指标。
- 哪个 kernel 的 achieved occupancy 最高？为什么？
- 哪个 kernel 的 warp stall 最严重？主要 stall 原因是什么？

### 练习 5.3: Warp Stall 分析
在 Nsight Compute 中查看 Warp State Statistics：
- Naive kernel 的主要 stall 原因是什么？（预期：Long Scoreboard —— 等待 global memory）
- Shared kernel 呢？（预期：Wait —— `__syncthreads()` barrier）
- Shuffle kernel 呢？（预期：较少的 stall，可能是 Not Selected）
- 这些结果与你对各 kernel 实现的理解一致吗？

### 练习 5.4: Occupancy 瓶颈定位
在 Nsight Compute 的 Occupancy 面板中：
- 查看每个 kernel 的 theoretical vs. achieved occupancy。
- 确定限制 occupancy 的主要因素（寄存器、shared memory、还是 block 数）。
- 对于 shared memory kernel，尝试将 threads_per_block 从 256 改为 128，重新 profile。
  - Occupancy 变化了吗？性能变好还是变差？
