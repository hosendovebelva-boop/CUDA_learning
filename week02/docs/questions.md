# Week02 必答问题

## Day 2: Shared Memory Reduce

### Q1: 为什么 block 内可以用 shared memory？

**答：** Shared memory 是每个 SM（Streaming Multiprocessor）上的 on-chip SRAM。一个 block 的所有线程被调度到同一个 SM 上执行，因此它们可以共享这块 SRAM。不同 block 可能运行在不同 SM 上，所以 shared memory 只在 block 内可见。

关键特性：
- 延迟约 20-30 cycles（vs global memory 的 400-800 cycles）
- 容量有限（通常 48KB-96KB per SM）
- 生命周期与 block 相同：block 结束后 shared memory 被回收

### Q2: 为什么每轮归约需要 `__syncthreads()`？

**答：** 二分归约是分轮进行的。在第 k 轮中，线程 i 需要读取 `sdata[i + stride]` 的值，而这个值可能是另一个线程在第 k-1 轮写入的。如果不同步：

- 线程 A 可能还在执行第 k-1 轮的写入
- 线程 B 已经进入第 k 轮，读到了过期数据

`__syncthreads()` 是 block 级别的 barrier：确保 block 内所有线程都执行到同一点后才继续。这保证了每轮归约开始时，所有上一轮的写入都已完成。

注意：`__syncthreads()` 只能同步同一 block 内的线程，不能跨 block 同步。

### Q3: 为什么 shared memory 不等于一定更快？

**答：** 几种情况下 shared memory 可能不会带来明显加速：

1. **数据量太小**：如果 block 内只有几个元素，归约循环本身很短，shared memory 的优势被 kernel launch overhead 掩盖。
2. **bank conflict**：shared memory 被分成 32 个 bank。如果多个线程同时访问同一 bank 的不同地址，会产生 bank conflict，导致串行化。
3. **占用率（occupancy）下降**：shared memory 是 SM 级别的共享资源。如果每个 block 用太多 shared memory，SM 上能同时运行的 block 数量减少，降低了硬件利用率。
4. **global memory 已经足够**：如果数据访问模式是 coalesced（合并访问），且只读一次，global memory 的 L1/L2 cache 可能已经足够快。

---

## Day 3: Warp Shuffle Reduce

### Q1: Warp 内线程为什么可以用 shuffle 交换数据？

**答：** Warp 是 GPU 的基本调度单位，由 32 个线程组成。这 32 个线程以 lockstep（锁步）方式执行同一条指令。因为它们天然同步，硬件可以直接在线程的寄存器之间交换数据，无需经过任何中间存储。

`__shfl_down_sync(mask, val, offset)` 的含义：
- `mask`：参与 shuffle 的线程掩码（0xffffffff = 全部 32 个）
- `val`：当前线程的值
- `offset`：从 lane + offset 的线程获取值
- 返回值：lane + offset 线程的 val（如果 lane + offset >= 32，返回自己的 val）

### Q2: Shuffle reduce 和 shared memory reduce 的差别是什么？

**答：**

| 维度 | Shared Memory Reduce | Shuffle Reduce |
|------|---------------------|----------------|
| 存储介质 | on-chip SRAM（shared memory） | 寄存器（register file） |
| 延迟 | ~20-30 cycles | ~1 cycle |
| 同步方式 | 需要 `__syncthreads()` | warp 内天然同步 |
| 作用范围 | 整个 block（最大 1024 线程） | 单个 warp（32 线程） |
| bank conflict | 可能存在 | 不存在 |
| 资源占用 | 消耗 SM 的 shared memory 预算 | 不额外消耗 shared memory |

实际实现中，shuffle reduce 通常用于 warp 内归约，再用少量 shared memory 做跨 warp 的最后一步。两者是互补关系。

### Q3: 哪些场景 shuffle 更合适？

**答：**

1. **小规模归约**（≤ 32 个值）：一个 warp 就能完成，完全不需要 shared memory。
2. **频繁的 warp 内通信**：比如 prefix sum（scan）的 warp 级实现。
3. **需要最低延迟**：shuffle 的寄存器到寄存器通信是最快的线程间数据交换方式。
4. **shared memory 紧张**：当 kernel 已经大量使用 shared memory 做其他用途时，shuffle 可以避免进一步消耗 shared memory 预算。
5. **broadcast 场景**：`__shfl_sync` 可以高效地将一个 lane 的值广播给 warp 内所有线程。
