# CUDA + Agent Workflow

这个文件用于 Week 1 的 Agent 辅助学习流程。目标不是让 Agent 替你学习，而是让 Agent 帮你缩短定位问题和整理知识的时间。

## 建议工作流

1. 先自己阅读 `CLAUDE.md`，明确 Agent 权限边界。
2. 再阅读 `src/vector_add.cu` 的注释。
3. 自己执行 `make test` 和 `make bench`。
3. 如果编译失败，把完整错误信息交给 Agent。
4. 如果运行结果不对，先描述你改了哪几行，再让 Agent 帮你定位。
5. 每完成一个练习，用自己的话写 3 到 5 句总结。

## 可以直接问 Agent 的问题

```text
请解释 CUDA01/src/vector_add.cu 里 blocks 的计算方式，举 n=1000、threads_per_block=256 的例子。
```

```text
我把 vector_add_kernel 改成线性组合后验证失败了，请帮我检查 GPU 计算和 tests/benchmarks 里的 CPU expected 是否一致。
```

```text
请根据当前 CUDA01 项目，增加一个 scaleKernel，并保持 tests 和 benchmarks 都能验证。
```

```text
请帮我把今天的 CUDA 学习内容总结成 Obsidian 笔记。
```

## 每日记录模板

```markdown
# CUDA Day 1

## 今天写了什么

- 

## 今天理解了什么

- 

## 今天遇到的问题

- 

## 明天要继续验证的问题

- 
```

## 注意

Agent 给出的解释要回到代码里验证。CUDA 学习最容易出现的问题是“概念听懂了，但代码里线程、block、内存方向没有真正对上”。
