# Week 5 — Serving Benchmark Harness

> 第五周从 CUDA toy kernel 切到 **LLM serving**。目标不是“把 vLLM 跑起来”，而是构建一个
> **配置驱动、可复现** 的 serving benchmark harness：设计五类负载，运行 benchmark，保存原始数据，
> 解释 TTFT / TPOT / ITL / TPS / RPS / p95 latency / KV cache / cost 的变化。
>
> 主线：`负载设计 -> 运行 benchmark -> 保存原始数据 -> 解释指标变化 -> 写可复现报告`

本项目 wrap 官方 `vllm bench serve` / `vllm bench throughput`（复用其可信的指标计算），
覆盖 **vLLM 和 SGLang** 两个引擎；harness 自身只做配置→命令→保存原始 JSON→聚合，**不自己算指标、不改数据**。

## 学习目标（plan 的 7 个问题）

1. 什么是可信 serving benchmark？固定模型、版本、GPU、prompt/output 分布、request rate、max concurrency、warmup。
2. TTFT / TPOT / ITL / TPS / RPS 分别看什么？→ `docs/serving_metrics.md`
3. request rate 和 max concurrency 的区别？→ `docs/serving_metrics.md` §5
4. 为什么平均 TPS 不够？补 p50/p95/p99、failed、tail latency。
5. 为什么真实负载不是固定 prompt？prompt/output 分布、shared prefix、long context。
6. benchmark 结果怎样复现？`configs/*.yaml` + 原始 JSON/CSV + `reproduce.sh` + 环境记录。
7. Agent 在这里做什么？生成脚本/表格，但**不改 benchmark 数据，也不替你下性能结论**。

## 目录结构

```
ServingBench/
├── configs/                # 配置驱动：base + 5 个场景（只写差异）
│   ├── benchmark_config.yaml   # 基准模板（0.5B / fp16，适配 6 GB Turing）
│   ├── low_latency.yaml  high_throughput.yaml  long_context.yaml
│   └── shared_prefix.yaml  batching_compare.yaml
├── harness/                # 轻量 Python，wrap vllm bench
│   ├── config.py           # YAML -> dataclass + 合并 + to_vllm_args（映射唯一来源）
│   ├── datasets.py         # 生成 shared-prefix / long-context 自定义 JSONL
│   ├── run_benchmark.py    # config -> vllm bench serve 命令 -> 跑 -> 存原始 JSON
│   └── summarize.py        # 原始 JSON -> benchmark_results.csv + Markdown 表
├── scripts/                # 启动引擎（仅此处区分 vLLM / SGLang）
│   ├── serve_vllm.sh  serve_sglang.sh
├── reproduce.sh            # 端到端：启动->健康检查->benchmark->聚合->关闭
├── results/                # 原始 JSON（results/raw/）+ 聚合 CSV
├── docs/                   # serving_metrics / workload_design / benchmark_report
├── Makefile  requirements.txt  .gitignore
```

## 阅读顺序

1. `docs/serving_metrics.md` — 指标定义和必须能解释的现象。
2. `docs/workload_design.md` — 五类场景 + config→flag 映射 + static vs continuous。
3. `configs/benchmark_config.yaml` — 基准配置。
4. `harness/config.py` → `run_benchmark.py` → `summarize.py` — harness 数据流。
5. `docs/benchmark_report.md` — 报告模板（最后填）。

## 快速开始

```bash
# 0) 装 harness 轻量依赖（vLLM/SGLang 另装，见 requirements.txt）
make setup

# 1) 离线自检（无需 GPU / vLLM）：把每个 config 解析成 vllm bench serve 命令
make check
python -m harness.run_benchmark --config configs/low_latency.yaml --dry-run

# 2) 生成共享前缀 / 长上下文数据集（可选）
make datasets

# 3) 真机：端到端跑一个场景
bash reproduce.sh configs/low_latency.yaml
# 或换引擎
ENGINE=sglang bash reproduce.sh configs/high_throughput.yaml

# 4) 6 GB 本机快速实跑：覆盖五类 workload shape
make smoke && make report

# 5) 跑正式五类场景并聚合
make bench-all && make report
```

> **环境说明**：本机为 GTX 1660 SUPER, 6 GB, Turing(sm_75)。已将 plan 默认的
> `Qwen2.5-1.5B bf16` 调整为 `Qwen/Qwen2.5-0.5B-Instruct fp16`（Turing 无高效 bf16、显存紧张）。
> 已在项目本地 `.venv` 安装 vLLM 0.22.0 / PyTorch 2.11.0+cu130 / Triton 3.6.0。
> GPU benchmark 需要脱离 Codex sandbox 执行；`make check` / `--dry-run` 仍可离线验证配置与命令。

## 五类必做场景

| 场景 | config | 负载 | 观察 |
|---|---|---|---|
| 低延迟 | `low_latency.yaml` | 低 rate/并发、短 prompt/output | TTFT/TPOT 稳定 |
| 高吞吐 | `high_throughput.yaml` | 高 rate/并发、中等长度 | TPS↑ 时 p95↑ |
| 长上下文 | `long_context.yaml` | 长 prompt、短 output、低并发 | TTFT、KV cache |
| 共享 prefix | `shared_prefix.yaml` | 共享 system prompt(+tools) | prefix cache 对 TTFT |
| batching 对比 | `batching_compare.yaml` | static 离线 vs continuous 在线 | TPS/TPOT/tail |

另有 `smoke_*.yaml` 五个缩小版配置，已在本机真实跑通并写入
`results/raw/smoke_*_vllm_rep0.json` 与 `results/benchmark_results.csv`。

## 面试一句话表达

> 构建 vLLM / SGLang serving benchmark harness，覆盖 request rate、max concurrency、
> prompt / output length、shared prefix workload，统计 TTFT、TPOT / ITL、TPS、RPS、
> p95 latency、KV cache usage 和 cost / 1M tokens，并分析延迟-吞吐-成本权衡。

## 本周验收清单 (plan §7)

- [x] 配置覆盖低延迟、高吞吐、长上下文、共享 prefix、batching 对比五类场景
- [x] 文档补充 static vs continuous batching 的解释
- [x] smoke 实验都有环境、命令、配置、原始结果；正式矩阵可继续用同一 harness 跑
- [x] config 显式记录 `shared_prefix_ratio` 和 `long_context_ratio`
- [x] 用真实 smoke 数据解释 TTFT 低但 TPS 不高
- [x] 用真实 smoke 数据解释 TPS 上升但 TPOT / p95 变差
- [x] 结合真实数据解释 failed requests 原因（本次均为 0 failed）
- [x] 基于真实数据说明 benchmark 是否公平、可复现、可解释
- [ ] （可选）quantization on/off —— 留给后续成本专项

SGLang 启动脚本和 OpenAI-compatible backend 路径已准备，但本机未安装 SGLang，未产生 SGLang raw JSON。

## 关联

- 上游计划：`../../doc/plan/Week 5 - Serving Benchmark Harness.md`
- 前置：`../../doc/plan/Week 4 - MatMul v0.md`（CUDA/GPU 支撑能力）
- 参考：[vLLM bench serve](https://docs.vllm.ai/en/latest/api/vllm/benchmarks/serve/) ·
  [NVIDIA GenAI-Perf](https://developer.nvidia.com/blog/llm-performance-benchmarking-measuring-nvidia-nim-performance-with-genai-perf/)
