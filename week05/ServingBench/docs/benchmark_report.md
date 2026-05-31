# Serving Benchmark Report (benchmark_report.md)

> 报告模板（plan Day-6）。每个结论都要能追溯到 `results/raw/*.json` 原始数据，
> 不手改数据。表格用 `python -m harness.summarize` 生成后粘贴。

## 1. 实验环境 (environment)

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB (Turing / sm_75) |
| GPU 数量 | 1 |
| CUDA / Driver | 13.2 reported by `nvidia-smi` / 595.71.05 |
| Python env | `.venv` (Python 3.10) |
| PyTorch | 2.11.0+cu130 |
| Triton | 3.6.0 |
| 引擎 + 版本 | vLLM 0.22.0 / SGLang not installed |
| 模型 | Qwen/Qwen2.5-0.5B-Instruct |
| dtype | float16 |
| max_model_len | 4096 |
| GPU 价格假设 | 1.20 USD/h（用于 cost/1M tokens） |

> 当前状态采集于 2026-05-31：GPU 需要脱离 Codex sandbox 执行才能被 PyTorch 访问；
> `torch.cuda.get_device_capability(0)` 为 `(7, 5)`。

## 2. 运行命令 (commands)

```bash
# 安装 harness 依赖
make setup

# 端到端：启动 server -> 健康检查 -> 跑 benchmark -> 聚合 -> 关 server
bash reproduce.sh configs/low_latency.yaml

# 单场景 / 全场景
make bench CONFIG=configs/high_throughput.yaml
make bench-all

# 6 GB 本机快速实跑：覆盖五类 workload shape
make smoke

# 共享 prefix：cache off vs on
PREFIX_CACHING=0 LABEL=nocache bash reproduce.sh configs/shared_prefix.yaml
PREFIX_CACHING=1 LABEL=cache   bash reproduce.sh configs/shared_prefix.yaml

# 聚合
make report
```

## 3. workload 配置

每个场景的配置见 `configs/*.yaml`；关键差异（plan 要求显式记录
`shared_prefix_ratio` 和 `long_context_ratio`）：

| 场景 | request_rate | max_concurrency | prompt | output | shared_prefix_ratio | long_context_ratio |
|---|---|---|---|---|---|---|
| low_latency | 1 | 4 | fixed_128 | fixed_128 | 0.0 | 0.0 |
| high_throughput | inf | 64 | fixed_512 | fixed_256 | 0.0 | 0.0 |
| long_context | 1 | 2 | fixed_3072 | fixed_128 | 0.0 | 1.0 |
| shared_prefix | 4 | 16 | fixed_128 | fixed_128 | 0.86 | 0.0 |
| batching_compare (static) | n/a | n/a | fixed_512 | fixed_256 | 0.0 | 0.0 |

本机已实跑 `configs/smoke_*.yaml`，这些配置保持五类 workload shape，但降低
`total_requests` / prompt length / output length，以便在 6 GB Turing 上快速产出真实结果。

## 4. 原始结果路径

- 原始 JSON：`results/raw/<scenario>_<label>_rep<N>.json`（warmup 已丢弃）
- 聚合 CSV：`results/benchmark_results.csv`

## 5. 关键结果表

由 `python -m harness.summarize --result-dir results/raw --csv results/benchmark_results.csv`
生成，`results/raw/sample.json` 默认跳过，不计入真实结果。

| scenario | engine | request_rate | max_concurrency | completed | failed | ttft_p95_ms | tpot_p95_ms | e2e_p95_ms | output_tps | request_rps | cost_per_1m_output_usd |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| smoke_batching_compare | vllm |  |  | 16 | 0 |  |  |  | 73.15 | 2.286 | 4.5568 |
| smoke_high_throughput | vllm | inf | 4 | 16 | 0 | 1046.883 | 133.161 | 4774.937 | 27.09 | 0.846 | 12.3047 |
| smoke_long_context | vllm | 1.0 | 1 | 4 | 0 | 1478.647 | 6.939 | 1693.723 | 17.01 | 0.532 | 19.5963 |
| smoke_low_latency | vllm | 1.0 | 2 | 8 | 0 | 131.3 | 7.3 | 356.82 | 30.66 | 0.958 | 10.8719 |
| smoke_shared_prefix | vllm | 2.0 | 2 | 8 | 0 | 551.779 | 126.172 | 4463.039 | 15.19 | 0.475 | 21.9443 |

## 6. 异常数据解释

- failed requests：五个 smoke runs 均为 0。没有 max_model_len 超限、KV cache OOM、超时或连接失败。
- vLLM 在 sm_75 上不能使用 FA2，日志记录为 fallback 到 FlashInfer；这是 GPU 架构限制，不是请求失败。
- `smoke_batching_compare` 是 offline throughput，原始 JSON 不含 TTFT/TPOT/E2E，因此表格中这些列为空。
- `vllm bench throughput` 0.22 默认 random length 会覆盖 `--input-len/--output-len`；harness 已改为显式传 `--random-input-len` / `--random-output-len`。

## 7. 不确定性与限制 (limitations)

- 6 GB Turing：bf16 不高效，已改用 fp16；长上下文 / 高并发可能 OOM，已调小 `max_concurrency` / `max_model_len`。
- 当前真实结果是 smoke-scale，不是完整 128/512 请求的正式矩阵；正式矩阵可用同一 harness 继续跑。
- SGLang launcher 和 `--backend openai` 路径已准备，但本机未安装 SGLang，未产生 SGLang raw JSON。
- 自定义 dataset token 数为估算（见 `workload_design.md` §6）。
- 单卡、单模型、单数据分布；结论不外推到其他 GPU / 模型。

## 8. 结论 (plan 必答自检)

- [x] TTFT 低但 TPS 不高的例子：`smoke_low_latency` TTFT p95 131.3 ms，但 output TPS 30.66；低并发优先单请求体验，不追求系统吞吐。
- [x] TPS 上升但 TPOT / p95 变差的例子：`smoke_high_throughput` 高压下 TTFT p95 1046.883 ms、TPOT p95 133.161 ms，明显差于 low latency。
- [x] 长 prompt 推高 TTFT 的证据：`smoke_long_context` TTFT p95 1478.647 ms，但 TPOT p95 6.939 ms，说明主要压力在 prefill。
- [x] static vs continuous batching 的对比或解释：`smoke_batching_compare` offline output TPS 73.15，高于 online smoke，但不提供 TTFT/TPOT/tail latency。
- [ ] prefix cache off/on 对 TTFT 的影响：本次只跑了 shared-prefix cache-off smoke；cache-on 可用 `PREFIX_CACHING=1 LABEL=cache bash reproduce.sh configs/smoke_shared_prefix.yaml` 补跑。
- [x] failed requests 的原因：本次没有 failed requests；若正式矩阵失败，优先排查 max_model_len、KV cache/OOM、timeout 和 queueing。
- [x] 该 benchmark 为何公平 / 可复现 / 可解释：固定模型、dtype、GPU、版本、seed、prompt/output 长度、request_rate、max_concurrency；原始 JSON 保留在 `results/raw/`，CSV 由脚本生成。
