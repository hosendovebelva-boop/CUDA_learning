# 负载设计与 flag 映射 (workload_design.md)

> 本文件说明五类必做场景、它们模拟的真实 workload，以及每个 config 字段如何映射到
> `vllm bench serve` 参数。映射的唯一实现来源是 `harness/config.py:to_vllm_args`。

## 1. 五类场景与对应 config

| 场景 | config | 负载特征 | 主要观察 | 模拟的真实流量 |
|---|---|---|---|---|
| 低延迟 | `low_latency.yaml` | 低 rate、低并发、短 prompt/output | TTFT/TPOT 是否稳定低 | 单用户聊天 |
| 高吞吐 | `high_throughput.yaml` | 高 rate、高并发、中等长度 | TPS 上升时 p95 如何恶化 | 批量 API 服务 |
| 长上下文 | `long_context.yaml` | 长 prompt、短 output、低并发 | TTFT、显存、KV cache | 长文档摘要 / RAG |
| 共享 prefix | `shared_prefix.yaml` | 相同 system prompt(+tools)、不同问题 | prefix cache 对 TTFT/成本 | Agent / 编码助手 |
| batching 对比 | `batching_compare.yaml` + `high_throughput.yaml` | static 离线 vs continuous 在线 | TPS / TPOT / tail | 离线评测 vs 在线服务 |

## 2. request rate vs max concurrency

- `request_rate`：到达率（requests/sec），`inf` = 尽可能快地发完。开环。
- `max_concurrency`：同时在飞请求上限。闭环。
- 扫描建议：固定 prompt/output，分别扫 `request_rate ∈ {低,中,inf}`、`max_concurrency ∈ {低,中,高}`，找 **p95 开始恶化的拐点**。
- `request_arrival_pattern` + `burstiness`：`burstiness=1.0` 为 Poisson（steady）；`<1` 更突发（bursty）；`>1` 更平滑。

## 3. config 字段 → `vllm bench serve` flag 映射

| config 字段 | vllm bench serve flag | 说明 |
|---|---|---|
| `engine.name` | `--backend vllm` 或 `--backend openai` | vLLM server 用 `vllm`；SGLang 通过 OpenAI-compatible API 用 `openai` |
| `model.name` | `--model` | |
| `engine.host/port` | `--base-url http://host:port` | SGLang 同理 |
| `engine.endpoint` | `--endpoint` | 默认 `/v1/completions` |
| `workload.total_requests` | `--num-prompts` | |
| `workload.request_rate` | `--request-rate` | 数字或 `inf` |
| `workload.burstiness` | `--burstiness` | |
| `workload.max_concurrency` | `--max-concurrency` | null 则不限 |
| `prompt_length_distribution` | `--random-input-len` (+`--random-range-ratio`) | `fixed_N`→(N,0)；`uniform_LO_HI`→区间 |
| `output_length_distribution` | `--random-output-len` | |
| `shared_prefix_tokens` | `--random-prefix-len` | 每请求相同的随机前缀 token 数 |
| `dataset_name: custom` | `--dataset-name custom --dataset-path` | 用 `harness/datasets.py` 生成的 JSONL |
| `measurement.seed` | `--seed` | 可复现 |
| `measurement.metric_percentiles` | `--metric-percentiles "50,95,99"` | |
| `measurement.percentile_metrics` | `--percentile-metrics "ttft,tpot,itl,e2el"` | |
| `streaming: false` | `--ignore-eos` | 固定 output 长度，避免提前 EOS |

输出路径（`--save-result --result-dir --result-filename`）由 `run_benchmark.py` 负责，不在映射里。

## 4. static vs continuous batching（plan 必做解释）

- **continuous batching（在线）**：`batching_mode: continuous`，用 `vllm bench serve` 打**活的 server**。请求按到达率进来，vLLM 每步动态把可运行的请求拼成 batch，完成的请求立即让位。能同时报告 TPS **和** TTFT/TPOT/p95。
- **static batching（离线基线）**：`batching_mode: static`，`run_benchmark.py` 改调 **`vllm bench throughput`**。一次性给定固定数量 prompt、固定 batch、无逐请求到达，只测峰值 tokens/s，**没有**真实的 TTFT/TPOT/排队。
- **为什么固定 batch ≠ 真实在线服务**：离线吞吐假设所有请求同时就绪、长度一致、没有排队和到达抖动，因此 tokens/s 偏乐观；在线服务里请求陆续到达、长短不一，continuous batching 才能反映真实的延迟-吞吐权衡。报告里必须并列两者并说明差异。

## 5. prefix cache / chunked prefill 影响什么

- **prefix caching**：命中共享前缀时跳过该段 prefill → 主要降低 **TTFT**（和 prefill 成本），对纯 decode 的 TPOT 影响小。用 `shared_prefix.yaml` 跑 `prefix_caching: false/true` 两次对比 TTFT。
- **chunked prefill**：把长 prompt 的 prefill 切块、与 decode 交错调度 → 可改善高并发下 decode 请求的 **TPOT / ITL（更平滑）**，但可能略微推高单条长 prompt 的 TTFT。属可选扩展。

## 6. 局限 (limitations)

- 自定义 dataset 的 token 数是 `chars≈4×tokens` 估算，真实 token 数以 vLLM 跑后的 metrics 为准。
- 6 GB GTX 1660 SUPER 上长上下文 / 高并发容易 OOM；必要时调小 `max_model_len`、`max_concurrency` 或 `gpu_memory_utilization`，并在报告里记录。
