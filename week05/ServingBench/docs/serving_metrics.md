# Serving 指标定义与观察记录 (serving_metrics.md)

> 本文件回答 plan 的核心问题：TTFT / TPOT / ITL / TPS / RPS / p95 latency 分别看什么，
> 为什么平均 TPS 不够。先看定义，再看“必须能解释的现象”，最后填观察记录。

## 1. 延迟指标 (latency)

| 指标 | 全称 | 含义 | 谁在意 |
|---|---|---|---|
| **TTFT** | Time To First Token | 从发出请求到收到**第一个** token 的时间。主要由 **prefill**（处理 prompt）决定。 | 交互体验“开始响应有多快” |
| **TPOT** | Time Per Output Token | 平均每个**后续** output token 的时间 ≈ `(E2E - TTFT) / (output_len - 1)`。由 **decode** 决定。 | “打字速度”稳不稳 |
| **ITL** | Inter-Token Latency | 相邻两个 token 之间的实际间隔。TPOT 是 ITL 的一种平均口径，ITL 分布能暴露卡顿。 | tail 卡顿 |
| **E2E** | End-to-End latency | 整条请求从发出到最后一个 token 的总时间 ≈ `TTFT + (output_len-1) * TPOT`。 | 用户感知总时长 |

每个指标都记录 **p50 / p95 / p99**，不是只记均值（见 §3）。

## 2. 吞吐与可靠性

| 指标 | 含义 |
|---|---|
| **output TPS** | 每秒生成的 output token 数（系统级吞吐，成本核心）。 |
| **total token TPS** | input + output 每秒处理 token 数。 |
| **RPS** | Requests Per Second，每秒完成的请求数。 |
| **goodput** | 满足 SLA（如 TTFT<x 且 TPOT<y）的有效吞吐，工具支持时记录。 |
| **completed / failed** | 完成数与失败数；failed 必须解释原因（见 §4）。 |
| **KV cache usage** | KV cache 占用，长上下文 / 高并发的瓶颈信号（从 server 日志 / metrics 读）。 |

## 3. 为什么平均 TPS 不够（plan 必答）

- 平均 TPS 是**系统总吞吐**，掩盖**单请求体验**。
- 高并发下常见 tradeoff：**TPS 上升，但 TPOT / p95 latency 变差** —— 更多请求被批在一起，单请求每个 token 等得更久。
- 所以报告必须同时写“系统总吞吐 (TPS/RPS)”和“单请求体验 (TTFT/TPOT 的 p95/p99)”。
- 只看 p50 会漏掉 tail；p95 / p99 才反映最差用户的体验。

## 4. 必须能解释的现象（plan 验收）

- **TTFT 低但 TPS 不高**：单请求首 token 快（prefill 轻 / 并发低），但同时在跑的请求少，系统总吞吐自然不高。低延迟 ≠ 高吞吐。
- **TPS 上升但 TPOT / p95 变差**：并发 / batch 变大 → GPU 算得更满（TPS↑），但每个请求的 decode 要和更多请求争 GPU，单 token 间隔变长（TPOT↑、p95↑）。这是延迟-吞吐权衡的本质。
- **长 prompt 推高 TTFT**：prefill 计算量随 prompt 长度增长，第一个 token 之前要先处理完整个 prompt；但 TPOT（decode 阶段）受 prompt 长度影响小。即长上下文是 prefill-heavy。
- **failed requests 原因**：常见为 (a) 超出 `max_model_len`（prompt+output 太长）；(b) KV cache / 显存不足（6 GB 上尤其容易，OOM 或被 server 拒绝）；(c) 超时 / 连接被并发压垮；(d) request_rate=inf 且无 max_concurrency 时排队过深。报告要写清是哪一类。

## 5. request rate vs max concurrency（plan 必答）

- **request rate**：到达率，每秒**发出**多少请求（开环，可超过服务端处理能力 → 排队）。
- **max concurrency**：同时**在飞**的请求上限（闭环，达到上限后客户端不再发新请求）。
- 区别：rate 决定“来多快”，concurrency 决定“同时最多几个”。固定 rate 但 concurrency 太低会人为限制吞吐；rate=inf + concurrency=N 近似“稳态 N 路并发压测”。

## 6. 观察记录 (observation log)

> 每跑完一组就在这里追加一行结论，引用 `results/raw/<file>.json`。

| 日期 | 场景 | 引擎 | 关键现象 | 原始文件 |
|---|---|---|---|---|
| 2026-05-31 | smoke_low_latency | vllm | 0 failed；TTFT p95 131.3 ms，TPOT p95 7.3 ms，output TPS 30.66，低并发下单请求体验稳定但吞吐不高。 | results/raw/smoke_low_latency_vllm_rep0.json |
| 2026-05-31 | smoke_high_throughput | vllm | 0 failed；request_rate=inf/max_concurrency=4 后 TTFT p95 1046.883 ms、TPOT p95 133.161 ms，tail latency 明显恶化。 | results/raw/smoke_high_throughput_vllm_rep0.json |
| 2026-05-31 | smoke_long_context | vllm | 0 failed；1024-token prompt 将 TTFT p95 推到 1478.647 ms，但 TPOT p95 仍为 6.939 ms，符合 prefill-heavy。 | results/raw/smoke_long_context_vllm_rep0.json |
| 2026-05-31 | smoke_shared_prefix | vllm | 0 failed；256-token shared prefix、cache-off，TTFT p95 551.779 ms，TPOT p95 126.172 ms；cache-on 仍待补跑。 | results/raw/smoke_shared_prefix_vllm_rep0.json |
| 2026-05-31 | smoke_batching_compare | vllm | static/offline output TPS 73.15，高于在线 smoke，但无 TTFT/TPOT/tail latency 指标。 | results/raw/smoke_batching_compare_vllm_rep0.json |
