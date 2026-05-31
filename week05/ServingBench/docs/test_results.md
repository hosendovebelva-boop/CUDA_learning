# Week05 ServingBench Test Results

Date: 2026-05-31

## Environment

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB |
| Compute capability | 7.5 |
| Driver / CUDA reported by nvidia-smi | 595.71.05 / 13.2 |
| Python env | `.venv` |
| vLLM | 0.22.0 |
| PyTorch | 2.11.0+cu130 |
| Triton | 3.6.0 |
| Model | Qwen/Qwen2.5-0.5B-Instruct |
| dtype | float16 |
| Cost assumption | 1.20 USD/hour |

Note: GPU benchmark commands must run outside the Codex filesystem sandbox on this host;
inside the sandbox, PyTorch cannot access CUDA.

## Verification Commands

```bash
make check
.venv/bin/python -m compileall harness
bash -n reproduce.sh
bash -n scripts/serve_vllm.sh
bash -n scripts/serve_sglang.sh
.venv/bin/python -m harness.summarize --result-dir results/raw --csv results/benchmark_results.csv
```

All checks above completed successfully.

## Real Smoke Runs

The full Week 5 configs are preserved for formal runs. The following smoke configs keep the
same workload shapes but reduce request and token counts so they complete on a 6 GB Turing GPU.

| Scenario | Raw result |
|---|---|
| Low latency | `results/raw/smoke_low_latency_vllm_rep0.json` |
| High throughput | `results/raw/smoke_high_throughput_vllm_rep0.json` |
| Long context | `results/raw/smoke_long_context_vllm_rep0.json` |
| Shared prefix | `results/raw/smoke_shared_prefix_vllm_rep0.json` |
| Static batching | `results/raw/smoke_batching_compare_vllm_rep0.json` |

## Summary

| scenario | completed | failed | TTFT p95 ms | TPOT p95 ms | E2E p95 ms | output TPS | request RPS | cost / 1M output tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| smoke_low_latency | 8 | 0 | 131.300 | 7.300 | 356.820 | 30.66 | 0.958 | 10.8719 |
| smoke_high_throughput | 16 | 0 | 1046.883 | 133.161 | 4774.937 | 27.09 | 0.846 | 12.3047 |
| smoke_long_context | 4 | 0 | 1478.647 | 6.939 | 1693.723 | 17.01 | 0.532 | 19.5963 |
| smoke_shared_prefix | 8 | 0 | 551.779 | 126.172 | 4463.039 | 15.19 | 0.475 | 21.9443 |
| smoke_batching_compare | 16 | 0 | n/a | n/a | n/a | 73.15 | 2.286 | 4.5568 |

## Observations

- Low-latency smoke kept TTFT and TPOT stable, but system throughput was modest because concurrency was low.
- High-throughput smoke increased pressure with `request_rate=inf` and `max_concurrency=4`; TTFT p95 and TPOT p95 worsened, showing the latency-throughput tradeoff.
- Long-context smoke pushed TTFT p95 to 1478.647 ms while TPOT p95 stayed at 6.939 ms, consistent with prefill-heavy behavior.
- Static batching produced higher output TPS than online smoke runs, but it does not expose TTFT, TPOT, or tail latency.
- All smoke runs completed with zero failed requests.

## Limitations

- These are smoke-scale runs, not the full Week 5 matrix.
- SGLang was not installed on this host, so no SGLang raw results were produced.
- Shared-prefix cache-on was not run; the cache-off path is covered by `smoke_shared_prefix`.
- vLLM logged that FA2 is unavailable on sm_75 and fell back to FlashInfer; this is expected for this GPU generation.
