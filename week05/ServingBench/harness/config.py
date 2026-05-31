"""Load, validate, and map benchmark configs to `vllm bench serve` arguments.

The config is the single source of truth for an experiment (plan §3): you should
be able to reproduce a run from the YAML alone, never from an ad-hoc command line.

A scenario file (e.g. configs/low_latency.yaml) contains only the keys that differ
from configs/benchmark_config.yaml; load_config() deep-merges the two.

Usage (offline self-check, no server needed):
    python -m harness.config --config configs/low_latency.yaml --print-args
"""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE = REPO_ROOT / "configs" / "benchmark_config.yaml"


# --------------------------------------------------------------------------- #
# dataclasses mirroring the plan §3 schema
# --------------------------------------------------------------------------- #
@dataclass
class ModelCfg:
    name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    dtype: str = "float16"
    max_model_len: int = 4096


@dataclass
class EngineCfg:
    name: str = "vllm"            # vllm | sglang
    version: str = "TBD"
    host: str = "127.0.0.1"
    port: int = 8000
    endpoint: str = "/v1/completions"
    gpu_memory_utilization: float = 0.85
    prefix_caching: bool = False
    chunked_prefill: str | bool = "TBD"
    batching_mode: str = "continuous"   # continuous | static (static => offline throughput)


@dataclass
class EnvironmentCfg:
    gpu: str = "TBD"
    gpu_count: int = 1
    cuda: str = "TBD"
    driver: str = "TBD"
    pytorch: str = "TBD"
    triton: str = "TBD"


@dataclass
class WorkloadCfg:
    total_requests: int = 256
    request_rate: float | str = 4          # number or "inf"
    max_concurrency: int | None = 32
    burstiness: float = 1.0
    request_arrival_pattern: str = "steady"
    # descriptive (kept for the report/CSV)
    prompt_length_distribution: str = "fixed_512"
    output_length_distribution: str = "fixed_128"
    shared_prefix_ratio: float = 0.0
    long_context_ratio: float = 0.0
    streaming: bool = False
    # vllm bench serve dataset control
    dataset_name: str = "random"           # random | custom | sharegpt | sonnet
    dataset_path: str | None = None        # required when dataset_name == custom
    shared_prefix_tokens: int = 0           # -> --random-prefix-len


@dataclass
class MeasurementCfg:
    warmup_runs: int = 1
    repeats: int = 3
    raw_result: str = "benchmark_results.csv"
    seed: int = 0
    metric_percentiles: str = "50,95,99"
    percentile_metrics: str = "ttft,tpot,itl,e2el"


@dataclass
class CostCfg:
    gpu_hourly_usd: float | str = "TBD"


@dataclass
class BenchmarkConfig:
    scenario: str = "base"
    model: ModelCfg = field(default_factory=ModelCfg)
    engine: EngineCfg = field(default_factory=EngineCfg)
    environment: EnvironmentCfg = field(default_factory=EnvironmentCfg)
    workload: WorkloadCfg = field(default_factory=WorkloadCfg)
    measurement: MeasurementCfg = field(default_factory=MeasurementCfg)
    cost: CostCfg = field(default_factory=CostCfg)

    @property
    def base_url(self) -> str:
        return f"http://{self.engine.host}:{self.engine.port}"


# --------------------------------------------------------------------------- #
# loading + merging
# --------------------------------------------------------------------------- #
def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _build_section(cls, data: dict):
    """Instantiate a dataclass from a dict, ignoring unknown keys (with a warning)."""
    known = {f.name for f in dataclasses.fields(cls)}
    kwargs = {k: v for k, v in (data or {}).items() if k in known}
    unknown = set((data or {}).keys()) - known
    if unknown:
        print(f"[config] warning: ignoring unknown keys in {cls.__name__}: {sorted(unknown)}")
    return cls(**kwargs)


def load_config(path: str | Path, base: str | Path | None = DEFAULT_BASE) -> BenchmarkConfig:
    path = Path(path)
    with open(path) as f:
        scenario_raw = yaml.safe_load(f) or {}

    merged = scenario_raw
    if base is not None and Path(base).resolve() != path.resolve():
        with open(base) as f:
            base_raw = yaml.safe_load(f) or {}
        merged = _deep_merge(base_raw, scenario_raw)

    cfg = BenchmarkConfig(
        scenario=merged.get("scenario", path.stem),
        model=_build_section(ModelCfg, merged.get("model", {})),
        engine=_build_section(EngineCfg, merged.get("engine", {})),
        environment=_build_section(EnvironmentCfg, merged.get("environment", {})),
        workload=_build_section(WorkloadCfg, merged.get("workload", {})),
        measurement=_build_section(MeasurementCfg, merged.get("measurement", {})),
        cost=_build_section(CostCfg, merged.get("cost", {})),
    )
    _validate(cfg)
    return cfg


def _validate(cfg: BenchmarkConfig) -> None:
    if cfg.engine.name not in ("vllm", "sglang"):
        raise ValueError(f"engine.name must be vllm|sglang, got {cfg.engine.name!r}")
    if cfg.engine.batching_mode not in ("continuous", "static"):
        raise ValueError(
            f"engine.batching_mode must be continuous|static, got {cfg.engine.batching_mode!r}"
        )
    if cfg.workload.dataset_name == "custom" and not cfg.workload.dataset_path:
        raise ValueError("workload.dataset_name=custom requires workload.dataset_path")
    if cfg.workload.total_requests <= 0:
        raise ValueError("workload.total_requests must be > 0")


# --------------------------------------------------------------------------- #
# distribution parsing  ("fixed_512", "uniform_256_768")
# --------------------------------------------------------------------------- #
def parse_dist(spec: str) -> tuple[int, float]:
    """Return (mean_len, range_ratio) for a vllm `random` dataset.

    vLLM samples actual length in [mean*(1-r), mean*(1+r)].
      fixed_N        -> (N, 0.0)
      uniform_LO_HI  -> (mean=(LO+HI)//2, r = 1 - LO/mean)
    """
    parts = str(spec).split("_")
    kind = parts[0]
    if kind == "fixed":
        return int(parts[1]), 0.0
    if kind == "uniform":
        lo, hi = int(parts[1]), int(parts[2])
        mean = max(1, (lo + hi) // 2)
        return mean, round(1.0 - lo / mean, 4)
    raise ValueError(f"unsupported length distribution: {spec!r} (use fixed_N or uniform_LO_HI)")


# --------------------------------------------------------------------------- #
# config -> `vllm bench serve` argv
# --------------------------------------------------------------------------- #
def to_vllm_args(cfg: BenchmarkConfig) -> list[str]:
    """Map a config to the argv after `vllm bench serve`.

    This is the canonical mapping documented in docs/workload_design.md. It does
    NOT add --save-result/--result-* ; run_benchmark.py owns output paths.
    """
    w = cfg.workload
    # SGLang is benchmarked through its OpenAI-compatible endpoint. Current vLLM
    # `bench serve` accepts `openai` for this generic API shape, not `sglang`.
    backend = "vllm" if cfg.engine.name == "vllm" else "openai"
    args: list[str] = [
        "--backend", backend,
        "--model", cfg.model.name,
        "--base-url", cfg.base_url,
        "--endpoint", cfg.engine.endpoint,
        "--num-prompts", str(w.total_requests),
        "--seed", str(cfg.measurement.seed),
        "--percentile-metrics", cfg.measurement.percentile_metrics,
        "--metric-percentiles", cfg.measurement.metric_percentiles,
    ]

    # arrival: request rate + burstiness + concurrency cap
    args += ["--request-rate", str(w.request_rate)]
    args += ["--burstiness", str(w.burstiness)]
    if w.max_concurrency is not None:
        args += ["--max-concurrency", str(w.max_concurrency)]

    # dataset / workload shape
    if w.dataset_name == "custom":
        args += ["--dataset-name", "custom", "--dataset-path", str(w.dataset_path)]
        out_len, _ = parse_dist(w.output_length_distribution)
        # custom datasets carry prompts; we still cap output length
        args += ["--custom-output-len", str(out_len)]
    else:
        in_len, in_r = parse_dist(w.prompt_length_distribution)
        out_len, _ = parse_dist(w.output_length_distribution)
        args += ["--dataset-name", "random"]
        args += ["--random-input-len", str(in_len)]
        args += ["--random-output-len", str(out_len)]
        args += ["--random-range-ratio", str(in_r)]
        if w.shared_prefix_tokens > 0:
            args += ["--random-prefix-len", str(w.shared_prefix_tokens)]

    if not w.streaming:
        # vllm bench serve streams by default; ignore-eos keeps output length fixed
        args += ["--ignore-eos"]
    return args


def _main() -> int:
    ap = argparse.ArgumentParser(description="Load a benchmark config (offline check).")
    ap.add_argument("--config", required=True)
    ap.add_argument("--base", default=str(DEFAULT_BASE))
    ap.add_argument("--print-args", action="store_true",
                    help="print the resolved `vllm bench serve` argv for continuous mode")
    args = ap.parse_args()

    cfg = load_config(args.config, base=args.base)
    print(f"scenario : {cfg.scenario}")
    print(f"engine   : {cfg.engine.name} (prefix_caching={cfg.engine.prefix_caching}, "
          f"batching={cfg.engine.batching_mode})")
    print(f"model    : {cfg.model.name} dtype={cfg.model.dtype} max_len={cfg.model.max_model_len}")
    print(f"workload : rate={cfg.workload.request_rate} concurrency={cfg.workload.max_concurrency} "
          f"prompts={cfg.workload.total_requests} "
          f"prompt={cfg.workload.prompt_length_distribution} "
          f"output={cfg.workload.output_length_distribution} "
          f"shared_prefix_ratio={cfg.workload.shared_prefix_ratio} "
          f"long_context_ratio={cfg.workload.long_context_ratio}")
    if args.print_args:
        if cfg.engine.batching_mode == "static":
            print("\nstatic batching uses `vllm bench throughput`; run:")
            print(f"  python -m harness.run_benchmark --config {args.config} --dry-run")
        else:
            print("\nvllm bench serve \\")
            print("  " + " ".join(to_vllm_args(cfg)))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
