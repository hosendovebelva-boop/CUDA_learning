"""Aggregate raw `vllm bench` JSON into benchmark_results.csv + a Markdown table.

Reads every results/raw/*.json (untouched output from run_benchmark.py), extracts the
plan §4 metrics, derives cost/1M tokens from a GPU price assumption, appends one row per
file to the CSV, and prints a Markdown table to paste into docs/benchmark_report.md.

Handles two JSON shapes:
  * `vllm bench serve`     -> latency percentiles + throughput (online / continuous)
  * `vllm bench throughput`-> tokens/s + requests/s only (offline / static batching)

Usage:
    python -m harness.summarize --result-dir results/raw --csv results/benchmark_results.csv
    python -m harness.summarize --gpu-hourly-usd 1.20   # override cost assumption
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

CSV_FIELDS = [
    "timestamp", "scenario", "label", "engine", "engine_version", "model", "dtype",
    "request_rate", "max_concurrency", "num_prompts", "prefix_caching",
    "prompt_tokens", "output_tokens", "shared_prefix_ratio", "long_context_ratio",
    "completed", "failed", "duration_s",
    "ttft_p50_ms", "ttft_p95_ms", "ttft_p99_ms",
    "tpot_p50_ms", "tpot_p95_ms", "tpot_p99_ms",
    "itl_p50_ms", "itl_p95_ms", "itl_p99_ms",
    "e2e_p50_ms", "e2e_p95_ms", "e2e_p99_ms",
    "output_tps", "request_rps", "total_token_tps",
    "gpu_hourly_usd", "cost_per_1m_output_usd", "cost_per_1m_total_usd", "raw_file",
]

# compact columns for the on-screen markdown table
MD_COLS = ["scenario", "engine", "request_rate", "max_concurrency", "completed", "failed",
           "ttft_p95_ms", "tpot_p95_ms", "e2e_p95_ms", "output_tps", "request_rps",
           "cost_per_1m_output_usd"]


def _pct(d: dict, metric: str, p: str) -> float | str:
    """Pull a percentile, tolerating p50/median naming differences."""
    for key in (f"p{p}_{metric}_ms", f"{'median' if p == '50' else 'p' + p}_{metric}_ms"):
        if key in d and d[key] is not None:
            return round(float(d[key]), 3)
    return ""


def _parse_filename(path: Path) -> tuple[str, str, str]:
    """`<scenario>_<label>_<tag>.json` -> (scenario, label, tag); best effort."""
    stem = path.stem
    parts = stem.split("_")
    if len(parts) >= 3:
        return "_".join(parts[:-2]), parts[-2], parts[-1]
    return stem, "", ""


def _load_scenario_cfg(scenario: str) -> dict:
    """Best-effort: recover descriptive/cost fields from configs/<scenario>.yaml."""
    cfg_path = REPO_ROOT / "configs" / f"{scenario}.yaml"
    if not cfg_path.exists():
        return {}
    try:
        from harness.config import load_config
        cfg = load_config(cfg_path)
        return {
            "engine": cfg.engine.name,
            "engine_version": cfg.engine.version,
            "model": cfg.model.name,
            "dtype": cfg.model.dtype,
            "prefix_caching": cfg.engine.prefix_caching,
            "shared_prefix_ratio": cfg.workload.shared_prefix_ratio,
            "long_context_ratio": cfg.workload.long_context_ratio,
            "prompt_length_distribution": cfg.workload.prompt_length_distribution,
            "output_length_distribution": cfg.workload.output_length_distribution,
            "gpu_hourly_usd": cfg.cost.gpu_hourly_usd,
        }
    except Exception as e:  # noqa: BLE001 - enrichment is optional
        print(f"[summarize] note: could not load config for {scenario}: {e}")
        return {}


def _as_float(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def extract_row(path: Path, gpu_hourly_override: float | None) -> dict:
    with open(path) as f:
        d = json.load(f)
    scenario, label, _tag = _parse_filename(path)
    cfg = _load_scenario_cfg(scenario)

    row = {k: "" for k in CSV_FIELDS}
    row["raw_file"] = str(path.relative_to(REPO_ROOT)) if path.is_absolute() else str(path)
    row["scenario"] = scenario
    row["label"] = label
    row["timestamp"] = d.get("date", "")
    for k in ("engine", "engine_version", "model", "dtype", "prefix_caching",
              "shared_prefix_ratio", "long_context_ratio"):
        if cfg.get(k) is not None:
            row[k] = cfg[k]

    is_serve = "request_throughput" in d or "mean_ttft_ms" in d
    if is_serve:
        row["request_rate"] = d.get("request_rate", "")
        row["max_concurrency"] = d.get("max_concurrency", "")
        row["num_prompts"] = d.get("num_prompts", "")
        row["completed"] = d.get("completed", "")
        np_, comp = _as_float(d.get("num_prompts")), _as_float(d.get("completed"))
        row["failed"] = int(np_ - comp) if (np_ is not None and comp is not None) else ""
        row["duration_s"] = round(_as_float(d.get("duration")) or 0, 3) if d.get("duration") else ""
        row["prompt_tokens"] = d.get("total_input_tokens", "")
        row["output_tokens"] = d.get("total_output_tokens", "")
        for m, col in (("ttft", "ttft"), ("tpot", "tpot"), ("itl", "itl"), ("e2el", "e2e")):
            for p in ("50", "95", "99"):
                row[f"{col}_p{p}_ms"] = _pct(d, m, p)
        row["output_tps"] = round(_as_float(d.get("output_throughput")) or 0, 2) if d.get("output_throughput") else ""
        row["request_rps"] = round(_as_float(d.get("request_throughput")) or 0, 3) if d.get("request_throughput") else ""
        row["total_token_tps"] = round(_as_float(d.get("total_token_throughput")) or 0, 2) if d.get("total_token_throughput") else ""
    else:
        # offline throughput JSON
        num_requests = d.get("num_requests", "")
        row["num_prompts"] = num_requests
        row["completed"] = num_requests
        row["failed"] = 0
        elapsed = _as_float(d.get("elapsed_time"))
        row["duration_s"] = round(elapsed or 0, 3) if elapsed else ""
        total_tokens = _as_float(d.get("total_num_tokens"))
        inferred_output_tokens = None
        if num_requests and cfg.get("output_length_distribution"):
            try:
                from harness.config import parse_dist
                out_len, _ = parse_dist(cfg["output_length_distribution"])
                inferred_output_tokens = int(float(num_requests) * out_len)
            except Exception:  # noqa: BLE001 - fall back to total token accounting
                inferred_output_tokens = None
        if inferred_output_tokens is not None:
            row["output_tokens"] = inferred_output_tokens
            if total_tokens is not None:
                row["prompt_tokens"] = int(total_tokens - inferred_output_tokens)
        else:
            row["output_tokens"] = d.get("total_num_tokens", "")
        row["request_rps"] = round(_as_float(d.get("requests_per_second")) or 0, 3) if d.get("requests_per_second") else ""
        row["total_token_tps"] = round(_as_float(d.get("tokens_per_second")) or 0, 2) if d.get("tokens_per_second") else ""
        if inferred_output_tokens is not None and elapsed:
            row["output_tps"] = round(inferred_output_tokens / elapsed, 2)
        else:
            row["output_tps"] = row["total_token_tps"]

    # cost / 1M tokens
    gpu_price = gpu_hourly_override
    if gpu_price is None:
        gpu_price = _as_float(cfg.get("gpu_hourly_usd"))
    row["gpu_hourly_usd"] = gpu_price if gpu_price is not None else cfg.get("gpu_hourly_usd", "")
    if gpu_price:
        usd_per_sec = gpu_price / 3600.0
        otps = _as_float(row["output_tps"])
        ttps = _as_float(row["total_token_tps"])
        if otps:
            row["cost_per_1m_output_usd"] = round(usd_per_sec / otps * 1e6, 4)
        if ttps:
            row["cost_per_1m_total_usd"] = round(usd_per_sec / ttps * 1e6, 4)
    return row


def _print_markdown(rows: list[dict]) -> None:
    try:
        from tabulate import tabulate
        table = [[r.get(c, "") for c in MD_COLS] for r in rows]
        print("\n" + tabulate(table, headers=MD_COLS, tablefmt="github"))
    except ImportError:
        print("\n| " + " | ".join(MD_COLS) + " |")
        print("|" + "|".join("---" for _ in MD_COLS) + "|")
        for r in rows:
            print("| " + " | ".join(str(r.get(c, "")) for c in MD_COLS) + " |")


def _main() -> int:
    ap = argparse.ArgumentParser(description="Aggregate raw benchmark JSON into CSV + markdown.")
    ap.add_argument("--result-dir", default=str(REPO_ROOT / "results" / "raw"))
    ap.add_argument("--csv", default=str(REPO_ROOT / "results" / "benchmark_results.csv"))
    ap.add_argument("--gpu-hourly-usd", type=float, default=None,
                    help="override cost assumption (else taken from each scenario config)")
    ap.add_argument("--include-samples", action="store_true",
                    help="include results/raw/sample.json smoke-test data")
    args = ap.parse_args()

    result_dir = Path(args.result_dir)
    files = sorted(p for p in result_dir.glob("*.json"))
    if not args.include_samples:
        files = [p for p in files if p.name != "sample.json"]
    if not files:
        print(f"[summarize] no *.json in {result_dir}. Run a benchmark first.")
        return 0

    rows = [extract_row(p, args.gpu_hourly_usd) for p in files]

    csv_path = Path(args.csv)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"[summarize] appended {len(rows)} row(s) -> {csv_path}")

    _print_markdown(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
