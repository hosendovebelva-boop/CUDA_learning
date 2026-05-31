"""Run one benchmark scenario by wrapping `vllm bench serve`.

The harness deliberately does NOT compute latency/throughput itself — it shells out
to vLLM's benchmark CLI (trusted metric math) and saves the raw JSON untouched. The
exact command is printed before running so the experiment is copy-paste reproducible.

Usage:
    python -m harness.run_benchmark --config configs/low_latency.yaml --repeats 3

Add --dry-run to print the commands without executing (works with no server / no vLLM).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from harness.config import DEFAULT_BASE, BenchmarkConfig, load_config, to_vllm_args

REPO_ROOT = Path(__file__).resolve().parent.parent


def _prefer_local_venv() -> None:
    local_bin = REPO_ROOT / ".venv" / "bin"
    if local_bin.exists():
        os.environ["PATH"] = f"{local_bin}:{os.environ.get('PATH', '')}"


def build_command(cfg: BenchmarkConfig, result_dir: Path, result_filename: str) -> list[str]:
    """Full argv for one run.

    Static-batching arm uses the offline `vllm bench throughput`; everything else uses
    the online `vllm bench serve`. See docs/workload_design.md.
    """
    if cfg.engine.batching_mode == "static":
        # offline / static batching baseline — no live server, fixed batch
        w = cfg.workload
        from harness.config import parse_dist
        in_len, _ = parse_dist(w.prompt_length_distribution)
        out_len, _ = parse_dist(w.output_length_distribution)
        return [
            "vllm", "bench", "throughput",
            "--model", cfg.model.name,
            "--dtype", cfg.model.dtype,
            "--dataset-name", "random",
            "--random-input-len", str(in_len),
            "--random-output-len", str(out_len),
            "--random-range-ratio", "0.0",
            "--num-prompts", str(w.total_requests),
            "--gpu-memory-utilization", str(cfg.engine.gpu_memory_utilization),
            "--max-model-len", str(cfg.model.max_model_len),
            "--seed", str(cfg.measurement.seed),
            "--output-json", str(result_dir / result_filename),
        ]

    cmd = ["vllm", "bench", "serve"]
    cmd += to_vllm_args(cfg)
    cmd += [
        "--save-result",
        "--result-dir", str(result_dir),
        "--result-filename", result_filename,
    ]
    return cmd


def _apply_engine_override(cfg: BenchmarkConfig, engine: str | None) -> None:
    if engine is None:
        return
    if engine not in ("vllm", "sglang"):
        raise ValueError(f"--engine must be vllm|sglang, got {engine!r}")
    cfg.engine.name = engine
    if cfg.engine.batching_mode == "static" and engine != "vllm":
        raise ValueError("batching_mode=static uses `vllm bench throughput`; do not run it with --engine sglang")


def run(config_path: str, repeats: int, result_dir: Path, label: str | None,
        dry_run: bool, base: str | None, engine: str | None) -> int:
    _prefer_local_venv()
    effective_base = DEFAULT_BASE if base is None else base
    cfg = load_config(config_path, base=effective_base)
    _apply_engine_override(cfg, engine)
    result_dir.mkdir(parents=True, exist_ok=True)
    label = label or cfg.engine.name
    warmup = cfg.measurement.warmup_runs

    have_vllm = shutil.which("vllm") is not None
    if not have_vllm and not dry_run:
        print("[run] 'vllm' CLI not found on PATH. Showing commands (dry-run) instead.\n"
              "      Install vLLM (`pip install vllm`) to execute. See requirements.txt.",
              file=sys.stderr)
        dry_run = True

    print(f"[run] scenario={cfg.scenario} engine={cfg.engine.name} "
          f"warmup={warmup} repeats={repeats} -> {result_dir}")

    total_runs = warmup + repeats
    rc = 0
    for i in range(total_runs):
        is_warmup = i < warmup
        tag = "warmup" if is_warmup else f"rep{i - warmup}"
        fname = f"{cfg.scenario}_{label}_{tag}.json"
        cmd = build_command(cfg, result_dir, fname)
        print(f"\n[run] ({tag}) command:")
        print("  " + " ".join(cmd))
        if dry_run:
            continue
        proc = subprocess.run(cmd, cwd=REPO_ROOT)
        if proc.returncode != 0:
            print(f"[run] {tag} FAILED (rc={proc.returncode})", file=sys.stderr)
            rc = proc.returncode
            break
        if is_warmup:
            # discard warmup output so it never pollutes the summary
            (result_dir / fname).unlink(missing_ok=True)
    if not dry_run and rc == 0:
        print(f"\n[run] done. Raw JSON in {result_dir}. Aggregate with: "
              f"python -m harness.summarize")
    return rc


def _main() -> int:
    ap = argparse.ArgumentParser(description="Run a serving benchmark scenario.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--base", default=None, help="base config (default: configs/benchmark_config.yaml)")
    ap.add_argument("--repeats", type=int, default=None, help="override measurement.repeats")
    ap.add_argument("--label", default=None, help="run label (default: engine name)")
    ap.add_argument("--engine", choices=["vllm", "sglang"], default=None,
                    help="override engine.name from config")
    ap.add_argument("--result-dir", default=str(REPO_ROOT / "results" / "raw"))
    ap.add_argument("--dry-run", action="store_true", help="print commands, do not execute")
    args = ap.parse_args()

    try:
        effective_base = DEFAULT_BASE if args.base is None else args.base
        cfg = load_config(args.config, base=effective_base)
        _apply_engine_override(cfg, args.engine)
        repeats = args.repeats if args.repeats is not None else cfg.measurement.repeats
        return run(args.config, repeats, Path(args.result_dir), args.label, args.dry_run, args.base, args.engine)
    except ValueError as e:
        print(f"[run] error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(_main())
