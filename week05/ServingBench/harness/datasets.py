"""Generate custom prompt datasets for workloads `--dataset-name random` can't express.

`vllm bench serve --dataset-name random --random-prefix-len N` gives every request the
SAME N random tokens as a prefix, which already exercises prefix caching. But for the
plan's Day-5 scenarios we want *realistic* shared prefixes (a system prompt, a tools
schema, a long shared document) followed by a varied user question — closer to Agent /
RAG / coding-assistant traffic. We emit those as JSONL and feed them via
`--dataset-name custom --dataset-path <file>`.

Each line is a record: {"prompt": "<text>", "prompt_len": <approx_tokens>}.

Token counts are APPROXIMATE (chars ≈ 4 × tokens). This is a documented limitation;
the authoritative token count comes from vLLM's own metrics after a real run.

Usage:
    python -m harness.datasets --all --out-dir datasets
    python -m harness.datasets --kind shared_prefix --num 256 --prefix-tokens 800
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CHARS_PER_TOKEN = 4  # rough English heuristic

# A deterministic word pool so runs are reproducible without Random().
_WORDS = (
    "system context document policy schema tool function latency throughput cache "
    "prefix decode prefill batch concurrency request token kernel memory bandwidth "
    "scheduler queue server engine model tensor attention warp block grid stream "
    "benchmark workload baseline percentile reliability goodput cost utilization"
).split()


def _filler(n_tokens: int, salt: int = 0) -> str:
    """Build deterministic filler text of ~n_tokens tokens."""
    words: list[str] = []
    approx_word_tokens = 0
    i = salt
    while approx_word_tokens < n_tokens:
        w = _WORDS[i % len(_WORDS)]
        words.append(w)
        approx_word_tokens += max(1, (len(w) + 1) // CHARS_PER_TOKEN) or 1
        i += 1
    return " ".join(words)


_SYSTEM_PROMPT = (
    "You are a meticulous AI infrastructure assistant. Follow instructions exactly, "
    "reason step by step, never fabricate benchmark numbers, and cite the raw result "
    "file when you report a metric. "
)

_TOOLS_SCHEMA = (
    'TOOLS = [{"name":"run_benchmark","description":"run vllm bench serve",'
    '"parameters":{"config":"string","repeats":"int"}},'
    '{"name":"summarize","description":"aggregate raw json into csv",'
    '"parameters":{"result_dir":"string"}}]. '
)

_QUESTIONS = [
    "What is the p95 TTFT for the high-throughput run?",
    "Why did TPOT get worse when max concurrency increased?",
    "Summarize the difference between static and continuous batching.",
    "How does prefix caching change TTFT for shared-prefix workloads?",
    "Explain why a long prompt pushes up TTFT but not TPOT.",
    "What is the cost per 1M output tokens at the assumed GPU price?",
    "Which scenario is closest to an agentic coding assistant?",
    "How would you prove this benchmark is reproducible?",
]


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def gen_shared_prefix(num: int, prefix_tokens: int, with_tools: bool) -> list[dict]:
    prefix = _SYSTEM_PROMPT + (_TOOLS_SCHEMA if with_tools else "")
    # pad the shared prefix up to the requested token budget
    pad_tokens = max(0, prefix_tokens - _approx_tokens(prefix))
    prefix = prefix + _filler(pad_tokens, salt=0) + "\n\n"
    records = []
    for i in range(num):
        q = _QUESTIONS[i % len(_QUESTIONS)]
        # small per-request variation so requests are not identical
        tail = f" (request #{i}, vary={_filler(8, salt=i)})"
        prompt = prefix + "User: " + q + tail + "\nAssistant:"
        records.append({"prompt": prompt, "prompt_len": _approx_tokens(prompt)})
    return records


def gen_long_context(num: int, doc_tokens: int) -> list[dict]:
    """Long shared document prefix + short varied question (prefill-heavy)."""
    doc = "DOCUMENT:\n" + _filler(doc_tokens, salt=7) + "\n\n"
    records = []
    for i in range(num):
        q = _QUESTIONS[i % len(_QUESTIONS)]
        prompt = doc + "Question: " + q + f" (#{i})\nAnswer:"
        records.append({"prompt": prompt, "prompt_len": _approx_tokens(prompt)})
    return records


def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    avg = sum(r["prompt_len"] for r in records) / max(1, len(records))
    print(f"[datasets] wrote {len(records)} records -> {path}  (avg ~{avg:.0f} tokens/prompt)")


def _main() -> int:
    ap = argparse.ArgumentParser(description="Generate custom prompt datasets (JSONL).")
    ap.add_argument("--kind", choices=["shared_prefix", "shared_prefix_tools", "long_context"])
    ap.add_argument("--all", action="store_true", help="generate all three default datasets")
    ap.add_argument("--num", type=int, default=256)
    ap.add_argument("--prefix-tokens", type=int, default=800)
    ap.add_argument("--doc-tokens", type=int, default=3000)
    ap.add_argument("--out-dir", default="datasets")
    args = ap.parse_args()

    out = Path(args.out_dir)
    if args.all:
        write_jsonl(gen_shared_prefix(args.num, args.prefix_tokens, False), out / "shared_prefix.jsonl")
        write_jsonl(gen_shared_prefix(args.num, args.prefix_tokens, True), out / "shared_prefix_tools.jsonl")
        write_jsonl(gen_long_context(args.num, args.doc_tokens), out / "long_context.jsonl")
        return 0

    if not args.kind:
        ap.error("specify --kind or --all")
    if args.kind == "shared_prefix":
        recs = gen_shared_prefix(args.num, args.prefix_tokens, False)
    elif args.kind == "shared_prefix_tools":
        recs = gen_shared_prefix(args.num, args.prefix_tokens, True)
    else:
        recs = gen_long_context(args.num, args.doc_tokens)
    write_jsonl(recs, out / f"{args.kind}.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
