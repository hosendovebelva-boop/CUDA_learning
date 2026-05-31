#!/usr/bin/env bash
# Launch a vLLM OpenAI-compatible server.
#
# All knobs are env vars so reproduce.sh / Makefile can override them. Defaults match
# configs/benchmark_config.yaml (Qwen/Qwen2.5-0.5B-Instruct fp16, 6 GB GTX 1660 SUPER).
#
#   MODEL=Qwen/Qwen2.5-0.5B-Instruct PORT=8000 bash scripts/serve_vllm.sh
#   PREFIX_CACHING=1 bash scripts/serve_vllm.sh   # enable prefix caching
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x "$PROJECT_ROOT/.venv/bin/vllm" ]]; then
  export PATH="$PROJECT_ROOT/.venv/bin:$PATH"
fi

MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
DTYPE="${DTYPE:-float16}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
PREFIX_CACHING="${PREFIX_CACHING:-0}"     # 1 to enable
EXTRA_ARGS="${EXTRA_ARGS:-}"              # e.g. "--enable-chunked-prefill"

if ! command -v vllm >/dev/null 2>&1; then
  echo "ERROR: 'vllm' not found. Install with: pip install vllm" >&2
  exit 127
fi

ARGS=(serve "$MODEL"
  --dtype "$DTYPE"
  --host "$HOST" --port "$PORT"
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_MEM_UTIL")

if [[ "$PREFIX_CACHING" == "1" ]]; then
  ARGS+=(--enable-prefix-caching)
else
  ARGS+=(--no-enable-prefix-caching)
fi
# shellcheck disable=SC2206
[[ -n "$EXTRA_ARGS" ]] && ARGS+=($EXTRA_ARGS)

echo "[serve_vllm] base-url: http://${HOST}:${PORT}  (health: /health)"
echo "[serve_vllm] vllm ${ARGS[*]}"
exec vllm "${ARGS[@]}"
