#!/usr/bin/env bash
# Launch an SGLang OpenAI-compatible server (the second engine, plan: vLLM vs SGLang).
#
# SGLang serves an OpenAI-compatible API, so the SAME `vllm bench serve` harness targets
# it via --backend openai --base-url. Only this launch script differs from vLLM.
#
#   MODEL=Qwen/Qwen2.5-0.5B-Instruct PORT=8000 bash scripts/serve_sglang.sh
#   PREFIX_CACHING=0 bash scripts/serve_sglang.sh   # disable radix (prefix) cache
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
  export PATH="$PROJECT_ROOT/.venv/bin:$PATH"
fi

MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
DTYPE="${DTYPE:-float16}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
PREFIX_CACHING="${PREFIX_CACHING:-0}"     # SGLang: radix cache; 1 to enable
EXTRA_ARGS="${EXTRA_ARGS:-}"

if ! python3 -c "import sglang" >/dev/null 2>&1; then
  echo "ERROR: sglang not importable. Install with: pip install \"sglang[all]\"" >&2
  exit 127
fi

ARGS=(-m sglang.launch_server
  --model-path "$MODEL"
  --dtype "$DTYPE"
  --host "$HOST" --port "$PORT"
  --context-length "$MAX_MODEL_LEN"
  --mem-fraction-static "$GPU_MEM_UTIL")

# SGLang enables radix cache by default; disable when PREFIX_CACHING=0
if [[ "$PREFIX_CACHING" != "1" ]]; then
  ARGS+=(--disable-radix-cache)
fi
# shellcheck disable=SC2206
[[ -n "$EXTRA_ARGS" ]] && ARGS+=($EXTRA_ARGS)

echo "[serve_sglang] base-url: http://${HOST}:${PORT}  (health: /health)"
echo "[serve_sglang] python3 ${ARGS[*]}"
exec python3 "${ARGS[@]}"
