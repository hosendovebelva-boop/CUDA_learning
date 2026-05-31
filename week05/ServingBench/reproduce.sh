#!/usr/bin/env bash
# End-to-end reproducible run (plan Day-2 acceptance): launch server -> wait healthy ->
# run benchmark(s) -> aggregate -> stop server.
#
# Usage:
#   bash reproduce.sh                                  # default: low_latency on vLLM
#   bash reproduce.sh configs/high_throughput.yaml
#   ENGINE=sglang bash reproduce.sh configs/low_latency.yaml configs/shared_prefix.yaml
#   PREFIX_CACHING=1 bash reproduce.sh configs/shared_prefix.yaml
#
# Env: ENGINE (vllm|sglang), MODEL, PORT, HOST, PREFIX_CACHING, REPEATS, LABEL.
set -euo pipefail
cd "$(dirname "$0")"

if [[ -x "$PWD/.venv/bin/python" ]]; then
  export PATH="$PWD/.venv/bin:$PATH"
  PYTHON="${PYTHON:-$PWD/.venv/bin/python}"
else
  PYTHON="${PYTHON:-python3}"
fi

ENGINE="${ENGINE:-vllm}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
REPEATS="${REPEATS:-3}"
LABEL="${LABEL:-$ENGINE}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-300}"

CONFIGS=("$@")
[[ ${#CONFIGS[@]} -eq 0 ]] && CONFIGS=("configs/low_latency.yaml")

mkdir -p logs results/raw
SERVER_LOG="logs/${ENGINE}_server.log"
SERVER_PID=""

cleanup() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[reproduce] stopping server (pid $SERVER_PID)"
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "[reproduce] engine=$ENGINE host=$HOST port=$PORT configs=${CONFIGS[*]}"
echo "[reproduce] launching server (log: $SERVER_LOG)"
HOST="$HOST" PORT="$PORT" bash "scripts/serve_${ENGINE}.sh" >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

echo "[reproduce] waiting for http://${HOST}:${PORT}/health (timeout ${HEALTH_TIMEOUT}s)"
deadline=$(( $(date +%s) + HEALTH_TIMEOUT ))
until curl -sf "http://${HOST}:${PORT}/health" >/dev/null 2>&1; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[reproduce] server process died. Last log lines:" >&2
    tail -n 30 "$SERVER_LOG" >&2 || true
    exit 1
  fi
  if [[ $(date +%s) -ge $deadline ]]; then
    echo "[reproduce] health check timed out" >&2
    exit 1
  fi
  sleep 2
done
echo "[reproduce] server healthy"

for cfg in "${CONFIGS[@]}"; do
  echo "[reproduce] benchmarking $cfg"
  ENGINE="$ENGINE" "$PYTHON" -m harness.run_benchmark \
    --config "$cfg" --engine "$ENGINE" --repeats "$REPEATS" --label "$LABEL"
done

echo "[reproduce] aggregating results"
"$PYTHON" -m harness.summarize

echo "[reproduce] done. CSV: results/benchmark_results.csv"
