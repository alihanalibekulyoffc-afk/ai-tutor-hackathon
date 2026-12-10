#!/usr/bin/env bash

set -euo pipefail

if [ ! -f "${MODEL_PATH}" ]; then
  if [ -n "${BASE_MODEL_PATH:-}" ] && [ -f "${BASE_MODEL_PATH}" ]; then
    echo "Using base model: ${BASE_MODEL_PATH}"
    MODEL_PATH="${BASE_MODEL_PATH}"
  else
    echo "Model not found: ${MODEL_PATH}"
    exit 1
  fi
fi

LLAMA_BIN="${LLAMA_BIN:-/app/llama-server}"

command -v "${LLAMA_BIN}" >/dev/null 2>&1 || LLAMA_BIN="$(command -v llama-server)"

"${LLAMA_BIN}" -m "${MODEL_PATH}" \
  --host 127.0.0.1 \
  --port 8081 \
  -t "${LLAMA_THREADS:-4}" \
  -c "${LLAMA_CONTEXT:-2048}" \
  --log-disable &

READY=0

for _ in $(seq 1 60); do
  if curl -sf http://127.0.0.1:8081/health >/dev/null; then
    READY=1
    break
  fi

  sleep 1
done

if [ "$READY" -ne 1 ]; then
  echo "Model startup failed"
  exit 1
fi

exec python3 -m uvicorn app.server:app --host 0.0.0.0 --port 8000