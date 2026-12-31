#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
exec python -m worv0.server --args.model "${MODEL:-worv-ai/WoRV-0-9B}" \
  --args.spec_tokens 3 --args.max_model_len 278192 --args.max_tokens 8192 \
  --args.overflow_keep 10 --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" "$@"
