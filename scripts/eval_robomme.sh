#!/usr/bin/env bash
# Run RoboMME with one server per GPU. Reuse --out to resume.
# Usage: scripts/eval_robomme.sh [--ckpt MODEL] [--out DIR] [--gpus 0,1] [--sims-per-gpu 32]
#        [--episodes 50] [--tasks MoveCube,InsertPeg] [--spec-tokens 0] [--base-port 8000]
set -euo pipefail

CKPT="worv-ai/WoRV-0-9B"; OUT="runs/robomme"; EPISODES=50; GPUS="0"; BASE_PORT=8000; SIMS=32; SPEC=0; TASKS=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --ckpt) CKPT="$2"; shift 2;;
    --out) OUT="$2"; shift 2;;
    --episodes) EPISODES="$2"; shift 2;;
    --tasks) TASKS="$2"; shift 2;;
    --gpus) GPUS="$2"; shift 2;;
    --sims-per-gpu) SIMS="$2"; shift 2;;
    --spec-tokens) SPEC="$2"; shift 2;;
    --base-port) BASE_PORT="$2"; shift 2;;
    -h|--help) sed -n '2,4p' "$0" | sed 's/^# \?//'; exit 0;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-uv run --project $ROOT python}"
VLA_EVAL="${VLA_EVAL:-uv run --project $ROOT vla-eval}"
mkdir -p "$OUT/results" "$OUT/traces"
OUT="$(cd "$OUT" && pwd)"
# The harness resumes the original queue even when the requested tasks change.
exec 9>"$OUT/.lock"
flock -n 9 || { echo "evaluation already running in $OUT" >&2; exit 1; }
settings=$(printf '%s\n' "$CKPT" "$TASKS" "$EPISODES" "$SPEC")
if [[ -f "$OUT/eval_id" && "$(cat "$OUT/settings" 2>/dev/null || true)" != "$settings" ]]; then
  echo "settings changed or unknown; specify a new --out" >&2
  exit 1
fi
printf '%s\n' "$settings" > "$OUT/settings"
ID="$(cat "$OUT/eval_id" 2>/dev/null || echo "worv0-robomme-$(date +%Y%m%dT%H%M%S)")"
echo "$ID" > "$OUT/eval_id"
IFS=',' read -r -a GPU_LIST <<< "$GPUS"
# --tasks: a subset of the 16 tasks (comma separated)
FIELDS=(--benchmark-field episodes_per_task="$EPISODES"); NT=16
if [[ -n "$TASKS" ]]; then FIELDS+=(--benchmark-field "params.tasks=[$TASKS]"); NT=$(tr ',' '\n' <<< "$TASKS" | grep -c .); fi
N=${#GPU_LIST[@]}
PIDS=()
cleanup() { for p in "${PIDS[@]:-}"; do [[ -n "$p" ]] && kill -TERM "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

# 1. one server per GPU
for i in "${!GPU_LIST[@]}"; do
  port=$((BASE_PORT + i))
  CUDA_VISIBLE_DEVICES="${GPU_LIST[$i]}" $PY -m worv0.robomme.server --model "$CKPT" --port "$port" \
      --spec-tokens "$SPEC" --trace-dir "$OUT/traces" > "$OUT/server_$i.log" 2>&1 &
  PIDS+=($!)
  echo "server $i: gpu ${GPU_LIST[$i]} port $port (log $OUT/server_$i.log)"
done
for i in "${!GPU_LIST[@]}"; do
  port=$((BASE_PORT + i))
  until curl --max-time 5 -sf -o /dev/null "http://localhost:$port/health"; do
    kill -0 "${PIDS[$i]}" 2>/dev/null || { echo "server $i ended, see $OUT/server_$i.log" >&2; exit 1; }
    (( SECONDS < 1800 )) || { echo "server startup timed out" >&2; exit 1; }
    sleep 2
  done
  echo "server $i ready"
done

# 2. the simulators: shard j of N x SIMS talks to server j / SIMS
SHARD_PIDS=()
for ((j = 0; j < N * SIMS; j++)); do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $VLA_EVAL run -c "$ROOT/configs/robomme.yaml" --yes --render cpu --no-record-video \
      "${FIELDS[@]}" --server-url "ws://localhost:$((BASE_PORT + j / SIMS))" \
      --output-dir "$OUT/results" --eval-id "$ID" --shard-id "$j" --num-shards $((N * SIMS)) \
      >> "$OUT/results/shard$j.log" 2>&1 &
  SHARD_PIDS+=($!); sleep 1
done
echo "$((N * SIMS)) simulators on $N server(s) -> $OUT/results"
fail=0
for p in "${SHARD_PIDS[@]}"; do wait "$p" || fail=1; done

# 3. per-task success rates
$PY "$ROOT/scripts/aggregate_results.py" "$OUT/results" --json "$OUT/results.json" --eval-id "$ID" --tasks "$TASKS" --episodes "$EPISODES" --expect-episodes $((EPISODES * NT)) || fail=1
echo "done: $OUT (exit $fail)"
exit $fail
