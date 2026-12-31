# WoRV-0-9B · RoboMME

## Setup

- [uv](https://docs.astral.sh/uv/) installs Python 3.12 and the pinned environment (vLLM 0.36.0, vla-eval 0.11.0).
- An NVIDIA GPU for the model server: the bf16 weights take 18 GB and the rest of the card holds the conversations' KV cache. We used 32 simulators per server.
- Docker, for the RoboMME simulator image (evaluation only; the simulators render on the CPU).

```bash
git clone https://github.com/worv-ai/WoRV-0 && cd WoRV-0
uv sync
```

The evaluation harness is [vla-eval](https://github.com/worv-ai/vla-evaluation-harness-public). Pull the RoboMME simulator image before launching a run.

```bash
docker pull ghcr.io/worv-ai/vla-evaluation-harness-public/robomme:0.11.0
```

## One episode

```bash
bash scripts/eval_robomme.sh --gpus 0 --sims-per-gpu 1 --tasks MoveCube --episodes 1 --out runs/smoke
```

Inspect `runs/smoke/results.json` and the model responses in `runs/smoke/traces/`.
Use a fresh output directory when changing the checkpoint, tasks, episode count or speculative decoding. A matching run resumes its queue. Use a new directory if you replace weights at the same path.

## Full test split

```bash
bash scripts/eval_robomme.sh --gpus 0 --sims-per-gpu 32 --out runs/full
```

The launcher starts one server per GPU. All simulators pull from a shared queue of 800 episodes.
Allow about one hour on one H100, or under 30 minutes on eight with `--gpus 0,1,2,3,4,5,6,7`.
The launcher writes aggregate scores to `runs/full/results.json`.

## Protocol and reproducibility

Nine runs with vLLM 0.34.0, vla-eval 0.9.0 and the Hub checkpoint (eight H100s, 32 simulators each) gave **92.62%** on average (739 to 745 of 800 per run, standard deviation 0.26 points; 6,669 of 7,200 pooled), against the report's 93.1% (745 of 800). Decoding is greedy and 764 of the 800 episodes end the same way in all nine runs; the rest differ with batching. An episode whose conversation passes the server's context (131,072 tokens; at most two per run) is recorded as an error and counted as a failure.

The protocol is RoboMME's official one: the test split, joint-angle actions, at most 1,300 steps, the conditioning video on the first observation and no subgoal annotations. Decoding is greedy. `--spec-tokens 3` turns on speculative decoding with the multi-token-prediction layer; the reported result was measured without it.

## Manual launch

The RoboMME server uses 224 × 224 frames, a 131,072-token context and up to 900 output tokens per turn.

The policy runs as a model server that the harness queries at every 20 Hz control step. `worv0/robomme/server.py` holds one vLLM engine for all the simulators connected to it: it answers most steps from the executor's running plan and calls the model only when a turn is due (about 33 turns an episode).

```bash
# 1. start the server
uv run python -m worv0.robomme.server --model worv-ai/WoRV-0-9B --port 8000

# 2. in another shell, run the 16 tasks (50 test episodes each, one simulator)
uv run vla-eval run -c configs/robomme.yaml --render cpu --no-record-video --output-dir runs/manual
uv run scripts/aggregate_results.py runs/manual      # per-task and per-suite success rates
```
