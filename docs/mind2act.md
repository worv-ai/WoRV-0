# WoRV-0 on Mind2Act World

Run a public Clean validation layout with the [WoRV-0-9B checkpoint](https://huggingface.co/worv-ai/WoRV-0-9B).
Start both commands from the WoRV-0 repository root. The model and simulator use separate environments and GPUs. The scorer runs inside the benchmark’s Isaac Sim environment.
Use a trusted network for the model server.

## 1. Start inference

```bash
CUDA_VISIBLE_DEVICES=0 uv run bash scripts/serve_mind2act.sh
```

Set `MODEL` to a local copy of the full checkpoint for offline use. Include the MTP weights.
Wait for the server to listen on port 8000. The server uses greedy decoding, three speculative tokens,
a 278,192-token context and an 8,192-token response limit. On overflow it rebuilds the prompt with
the ten most recent turns and earlier memory entries.

## 2. Run the simulator

In another shell, activate a working [Mind2Act World v1.0.8](https://github.com/Mind2Act-Benchmark/Mind2Act_World/tree/v1.0.8#-quick-start)
Python 3.11 environment with Isaac Sim 5.1, the benchmark installed with its Isaac dependencies, and
`ffmpeg` on PATH. Install the adapter dependencies in a dedicated copy of that environment.

```bash
uv pip install --python "$VIRTUAL_ENV/bin/python" --group mind2act
```

Follow the benchmark quick start to unpack the [development assets](https://huggingface.co/datasets/Mind2Act-World/mind2act-dev-assets/tree/release-v1.0.2/release-v1.0.2).
Use the official `shared/robots/x5/X5A.urdf` from the robot assets. The adapter checks its SHA-256 against the benchmark.
Set `X5_URDF` to this file. Set `E2_ROOT` and `M1_ROOT` to the respective Clean validation directories
containing `specs/` (E2 uses `runtime/`, M1 uses `payload/`). Use a fresh output directory per trial.
The server listens on localhost by default. For a separate simulator host, set `HOST` to the server’s private IP and pass that address to `--server`.

## 3. Check a short episode

In E2, the robot reads an expression and enters the answer on a keypad.
This layout took 11 model calls and scored 100 in the reference run.

```bash
python scripts/eval_mind2act.py \
  --server ws://127.0.0.1:8000 --gpu 1 \
  --urdf "$X5_URDF" --asset-root "$E2_ROOT" \
  --spec "$E2_ROOT/specs/easy/VAL-E2-easy-00d8ac3b74a17ddb.json" \
  --capture-subframes 1 --require-success --out runs/m2a-e2
```

With `--require-success`, a valid rollout that fails the task exits nonzero. Omit this flag to record
the outcome of an arbitrary layout. Invalid runs, missing commands and mismatched capture settings
always fail. Inspect `result.json` for the verdict, `policy_log.jsonl` for generated turns and
`ak4_commands.npz` for the 30 Hz targets in the episode directory.

## 4. Check a longer dual-arm episode

```bash
python scripts/eval_mind2act.py \
  --server ws://127.0.0.1:8000 --gpu 1 \
  --urdf "$X5_URDF" --asset-root "$M1_ROOT" \
  --spec "$M1_ROOT/specs/easy/VAL-M1-easy-47cd6dcf004bfa21.json" \
  --capture-subframes 1 --require-success --out runs/m2a-m1
```

For M1, compare `score_components.route` with `score_components.expected_route` in `result.json`.
The reference rollout completed D → C → A → B. We also observed runs where the policy picked the
workpiece back up with the right arm after C and failed to reach A. Inspect the commands and
execution feedback around the handover if the route stops early.

Both examples request the report's one RTX subframe per capture. Omitting `--capture-subframes`
keeps the upstream default of two. This changes the rendered observations while preserving the
physics budget and scoring rules. Before comparing runs, check `spec.json`, `run-budget.json`
and `runtime-receipt.json`. Greedy decoding does not guarantee identical trajectories across GPUs.

### Public-layout checks

We ran the two E2 easy layouts that come first in filename order on H100s with one subframe.
Both matched the validation scores (100 for `00d8ac3b74a17ddb` and 15 for `0532f564e0d49efa`).
The M1 layout above was more sensitive to the run settings.

| M1 score | 1 subframe | 2 subframes |
|---|---:|---:|
| L40S | 100 | 7.5 |
| H100 | 7.5 | 100 |

Each cell is one rollout with one GPU for inference and another of the same type for simulation.
Both successful runs took 161 calls and 5,791 physics steps. These checks do not establish a
preferred setting for either GPU. Keep the rendering setting fixed across an evaluation.

## Evaluation protocol

The adapter reads robot mounts and camera calibration from the simulator and requests both wrist views.
The model receives the instruction, head and wrist images, proprioception and execution feedback.
The X5 executor converts each response into six joint targets per arm and two gripper openings.
It requests the next response at a decision event or the model's deadline.
The benchmark handles physics, termination and scoring.

The command uses the official end-to-end budgets. Table 4 used a local build based on v1.0.8
with one RTX subframe per capture and a four-hour wall allowance. The simulation step budget was unchanged.
Two of the 900 Clean validation layouts were stopped after about three hours and scored zero.
Both capture settings use the standard two-hour wall limit.

## X5 collision geometry

The executor uses two sets of samples derived from the X5 collision meshes, in meters in each link's frame.
`x5_link_points.json` contains 48 points per link for links 2–5. The inter-arm check combines them with
hand and finger samples. `x5_self_points.npz` stores denser samples on a 4 mm grid for the base, links
and camera assembly. The self-collision check compares non-adjacent links. Neither check models scene obstacles.
