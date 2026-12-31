# WoRV-0-9B · LIBERO and LIBERO-PRO

Run from the repository root on Linux x86-64 with [uv](https://docs.astral.sh/uv/), Docker and a CUDA GPU. The model server and evaluation client run on the host with Python 3.12. vla-eval runs the simulator in its LIBERO or LIBERO-PRO image with CPU rendering.

## 1. Start the server

```bash
uv run bash scripts/serve_libero.sh --args.trace_dir runs/libero-traces
```

Wait for the server to listen on port 8000. Set `MODEL` to a local WoRV-0-9B checkpoint with MTP weights for offline use. The reference run used one H100.

## 2. Run a task

In a second terminal, run the first Object task. On first use, uv downloads the TOPPRA wheel for the simulator’s Python 3.11. You only need Python 3.12 on the host. The harness pulls the image and mounts TOPPRA and the WoRV-0 adapter read-only.

```bash
uv run python scripts/eval_libero.py \
    --suite object --task 0 --out runs/libero-object
```

For a position perturbation, keep the server running and use the same client terminal. The LIBERO-PRO image includes the [official task files and initial states](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro).

```bash
uv run python scripts/eval_libero.py \
    --suite object --perturbation swap --task 0 --out runs/pro-object-swap
```

Use a fresh `--out` directory per run. The client prints successes and writes harness results under `records/`. Server traces contain the full conversation.

- `--suite` accepts `spatial`, `object`, `goal` or `10`.
- Omit `--task` for all ten tasks. Set `--episodes 50` for all initial states per task.
- PRO supports `swap` (position), `object`, `lan` (language) and `task` (goal). It reads the instruction from the perturbed task file.

The [adapter](../worv0/libero/benchmark.py) sends the current agent and wrist views at each decision. The agent view is 640 × 640 for Object and LIBERO-10, and 256 × 256 otherwise. The wrist view is always 256 × 256. The executor converts Adaptive Keyposes to 20 Hz OSC commands. Reaching the step limit alone counts as failure.
