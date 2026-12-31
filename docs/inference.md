# WoRV-0-9B · Robot control

For visual question answering with WoRV-0-9B-Base, see [Base inference](base.md).

Install [uv](https://docs.astral.sh/uv/) and use a CUDA GPU with room for the 18 GB model and its KV cache.
Run from the repository root.

For standalone inference, launch vLLM's OpenAI-compatible server with the image size limits below. The checkpoint's multi-token prediction layer drafts up to three tokens per step.

```bash
VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 uv run vllm serve worv-ai/WoRV-0-9B \
  --max-model-len 278192 \
  --limit-mm-per-prompt '{"image": 8000}' \
  --mm-processor-kwargs '{"size": {"shortest_edge": 50176, "longest_edge": 409600}}' \
  --enable-prefix-caching \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
```

- The 278,192-token context exceeds the base model's 262,144 positions, so the command sets `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`.
- Send frames at their training resolution. For RoboMME, use 224 × 224. For LIBERO, use a 640 × 640 agent view on LIBERO-Object and LIBERO-10 and 256 × 256 on other suites. Use a 256 × 256 wrist view throughout LIBERO. The processor limits preserve these sizes and prevent upscaling of 224 × 224 frames.
- For standalone inference, use greedy decoding (temperature 0), stop at `<|im_end|>`, and allow up to 8,192 tokens per turn.

For closed-loop evaluation, use the benchmark launchers for [LIBERO and LIBERO-PRO](libero.md), [RoboMME](robomme.md) or [Mind2Act World](mind2act.md). Each configures its own context and image limits.

Keep each episode in one conversation to reuse the cached prefix, including earlier frames. Each control turn's user message carries the newest frames, the measured state and what the last command did, and the response ends with one Adaptive Keypose command, for example

```text
plan: pick up the green cube for the first time
front [{"point_2d": [668, 304]}] h=2 t=(h-Cz)/dz=52.84 C+t*d=(49.34 17.75 2)
act: ak4 49.4 17.7 15.0 0.878 0.479 0.000 0.479 -0.878 0.000 stop @auto|49.4 17.7 2.0 = stop @auto g0.00 wait grip|49.4 17.7 15.0 = stop @auto ; next 20
```

The command specifies an approach, a grasp and a lift. Coordinates are in centimeters in the robot base frame. `next 20` requests another decision within 20 control steps.

See the [RoboMME server](../worv0/robomme/server.py) for the complete loop, including the [conversation](../worv0/stream.py), [state](../worv0/prompt.py), [command format](../worv0/ak4.py), [executor](../worv0/executor) and [task prompts](../worv0/robomme/templates.json).
