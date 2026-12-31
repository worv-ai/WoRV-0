# WoRV-0-9B-Base · Visual question answering

[WoRV-0-9B-Base](https://huggingface.co/worv-ai/WoRV-0-9B-Base) answers questions about images and video. For pointing questions it returns coordinates on a 0–1000 image grid.

With [uv](https://docs.astral.sh/uv/) and a CUDA GPU, run this from the repository root. Replace `scene.jpg` with a local image. If you reuse a GPU, stop the control server and wait for its workers to release GPU memory first.

```bash
UV_PROJECT_ENVIRONMENT=.venv-base uv run --only-group base python scripts/ask.py scene.jpg "Point to the mug's handle."
```

The [example](../scripts/ask.py) uses Transformers with thinking disabled. Pass `--model PATH` for a local checkpoint.
