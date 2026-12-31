from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import io
import json
import logging
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import anyio
from PIL import Image
from vla_eval import columns
from vla_eval.model_servers.base import ModelServer, Rows
from vla_eval.specs import LANGUAGE, RAW, DimSpec
from vla_eval.types import Batch, EpisodeResult

from worv0.ak4 import turn_regex
from worv0.stream import ASSISTANT, stream_text

from .mind2act.overflow import window

logger = logging.getLogger(__name__)

SIZE = 224
EPISODE = re.compile(r"[A-Za-z0-9_-]{1,128}")


def _image_size(row: dict, cam: str) -> tuple[int, int]:
    """Return the camera input size in pixels (width, height)."""
    v = (row.get("image_size") or {}).get(cam, 224)
    return (int(v), int(v)) if isinstance(v, (int, float)) else (int(v[0]), int(v[1]))


def image_tokens(size) -> int:
    """Count visual tokens after patch merging."""
    w, h = (size, size) if isinstance(size, (int, float)) else size
    return (int(w) // 32) * (int(h) // 32) + 2


def _jpeg(v: Any) -> bytes:
    return v if isinstance(v, (bytes, bytearray, memoryview)) else base64.b64decode(v)


class Stream:
    """One episode's stream: the training row and its images by (frame, camera)."""

    def __init__(self, name: str, req: dict, max_pixels: int):
        for cam, v in (req.get("image_size") or {}).items():
            w, h = (v, v) if isinstance(v, (int, float)) else (v[0], v[1])
            if not (0 < int(w) and 0 < int(h) and int(w) * int(h) <= max_pixels):
                raise ValueError(f"image_size {cam}: {v} outside 1..{max_pixels} pixels")
        self.row = {
            "episode": name,
            "system": req.get("system"),
            "instruction": req["instruction"],
            "cameras": req["cameras"],
            **({"image_size": req["image_size"]} if req.get("image_size") else {}),
            "ticks": [],
        }
        self.images: dict[tuple[int, str], Image.Image] = {}
        self.n = 0  # frames received: a frame's key unless it carries "step"
        self.prefix = (0, 0, 0)  # segment start, counted characters, text tokens

    def keys(self, req: dict) -> list:
        """List frame keys without advancing the stream."""
        out = [f.get("step", self.n + i) for i, f in enumerate(req["frames"])]
        for k in out:
            if any(o == k for (o, _) in self.images) or out.count(k) > 1:
                raise ValueError(f"{self.row['episode']}: frame {k} sent twice")
        return out

    def decode(self, req: dict, keys: list) -> dict:
        """Resize images to each camera’s training resolution."""
        out = {}
        for k, f in zip(keys, req["frames"]):
            for cam, data in f["images"].items():
                wh = _image_size(self.row, cam)
                im = Image.open(io.BytesIO(_jpeg(data))).convert("RGB")
                out[(k, cam)] = im if im.size == wh else im.resize(wh, Image.BICUBIC)
        return out

    def add(self, req: dict, keys: list, images: dict, out: str = "", owner: str | None = None) -> None:
        self.images.update(images)
        self.n += len(keys)
        obs = [{"obs": k, "t": f["t"]} for k, f in zip(keys, req["frames"])]
        tick = {"tick": req["tick"], "obs": obs, "state": req["state"], "out": out.strip(), "target": None}
        self.row["ticks"].append({**tick, "owner": owner} if owner else tick)

    def mark(self) -> tuple:
        return len(self.row["ticks"]), self.n, set(self.images), self.prefix, len(self.row.get("served", []))

    def rollback(self, mark: tuple) -> None:
        """Back to ``mark``: an observation that failed leaves no trace in the stream."""
        ticks, self.n, keep, self.prefix, served = mark
        if "served" in self.row:
            del self.row["served"][served:]
        del self.row["ticks"][ticks:]
        for k in set(self.images) - keep:
            del self.images[k]

    def prompt(self, tokenizer=None, budget: int = 0, keep: int = 0) -> dict:
        """Reserve space for a full reply before generation."""
        start, offset, tokens = self.prefix
        end = len(self.row["ticks"])
        while True:
            row = window(self.row, start, end, keep) if start else self.row
            text, imgs = stream_text(row, upto=len(row["ticks"]) - 1)
            if not keep:
                break

            # Count new tokens from the last special-token boundary.
            header = len(text) - len(ASSISTANT)
            tokens += len(tokenizer.encode(text[offset:header], add_special_tokens=False))
            size = tokens + len(tokenizer.encode(ASSISTANT, add_special_tokens=False))
            if imgs:
                extra = sum(image_tokens(_image_size(row, c)) - 3 for c in row["cameras"])
                size += extra * (len(imgs) // len(row["cameras"]))
            if size <= budget:
                self.prefix = (start, header, tokens)
                break
            if start == end - 1:
                raise ValueError(f"tick {end - 1}: {size} tokens exceed prompt budget {budget} after compaction")
            start, offset, tokens = end - 1, 0, 0
        mm = [self.images[k] for k in imgs]
        return {"prompt": text, "multi_modal_data": {"image": mm}} if mm else {"prompt": text}


class EngineThread:
    """Run the async vLLM engine on a dedicated thread."""

    def __init__(self, make, sampling):
        self.loop = asyncio.new_event_loop()
        self.sp = sampling
        ready: concurrent.futures.Future = concurrent.futures.Future()

        def run():
            asyncio.set_event_loop(self.loop)

            async def create():
                return make()  # Create the engine inside its event loop.

            try:
                self.engine = self.loop.run_until_complete(create())
            except BaseException as exc:  # noqa: BLE001 - re-raised on the caller's thread
                ready.set_exception(exc)
                return
            ready.set_result(None)
            self.loop.run_forever()

        threading.Thread(target=run, name="vllm", daemon=True).start()
        ready.result()

    async def _generate(self, inputs: dict) -> tuple[str, dict]:
        t0, text, o = time.monotonic(), "", None
        async for o in self.engine.generate(inputs, self.sp, uuid.uuid4().hex):
            text = o.outputs[0].text
        prompt = len(o.prompt_token_ids or []) if o is not None else 0
        cached = (o.num_cached_tokens or 0) if o is not None else 0
        return text, {"prompt_tokens": prompt, "cached_tokens": cached, "s": round(time.monotonic() - t0, 2)}

    async def generate(self, inputs: dict) -> tuple[str, dict]:
        """Return generated text and per-call inference metrics."""
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(self._generate(inputs), self.loop))


GRAMMARS = {"ak4": turn_regex(2)}


class ControlServer(ModelServer):
    """Serve robot control turns. On overflow, retain memory and the last overflow_keep turns."""

    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        gpu_mem: float = 0.85,
        tp: int = 1,
        spec_tokens: int = 0,
        max_model_len: int = 262144,
        max_pixels: int = 640 * 480,
        max_tokens: int = 8192,
        trace_dir: str | None = None,
        act_grammar: str | None = None,
        overflow_keep: int = 0,
    ) -> None:
        super().__init__()
        self.model, self.temperature, self.gpu_mem, self.tp = model, temperature, gpu_mem, tp
        self.spec_tokens, self.max_model_len, self.max_pixels = spec_tokens, max_model_len, max_pixels
        self.max_tokens = max_tokens
        self.trace_dir = Path(trace_dir) if trace_dir else None
        if act_grammar not in (None, "", *GRAMMARS):
            raise ValueError(f"act_grammar {act_grammar!r}: one of {sorted(GRAMMARS)} or none")
        self.act_grammar = act_grammar or None
        self.streams: dict[int, Stream] = {}  # by row id
        self.names: dict[int, str] = {}  # by row id: the trace name of its episode
        self.scopes: dict[int, anyio.CancelScope] = {}  # by row id: its tick in flight
        self._tg = None

        if overflow_keep < 0 or (overflow_keep and not 0 < max_tokens < max_model_len):
            raise ValueError("overflow_keep must be nonnegative and leave a positive prompt budget")
        self.overflow_keep = overflow_keep
        if overflow_keep:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.engine = self._make_engine()

    def _make_engine(self):
        from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams

        args = AsyncEngineArgs(
            model=self.model,
            dtype="bfloat16",
            max_model_len=self.max_model_len,
            limit_mm_per_prompt={"image": 8000},  # long CP streams pass 2,000 frames; the context should bind
            # Keep the per-camera input resolution.
            mm_processor_kwargs={"size": {"shortest_edge": SIZE * SIZE, "longest_edge": self.max_pixels}},
            gpu_memory_utilization=self.gpu_mem,
            tensor_parallel_size=self.tp,
            enable_prefix_caching=True,
            mm_processor_cache_gb=32,
            max_num_batched_tokens=16384,
            disable_log_stats=False,
            speculative_config=(
                {"method": "mtp", "num_speculative_tokens": self.spec_tokens} if self.spec_tokens else None
            ),
        )
        so = None
        if self.act_grammar:
            from vllm.sampling_params import StructuredOutputsParams

            so = StructuredOutputsParams(regex=GRAMMARS[self.act_grammar])
        sp = SamplingParams(
            temperature=self.temperature, max_tokens=self.max_tokens, stop=["<|im_end|>"], structured_outputs=so
        )
        return EngineThread(lambda: AsyncLLMEngine.from_engine_args(args), sp)

    def get_action_spec(self) -> dict[str, DimSpec]:
        return {"text": DimSpec("text", 1, "worv0_turn_text", description="act: Adaptive Keypose, per arm")}

    def get_observation_spec(self) -> dict[str, DimSpec]:
        return {
            "frames": DimSpec("frames", 1, "jpeg_base64_per_camera", description="Time-stamped frames"),
            "state": RAW,
            "instruction": LANGUAGE,
        }

    async def on_serve_start(self, tg) -> None:
        await super().on_serve_start(tg)
        self._tg = tg

    async def on_episode_start(self, rows: Rows) -> dict[int, Exception] | None:
        for r in rows:
            self.streams.pop(r.id, None)
            self.names.pop(r.id, None)
        return None

    async def on_observation(self, obs: Batch, rows: Rows) -> None:
        assert self._tg is not None, "serve_async calls on_serve_start first"
        for i, o in enumerate(columns.split(obs, len(rows))):
            self._tg.start_soon(self._tick, o, rows.take([i]))

    async def on_episode_end(self, rows: Rows, results: list[EpisodeResult]) -> None:
        for r in rows:
            scope = self.scopes.pop(r.id, None)
            if scope is not None:  # its generation is aborted in vLLM
                scope.cancel()
            st, name = self.streams.pop(r.id, None), self.names.pop(r.id, None)
            if st is not None and self.trace_dir is not None:
                self.trace_dir.mkdir(parents=True, exist_ok=True)
                (self.trace_dir / f"{name}.json").write_text(json.dumps(st.row))

    async def _tick(self, req: dict, row: Rows) -> None:
        """Append completed steps and generate the next turn."""
        if "frames" not in req or "state" not in req:  # the expert driver: nothing to answer
            await self.send_action(row, {"text": [""]})
            return
        rid = int(row.ids[0])
        st, mark = None, None
        with anyio.CancelScope() as scope:
            self.scopes[rid] = scope
            try:
                st = self.streams.get(rid)
                if st is None:
                    name = str(req.get("episode") or row[0].episode.episode_id)
                    if not EPISODE.fullmatch(name):
                        raise ValueError("episode: letters, digits, _ and - only")
                    st = Stream(name, req, self.max_pixels)  # validates image_size before any state is kept
                    if self.overflow_keep:
                        task = (row[0].episode.config or {}).get("task")
                        if isinstance(task, dict) and task.get("name"):
                            st.row["task"] = task["name"]
                    self.streams[rid], self.names[rid] = st, name
                mark = st.mark()
                for ex in [*(req.get("executed") or []), req]:
                    keys = st.keys(ex)
                    images = await anyio.to_thread.run_sync(st.decode, ex, keys)
                    if ex is req:
                        st.add(ex, keys, images)
                    else:
                        st.add(ex, keys, images, ex["out"], ex.get("owner", "expert"))
                if self.overflow_keep:
                    inputs = await anyio.to_thread.run_sync(
                        st.prompt, self.tokenizer, self.max_model_len - self.max_tokens, self.overflow_keep
                    )
                else:
                    inputs = st.prompt()
                text, served = await self.engine.generate(inputs)
                if self.overflow_keep:
                    served["window_start"] = st.prefix[0]
                st.row["ticks"][-1]["out"] = text.strip()
                st.row.setdefault("served", []).append({"tick": req["tick"], **served})  # trace only: eviction shows
                await self.send_action(row, {"text": [text]})
            except Exception as exc:
                logger.exception("tick failed")
                if mark is not None:
                    st.rollback(mark)
                await self.send_error(row, exc)
            finally:
                if self.scopes.get(rid) is scope:
                    del self.scopes[rid]


def main() -> None:
    from vla_eval.model_servers.serve import run_server

    run_server(ControlServer)


if __name__ == "__main__":
    main()
