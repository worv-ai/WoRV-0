"""Serve WoRV-0 for closed-loop RoboMME evaluation."""

from __future__ import annotations

import argparse
import io
import json
import logging
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from worv0.robomme import episode as E

STICK_TASKS = {"PatternLock", "RouteStick"}  # RoboMME's tasks on the stick robot
SIZE = 224


def frame(img: np.ndarray) -> Image.Image:
    """As the training frames: resized to 224 px (bicubic) through JPEG q90."""
    im = Image.fromarray(np.asarray(img, dtype=np.uint8)).resize((SIZE, SIZE), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def served(o, t0: float) -> dict:
    """One model call's record in an episode's trace."""
    return {"prompt_tokens": len(o.prompt_token_ids or []), "cached_tokens": o.num_cached_tokens or 0,
            "s": round(time.monotonic() - t0, 2)}  # fmt: skip


def make_server(args):
    from vla_eval.model_servers.daemons import DaemonModelServer
    from vla_eval.specs import IMAGE_RGB, LANGUAGE, RAW
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams

    class WoRV0Server(DaemonModelServer):
        def __init__(self):
            # One mailbox per episode.
            super().__init__(backlog=8)
            ea = AsyncEngineArgs(
                model=str(args.model),
                dtype="bfloat16",
                # Reserve context for the demonstration and live frames.
                max_model_len=131072,
                limit_mm_per_prompt={"image": 2000},
                mm_processor_kwargs={"size": {"shortest_edge": SIZE * SIZE, "longest_edge": SIZE * SIZE}},
                gpu_memory_utilization=args.gpu_mem,
                tensor_parallel_size=args.tp,
                enable_prefix_caching=True,
                max_num_batched_tokens=16384,  # a whole prompt (~3k tokens with its images) in one prefill step
                disable_log_stats=False,  # throughput and, with a drafter, its acceptance in the server log
                speculative_config=(
                    {"method": "mtp", "num_speculative_tokens": args.spec_tokens} if args.spec_tokens else None
                ),
            )
            self.engine = AsyncLLMEngine.from_engine_args(ea)
            self.sp = SamplingParams(temperature=args.temperature, max_tokens=900, stop=["<|im_end|>"])
            self.eps: dict[str, tuple] = {}  # episode id -> (its state, its task), until finish_episodes
            self.out = Path(args.trace_dir) if args.trace_dir else None
            self.templates = E.load_templates(args.templates or None)

        async def generate(self, prompt: str, mm: list) -> tuple[str, dict]:
            final, t0 = None, time.monotonic()
            async for o in self.engine.generate(
                {"prompt": prompt, "multi_modal_data": {"image": mm}}, self.sp, uuid.uuid4().hex
            ):
                final = o
            return final.outputs[0].text, served(final, t0)

        def first(self, obs: dict, task: dict) -> E.Episode:
            ep = E.Episode(
                self.templates[task["env_id"]], obs.get("task_description", ""), task.get("env_id") in STICK_TASKS
            )
            joints = [float(v) for v in np.asarray(obs["states"]).reshape(-1)[:8]]
            video = [frame(f) for f in obs.get("video_history") or []]
            wrist = [frame(w) for w in obs.get("wrist_video_history") or []] or None
            E.start(ep, video, wrist, joints)
            return ep

        async def turn_text(self, ep: E.Episode) -> str:
            """The model's turn on the conversation so far."""
            prompt, mm = E.prompt_at(ep)
            text, call = await self.generate(prompt, mm)
            ep.served.append({"tick": ep.ticks[-1]["tick"], **call})
            return text

        async def step(self, ep: E.Episode, obs: dict, k: int) -> list[float]:
            """Generate only when the executor requests a decision."""
            joints = [float(v) for v in np.asarray(obs["states"]).reshape(-1)[:8]]
            K = ep.demo_steps + int(obs.get("step", k))
            g = 0.0 if ep.stick else float(np.clip(joints[7] / 0.04, 0.0, 1.0))
            ep.finger += [g] * max(0, K + 1 - len(ep.finger))
            if K >= ep.next_decision and K % ep.tmpl.rates.row_steps == 0:
                if ep.ak4 is None:
                    E.ak4_start(ep, joints)
                if ep.ak4.due():
                    while ep.watch_pending:
                        E.add_tick(ep, ep.watch_pending.pop(0), joints, at_decision=False, turn="watch")
                        ep.ticks[-1]["out"] = E.watch_out(await self.turn_text(ep))
                    images = obs.get("images", {})
                    ep.frames[K] = (frame(images["agentview"]), frame(images.get("wrist", images["agentview"])))
                    first = bool(ep.ticks) and ep.ticks[-1].get("turn") == "watch"
                    ep.ak4_report = ep.ak4.report()
                    E.add_tick(ep, K, joints, at_decision=not first and bool(ep.ticks))
                    E.ak4_act(ep, await self.turn_text(ep))
            if ep.ak4 is not None:
                return E.ak4_command(ep, joints)
            # Hold the initial pose during the demonstration.
            if ep.last_command is None:
                ep.last_command = joints[:7] if ep.stick else [*joints[:7], 1.0]
            return ep.last_command

        async def run(self, ectx) -> None:
            """Process the demonstration before live control."""
            task = ectx.episode.config.get("task", {}) or {}
            ep = None
            async for req in ectx.observations():
                if ep is None or req.row.is_first:
                    ep = self.first(req.obs, task)
                    self.eps[ectx.episode.episode_id] = (ep, task)
                cmd = await self.step(ep, req.obs, req.row.step)
                await req.reply({"actions": np.asarray(cmd, dtype=np.float32)})

        def finish_episodes(self, rows, results) -> None:
            for e, result in zip(rows.episodes, results, strict=True):
                ep, task = self.eps.pop(e.episode_id, (None, {}))
                if ep is None or self.out is None:
                    continue
                self.out.mkdir(parents=True, exist_ok=True)  # the conversation as it stood, its images left out
                rec = {"instruction": ep.instruction, "result": result, "task": task, "ticks": ep.ticks,
                       "demo_steps": ep.demo_steps, "model": str(args.model), "served": ep.served}  # fmt: skip
                (self.out / f"{e.episode_id}.json").write_text(json.dumps(rec, default=str))

        def get_action_spec(self):
            return {"action": RAW}

        def get_observation_spec(self):
            return {"agentview": IMAGE_RGB, "wrist": IMAGE_RGB, "language": LANGUAGE}

        def get_observation_params(self):
            return {"send_wrist_image": True, "send_video_history": True, "send_state": True, "send_subgoal": False}

    return WoRV0Server()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="worv-ai/WoRV-0-9B", help="a Hugging Face id or a local checkpoint directory")
    ap.add_argument("--host", default="127.0.0.1", help="bind address for the model server")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tp", type=int, default=1, help="tensor-parallel GPUs of the engine")
    ap.add_argument("--trace-dir", default="", help="write each episode's conversation here (<episode id>.json)")
    ap.add_argument("--temperature", type=float, default=0.0)  # 0: greedy
    ap.add_argument("--spec-tokens", type=int, default=0, help="MTP draft tokens per step (0: off)")
    ap.add_argument("--gpu-mem", type=float, default=0.85, help="vLLM's share of the GPU's memory")
    ap.add_argument("--templates", default="", help="per-task templates (default: the packaged templates.json)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    from vla_eval.model_servers.serve import serve

    serve(make_server(args), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
