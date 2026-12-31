"""Run the Mind2Act World scorer with a vla-eval policy connection."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import queue
import socket
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from vla_eval import columns
from vla_eval.benchmarks.base import VectorStepBenchmark
from vla_eval.recording import EpisodeRecorder
from vla_eval.runners.base import EnvUnusableError, EpisodeSkipped
from vla_eval.specs import LANGUAGE, RAW, DimSpec
from vla_eval.types import Batch, EpisodeResult, Task


def succeeded(result: dict) -> bool:
    """Read the benchmark verdict from result.json."""
    success = (result.get("score_components") or {}).get("success")
    return bool(success) if success is not None else result.get("score") == 100.0


logger = logging.getLogger(__name__)

BRIDGE = "worv0.mind2act.benchmark:bridge"
MAX_STEPS = 100_000  # Fallback request limit.


class _Kit:
    """Run Kit calls on one thread per process."""

    app: Any = None
    thread: threading.Thread | None = None
    jobs: queue.Queue = queue.Queue()
    episode: Any = None
    episodes = 0  # started in this Kit
    cache_lock: Any = None
    settings: dict = {}  # carb settings as Kit started with them
    task: str | None = None  # the one task this Kit runs

    @classmethod
    def run(cls, fn) -> None:
        if cls.thread is None:

            def loop():
                while True:
                    cls.jobs.get()()

            cls.thread = threading.Thread(target=loop, name="mind2act-kit", daemon=True)
            cls.thread.start()
        cls.jobs.put(fn)


class _App:
    """Keep Kit alive across episodes."""

    def __init__(self, app):
        self._app = app

    def close(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        return getattr(self._app, name)


class _Episode:
    def __init__(self, layout: str, spec: str, asset_root: str, out: Path, driver: str):
        self.layout, self.spec, self.asset_root, self.out, self.driver = layout, spec, asset_root, out, driver
        self.to_env: queue.Queue = queue.Queue()
        self.from_env: queue.Queue = queue.Queue()
        self.dir: Path | None = None
        self.stopped = False  # vla-eval ended it: the driver's requests return at once
        self.done = threading.Event()  # the worker returned
        self.error: str | None = None
        self.result: dict | None = None
        self.timing: dict = {}
        self.reported = False  # False if the harness dropped the episode.
        self.started = False  # Retry failures before the first observation.


class Bridge:
    """Forward simulator requests to the policy."""

    def __init__(self, config: dict):
        from .policy import WorvPolicy

        self._ep = _Kit.episode
        self._driver = WorvPolicy(config, self._exchange)

    def __getattr__(self, name):  # Delegate capability checks.
        driver = self.__dict__.get("_driver")
        if driver is None:
            raise AttributeError(name)
        return getattr(driver, name)

    def reset(self, seed):
        return self._driver.reset(seed)

    _tail = False  # Recording can continue after the harness stops reading.

    def task_completed(self, tick, score):
        self._tail = True
        completed = getattr(self._driver, "task_completed", None)
        if callable(completed):
            completed(tick, score)

    def act(self, obs):
        return self._driver.act(obs)

    def close(self):
        return self._driver.close()

    def _exchange(self, obs: dict) -> str:
        if self._tail or self._ep.stopped:
            return ""
        self._ep.from_env.put({**obs, "executed": []})
        reply = self._ep.to_env.get()
        if reply is None:  # the harness ended the episode (max_steps, a server error)
            from mind2act_eval.contracts import PolicyStop

            self._ep.stopped = True
            raise PolicyStop("harness", "the episode was ended by vla-eval")
        return str(reply.get("text", ""))


def bridge(config):
    return Bridge(config)


def _first_start(ep: _Episode, gpu: int, cache_root: Path, viewport: list[int] | None, zero_delay: bool) -> None:
    """Apply worker settings before starting Kit."""
    import isaacsim
    from isaacsim import SimulationApp as real
    from mind2act_eval.episode_storage import cache_use_lock, node_cache

    home = ep.out / ".kit" / f"{socket.gethostname()}-{os.getpid()}"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    for key, relative in (("TMPDIR", "tmp"), ("XDG_CACHE_HOME", "cache"), ("PYTHONPYCACHEPREFIX", "cache/pycache")):
        (home / relative).mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(home / relative)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    cache = node_cache(home, fallback_root=cache_root)  # M2A_CACHE_ROOT, else beside the runs
    _Kit.cache_lock = cache_use_lock(cache)
    _Kit.cache_lock.__enter__()
    os.environ["CUDA_CACHE_PATH"] = str(cache / "cuda")
    for name in ("cache", "data", "logs"):
        (home / "kit" / name).mkdir(parents=True, exist_ok=True)

    def simulation_app(config):
        if _Kit.app is None:
            import signal

            # Kit state persists across episodes.
            first = next(a.split("=", 1)[1] for a in config["extra_args"] if a.startswith("--/app/cachePath="))
            first = str(Path(first).parent)
            args = [a.replace(first, str(home / "kit")) for a in config["extra_args"]]
            args += [  # Share Kit caches across workers.
                f"--/rtx/shaderDb/shaderCachePath={cache / 'shaders'}",
                f"--/rtx/shaderDb/driverShaderCachePath={cache / 'driver-shaders'}",
                f"--/app/extensions/registryCache={cache / 'extensions'}",
                f"--/rtx-transient/resourcemanager/localTextureCachePath={cache / 'textures'}",
            ]
            if zero_delay:  # each app update waits for its own frame (as RoboDojo)
                args += [
                    "--/app/updateOrder/checkForHydraRenderComplete=1000",
                    "--/app/renderer/waitIdle=true",
                    "--/app/hydraEngine/waitIdle=true",
                ]
            argv, original = sys.argv[:], signal.signal
            sys.argv[:] = [argv[0], "--portable-root", str(home / "kit")]  # Kit reads argv: not vla-eval's flags
            if threading.current_thread() is not threading.main_thread():  # handlers register on the main thread only
                signal.signal = lambda *a, **k: None
            try:
                size = {"width": viewport[0], "height": viewport[1]} if viewport else {}
                _Kit.app = _App(real({**config, **size, "extra_args": args}))
            finally:
                signal.signal = original
                sys.argv[:] = argv
            import carb.settings

            carb.settings.get_settings().set("/log/fileLogLevel", "Error")
            _Kit.settings = _settings()
        return _Kit.app

    isaacsim.SimulationApp = simulation_app


SETTINGS = ("/physics", "/persistent/physics", "/persistent/simulation", "/rtx", "/app/player")


def _settings() -> dict:
    """Kit's simulation and render settings (carb), flattened to {path: value}."""
    import carb.settings

    def leaves(value, path):
        if isinstance(value, dict):
            for key, child in value.items():
                yield from leaves(child, f"{path}/{key}")
        else:
            yield path, value

    settings = carb.settings.get_settings()
    return {k: v for root in SETTINGS for k, v in leaves(settings.get_settings_dictionary(root).get_dict(), root)}


def _restore_settings() -> None:
    """Restore process-wide Kit settings between layouts."""
    import carb.settings

    settings, now = carb.settings.get_settings(), _settings()
    changed = {k: (now.get(k), v) for k, v in _Kit.settings.items() if now.get(k) != v}
    added = [k for k in now if k not in _Kit.settings]
    for key, (_, value) in changed.items():
        settings.set(key, value)
    if changed or added:  # keys Kit or a task created later are left alone
        logger.info("Mind2Act: settings restored %s; new keys %s", dict(list(changed.items())[:30]), added[:30])


def _next_start() -> None:
    """Create a fresh stage and world for each layout."""
    import faulthandler
    from contextlib import contextmanager

    import mind2act_eval.sim as sim
    import omni.usd
    from isaacsim.core.api import World

    faulthandler.cancel_dump_traceback_later()  # the last episode's cleanup trace timer

    @contextmanager
    def no_gate(paths):
        yield lambda: None

    sim.kit_startup_gate = no_gate
    if World.instance() is not None:
        World.clear_instance()
    _restore_settings()
    omni.usd.get_context().new_stage()
    for _ in range(2):
        _Kit.app.update()
    gc.collect()


def _run(
    ep: _Episode,
    config: str,
    mode: str,
    gpu: int,
    video_hz: int,
    viewport: list[int] | None,
    cache_root: Path,
    zero_delay: bool,
    capture_subframes: int,
) -> None:
    """Run one episode on the Kit thread."""
    t0 = time.monotonic()
    _Kit.episode = ep
    try:
        from mind2act_eval import internal, sim
        from mind2act_eval.budgets import configure_model_mode

        # Read by the Kit worker in v1.0.8.
        sim.CAPTURE_SUBFRAMES = capture_subframes
        if _Kit.episodes == 0:
            _first_start(ep, gpu, cache_root, viewport, zero_delay)
        elif _Kit.app is not None:  # None: no episode got as far as starting Kit
            _next_start()
        _Kit.episodes += 1
        ep.timing["prepare_s"] = time.monotonic() - t0
        args = argparse.Namespace(
            **internal._job_defaults(), command="run", model_mode=mode, record_wrist_cameras=True
        )
        args.spec, args.asset_root, args.backend, args.gpu = ep.spec, ep.asset_root, "isaac", gpu
        args.adapter, args.adapter_config, args.video_hz = BRIDGE, config, video_hz
        args.adapter_config_sha256 = hashlib.sha256(Path(config).read_bytes()).hexdigest()
        configure_model_mode(args)
        internal._job(args)  # Set physics and wall-time budgets.
        ep.dir = ep.out / ep.layout / f"episode-{uuid.uuid4().hex}-attempt-1"
        ep.dir.mkdir(parents=True)
        os.chdir(ep.dir)  # Driver paths are episode-relative.
        code = internal.main([*internal._worker_argv(args)[3:], "--output", str(ep.dir)])
        path = ep.dir / "result.json"
        if path.is_file():
            ep.result = json.loads(path.read_text())
        else:
            ep.error = f"the worker returned {code} without a result"
    except BaseException as exc:  # noqa: BLE001 - reported as the episode's error
        logger.exception("Mind2Act episode %s failed", ep.layout)
        ep.error = f"{type(exc).__name__}: {exc}"
    finally:
        ep.timing["total_s"] = time.monotonic() - t0
        ep.done.set()
        ep.from_env.put(None)


class Mind2ActBenchmark(VectorStepBenchmark):
    """Run one layout per episode. Keep viewport rendering enabled for textures. Video cadence affects rendering noise."""

    partial_reset: ClassVar[bool] = False
    hard_exit: ClassVar[bool] = True  # Kit does not survive interpreter teardown

    def __init__(
        self,
        num_envs: int = 1,
        layouts: str = "",
        adapter_config: str = "",
        driver: str = "policy",
        output_root: str = "./mind2act-runs",
        gpu: int = 0,
        mode: str = "e2e",
        video_hz: int = 4,
        viewport: list[int] | None = None,
        zero_delay: bool = True,
        capture_subframes: int = 2,
    ) -> None:
        super().__init__(num_envs)
        if num_envs != 1:
            raise ValueError("Mind2ActBenchmark runs one layout per Kit stage: num_envs must be 1 (use shards)")
        if mode != "e2e" or driver != "policy":
            raise ValueError("Use the end-to-end X5 policy for this benchmark")
        self._config, self._driver, self._gpu, self._mode = str(Path(adapter_config).resolve()), driver, gpu, mode
        if capture_subframes not in (1, 2):
            raise ValueError("Expected one or two RTX subframes per capture")
        self._capture_subframes = capture_subframes
        self._video_hz, self._viewport, self._zero_delay = video_hz, viewport, zero_delay
        self._out = Path(output_root).resolve()
        self._layouts: dict[str, list[tuple[str, str, str]]] = {}
        for line in Path(layouts).read_text().splitlines():
            if not line.strip():
                continue
            spec, root = (str(Path(x).resolve()) for x in line.split())  # episodes run in their own directory
            task = json.loads(Path(spec).read_text())["task_id"]
            self._layouts.setdefault(task, []).append((Path(spec).stem, spec, root))
        self._ep: _Episode | None = None
        self._obs: dict = {}

    def get_tasks(self) -> list[Task]:
        return [{"name": name, "suite": "mind2act"} for name in self._layouts]

    def get_metadata(self) -> dict[str, Any]:
        return {
            "max_steps": MAX_STEPS,
            "suite": "mind2act",
            "driver": self._driver,
            "max_episodes_per_task": max(map(len, self._layouts.values())),
        }

    def get_metric_keys(self) -> dict[str, str]:
        return {"success": "mean", "score": "mean"}

    def get_action_spec(self) -> dict[str, DimSpec]:
        return {"text": DimSpec("text", 1, "worv0_turn_text", description="the turn's text with its act: line")}

    def get_observation_spec(self) -> dict[str, DimSpec]:
        return {
            "frames": DimSpec("frames", 1, "jpeg_base64_per_camera", description="Time-stamped frames"),
            "state": RAW,
            "instruction": LANGUAGE,
        }

    def reset(self, slots: list[int], tasks: list[Task], recorders: list[EpisodeRecorder]) -> Batch:
        task = tasks[0]
        if _Kit.task not in (None, task["name"]):
            raise EnvUnusableError(f"this Kit ran {_Kit.task}: run {task['name']} in a new process (one task per Kit)")
        _Kit.task = str(task["name"])
        layouts = self._layouts[str(task["name"])]
        index = int(task.get("episode_idx", 0))
        if index >= len(layouts):
            raise EpisodeSkipped(f"{task['name']} has {len(layouts)} layouts", retry=False)
        layout, spec, root = layouts[index]
        if self._ep is not None and not self._ep.reported:  # vla-eval dropped it (a server error)
            self._finish(self._ep)
        ep = self._ep = _Episode(layout, spec, root, self._out, self._driver)
        _Kit.run(
            lambda: _run(
                ep,
                self._config,
                self._mode,
                self._gpu,
                self._video_hz,
                self._viewport,
                self._out / ".mind2act-cache",
                self._zero_delay,
                self._capture_subframes,
            )
        )
        obs = ep.from_env.get()
        if obs is None:
            raise RuntimeError(f"{layout} ended before its first request: {self._failure(ep)}")
        ep.started = True
        self._obs = obs
        return columns.stack([obs])

    def step(self, slots: list[int], actions: Batch) -> tuple[Batch, np.ndarray]:
        ep = self._ep
        ep.to_env.put(columns.split(actions, 1)[0])
        obs = ep.from_env.get()
        if obs is not None:
            self._obs = obs
        return columns.stack([self._obs]), np.array([obs is None])

    def result(self, slot: int) -> EpisodeResult:
        ep = self._ep
        ep.reported = True
        self._finish(ep)  # max_steps cut it: the worker scores what it reached
        r = ep.result
        if r is None or not r.get("infra_valid"):
            raise RuntimeError(f"{ep.layout}: {self._failure(ep)}")
        return {
            "success": succeeded(r),
            "score": float(r["score"]),
            "termination": r["termination"],
            "ticks": int(r["ticks"]),
            "layout": ep.layout,
            "episode_dir": str(ep.dir),
            "wall_s": round(ep.timing.get("total_s", 0.0), 1),
            "new_stage_s": round(ep.timing.get("prepare_s", 0.0), 1),
        }

    @staticmethod
    def _finish(ep: _Episode) -> None:
        """Stop the driver on its next request."""
        if not ep.done.is_set():
            ep.to_env.put(None)
            while ep.from_env.get() is not None:
                pass

    @staticmethod
    def _failure(ep: _Episode) -> str:
        return ep.error or (ep.result or {}).get("error") or "no result"

    def cleanup(self) -> None:  # Kit exits with the worker.
        if self._ep is not None and not self._ep.reported:  # the shard's last episode, dropped
            self._finish(self._ep)
        self._ep = None
