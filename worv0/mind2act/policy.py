from __future__ import annotations

import base64
import json
import re
import uuid
from collections.abc import Callable
from pathlib import Path

import numpy as np

from worv0 import ak4

from .observations import CAMS, FRAME_S, SIZE, frame_due, jpeg
from .x5 import FPS


class WorvPolicy:
    def __init__(self, config: dict, exchange: Callable[[dict], str]):
        self.config = config
        self.exchange = exchange
        self.refused = False
        self.turns = []
        self.sent = []
        self.format = config.get("format")
        if self.format != "shared-v2" or config.get("codec") != "ak4":
            raise ValueError(f"format {self.format!r}, codec {config.get('codec')!r}: the policy runs shared-v2 ak4")
        self.ex = None  # the executor (built at the first step)
        self.served = None
        self.frames: list = []  # (t, {cam: jpeg bytes})
        self.next_frame_t = 0.0
        self.next_t = None  # simulator time of the coming observation
        self.tick = 0
        self.n = 0  # control steps acted
        self.cams: list[str] | None = None
        self.episode = uuid.uuid4().hex
        self.sizes = dict(config.get("image_size") or {})  # per camera side or [width, height]; default SIZE
        self.log = open(config["log"], "w", buffering=1) if config.get("log") else None
        from .simulator import Live, capture

        self.live = Live()  # Observe both wrists.
        capture(self.live)

    def reset(self, seed):
        pass

    @property
    def requires_rgb(self) -> bool:
        """Render at the frame cadence and whenever the executor needs a decision."""
        if self.next_t is None or self.config.get("rgb_every_step"):
            return True
        if self.ex is None or self.ex.due():
            return True
        return frame_due(self.next_frame_t, self.next_t)

    def _frame(self, obs):
        self.next_t = obs.sim_time_s + 1.0 / FPS
        if self.cams is None:
            self.cams = [c for c in CAMS if c in obs.rgb]
        due = obs.sim_time_s + 1e-9 >= self.next_frame_t
        turn = self.ex is None or self.ex.due()
        if self.cams and (due or turn) and all(c in obs.rgb for c in self.cams):
            # The server resizes native JPEGs.
            jp = {c: jpeg(obs.rgb[c]) for c in self.cams}
            self.frames.append((round(obs.sim_time_s, 2), jp))
            if due:
                self.next_frame_t += FRAME_S

    def _serving(self, obs):
        """Initialize the camera rig and state from the live episode."""
        if self.served is None:
            from worv0 import prompt as serve

            from .observations import Proprio, ak4_rates, record_header, rig_at
            from .simulator import Context

            ctx = Context(self.live, self.config["urdf"])
            self.stage_arms = ctx.arms  # Use live robot geometry.
            rates, mounts = ak4_rates(self.config.get("d_max_s", 1.0)), getattr(ctx, "mounts", None)
            rig = rig_at(ctx, obs)
            spec, lines = self.live.spec, self.config.get("lines")
            header = record_header(spec, obs.instruction, rates=rates, mounts=mounts, lines=lines)
            p, r = serve.Arms.from_header(header).bases[0]
            c = rig.camera
            head = serve.Camera(r.T @ (c.center - p), r.T @ c.axes, c.k)
            system = Path(__file__).with_name("system.txt").read_text().replace("{HEAD_CALIBRATION}", head.text())
            self.served = (rig, header, Proprio(ctx.arms), system, serve.rates(header))
        return self.served

    def shared_state(self, obs) -> str:
        """Report measured state and feedback since the last decision."""
        from worv0 import prompt as serve
        from worv0.prompt import Arms

        rig, header, track, _, rates = self._serving(obs)
        now = track.now(obs)
        if self.refused:  # the last act could not run: the arms held
            now["refused"] = [True, True]
        rep = self.ex.report()
        now["exec"] = [rep[s] for s in ("left", "right")]
        track.decided()  # the next report is about this turn's commands alone
        return serve.state_block(rig, now, rates, header["span_cm"], Arms.from_header(header))

    def _ask(self, obs, new: list, state: str) -> str:
        """Append new frames and state to the conversation."""
        frames = [{"t": t, "images": {c: base64.b64encode(jp[c]).decode() for c in self.cams}} for t, jp in new]
        return self.exchange(
            {
                "episode": self.episode,
                "tick": self.tick,
                "system": self._serving(obs)[3],
                "instruction": obs.instruction,
                "cameras": self.cams,
                **({"image_size": {c: self.sizes.get(c, SIZE) for c in self.cams}} if self.sizes else {}),
                "frames": frames,
                "state": state,
            }
        )

    def act(self, obs):
        from mind2act_eval.contracts import Action  # the benchmark's package: imported where it runs

        return Action(*self._act_ak4(obs))

    def _executor(self, obs):
        """Initialize the executor from measured joints."""
        if self.ex is None:
            from worv0.prompt import Arms

            from .x5 import X5Executor

            _, header, _, _, rates = self._serving(obs)
            base = Arms.from_header(header).bases[0]
            q = {s: np.asarray(getattr(obs, f"{s}_arm"), float) for s in ("left", "right")}
            g = {s: float(getattr(obs, f"{s}_gripper")) for s in ("left", "right")}
            v_hold = self.config.get("v_hold")
            self.ex = X5Executor(self.stage_arms, base, rates, None if v_hold is None else float(v_hold))
            self.ex.reset({"q": q, "g": g, "rest": q})
        return self.ex

    def _act_ak4(self, obs):
        """Request a decision when due and advance the executor."""
        self._frame(obs)
        ex = self._executor(obs)
        rates = self._serving(obs)[4]
        if ex.due():
            self.tick = self.n // rates.row_steps
            state = self.shared_state(obs)
            new, self.frames = self.frames, []
            text = self._ask(obs, new, state)
            m = re.search(r"(?m)^act: ak4 .+$", text or "")
            act = ak4.parse(m[0], arms=2) if m else None
            line = None
            if act is not None:
                try:
                    ak4.check_next(act.next, rates)
                except ValueError:
                    pass  # Hold both arms when the deadline is invalid.
                else:
                    line = m[0]
            self.refused = line is None
            self.turns.append(self.n)
            ex.begin(line)
            if self.log:
                self.log.write(json.dumps({"tick": self.tick, "state": state, "out": text, "parsed": line is not None})
                               + "\n")  # fmt: skip
        meas = {
            s: {"q": np.asarray(getattr(obs, f"{s}_arm"), float), "opening": float(getattr(obs, f"{s}_gripper"))}
            for s in ("left", "right")
        }
        c = ex.step(meas).command
        if not np.isfinite(c).all() or len(c) != 14:
            raise ValueError("The X5 executor must produce 14 finite targets")
        self.sent.append(np.asarray(c, float).copy())
        lq, rq, lg, rg = c[:6], c[6:12], float(c[12]), float(c[13])
        self.n += 1
        self._serving(obs)[2].stepped(obs, {"left": (lq, lg), "right": (rq, rg)})
        return tuple(lq), tuple(rq), lg, rg

    def close(self):
        if self.log:
            self.log.close()
        out = getattr(getattr(self.live, "ctx", None), "output_dir", None)
        if out and self.sent:  # every command sent and the turns, for replay checks
            np.savez_compressed(
                Path(out) / "ak4_commands.npz", commands=np.array(self.sent), turns=np.array(self.turns),
                diverged=np.array(getattr(self, "diverged", None) or -1),
            )  # fmt: skip
