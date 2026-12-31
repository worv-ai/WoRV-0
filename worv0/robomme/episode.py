"""Build watch and control turns from RoboMME observations."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from importlib import resources

import numpy as np

from worv0 import ak4, prompt
from worv0.executor.franka import frames
from worv0.robomme import drive
from worv0.stream import stream_text

FPS = 20
# Identify templates that require model-generated watch turns.
MARK = "Before the act write only what applies, in this order: see: what the frames since the last decision show"
WATCH_KINDS = ("see: ", "memory: ")  # the line prefixes a watch turn keeps


@dataclass
class Template:
    row: dict  # system and cameras
    header: dict  # rates, span_cm, bases
    rig: prompt.Rig
    arms: prompt.Arms
    rates: object


def load_templates(path=None) -> dict[str, Template]:
    """Per task its template (default: the packaged ``templates.json``)."""
    text = (
        resources.files("worv0.robomme").joinpath("templates.json").read_text() if path is None else open(path).read()
    )
    out: dict[str, Template] = {}
    for task, t in json.loads(text).items():
        if MARK not in t["system"]:
            raise ValueError(f"{task}: not a system prompt this server's turns follow")
        header = t["header"]
        out[task] = Template(
            {"system": t["system"], "cameras": t["cameras"]},
            header,
            prompt.rig_from_json(t["rig"]),
            prompt.Arms.from_header(header),
            prompt.rates(header),
        )
    return out


@dataclass
class Episode:
    tmpl: Template
    instruction: str
    stick: bool
    demo_steps: int = 0
    frames: dict = field(default_factory=dict)  # released frame step -> (front, wrist) images
    ticks: list = field(default_factory=list)  # the row's ticks so far
    last_tick_step: int | None = None
    previous_act: str | None = None
    next_decision: int = 0  # the global step of the next control turn
    finger: list = field(default_factory=list)  # the opening at each global step (for the gap three steps before)
    last_command: list | None = None  # the hold command before the first control turn
    done: bool = False
    watch_pending: list = field(default_factory=list)  # watch turns the model still has to write (their steps)
    ak4: object = None  # the executor (``drive.Drive``), from the first control turn
    ak4_kin: object = None
    ak4_ran: list = field(default_factory=list)  # the commands since the last control turn (Panda TCP, world)
    ak4_report: list | None = None  # the executor's report before this turn's act
    served: list = field(default_factory=list)  # each model call: tick, prompt and cached tokens, seconds


def hand(ep: Episode, joints) -> tuple[np.ndarray, np.ndarray, float]:
    """The measured hand: the Panda TCP in the world (m), its rotation, the opening."""
    T = frames(np.asarray(joints[:7], dtype=float), np.eye(4), tool="maniskill")[-1]
    pb, rb = (np.asarray(x, float) for x in ep.tmpl.arms.bases[0])
    opening = 0.0 if ep.stick else float(np.clip(float(joints[7]) / 0.04, 0.0, 1.0))
    return rb @ T[:3, 3] + pb, rb @ T[:3, :3], opening


def state(ep: Episode, joints, step: int) -> str:
    p, r, g = hand(ep, joints)
    gap = g * float(ep.tmpl.header["span_cm"])
    prev = ep.finger[step - 3] if step >= 3 and len(ep.finger) > step - 3 else g
    # The executor reports refusals separately.
    proprio = {"hands": [(p, r, g)], "gap_cm": [gap], "gap_prev_cm": [prev * float(ep.tmpl.header["span_cm"])],
               "refused": [False]}  # fmt: skip
    if ep.ak4_ran:  # what ran since the last turn and the executor's report
        proprio["targets"] = [list(ep.ak4_ran)]
    if ep.ak4_report is not None:
        proprio["exec"] = ep.ak4_report
    return prompt.state_block(ep.tmpl.rig, proprio, ep.tmpl.rates, ep.tmpl.header["span_cm"], ep.tmpl.arms)


def add_tick(ep: Episode, step: int, joints, at_decision: bool, out: str = "", turn: str | None = None) -> None:
    """Include frames released since the previous turn."""
    shown = [k for k in sorted(ep.frames) if (ep.last_tick_step is None or k > ep.last_tick_step) and k <= step]
    if at_decision:
        shown = shown[-1:]
    text = "" if turn == "watch" else state(ep, joints, step)  # a watch turn has no state
    tick = {"tick": step // 2, "obs": [{"obs": k, "t": k / FPS} for k in shown], "state": text, "out": out}
    if turn:
        tick["turn"] = turn
    ep.ticks.append(tick)
    ep.last_tick_step = step


def start(ep: Episode, video, wrist, joints) -> None:
    """Group demonstration frames into one-second watch turns."""
    ep.demo_steps = len(video)
    for k in range(0, ep.demo_steps, 2):  # 10 Hz frames
        ep.frames[k] = (video[k], wrist[k] if wrist is not None else video[k])
    ep.finger = [hand(ep, joints)[2]] * max(ep.demo_steps, 1)
    ep.watch_pending = [s * FPS for s in range(math.ceil(ep.demo_steps / FPS))]
    ep.next_decision = math.ceil(ep.demo_steps / FPS) * FPS


def watch_out(text: str, kinds: tuple = WATCH_KINDS) -> str:
    """Keep only observation and memory lines from watch turns."""
    return "\n".join(x for x in text.strip().split("\n") if x.startswith(kinds))


def prompt_at(ep: Episode) -> tuple[str, list]:
    """Append the assistant header for generation."""
    row = ep.tmpl.row | {"instruction": ep.instruction, "ticks": ep.ticks}
    text, imgs = stream_text(row, upto=len(ep.ticks) - 1)
    return text, [ep.frames[k][0 if cam == "front" else 1] for k, cam in imgs]


def ak4_start(ep: Episode, joints) -> None:
    """The executor, started at the first control turn on the template's robot base."""
    pb, rb = (np.asarray(x, float) for x in ep.tmpl.arms.bases[0])
    robot = drive.RoboMMEPanda((pb, rb), stick=ep.stick)
    q, opening = np.asarray(joints[:7], float), 0.0 if ep.stick else float(np.clip(float(joints[7]) / 0.04, 0.0, 1.0))
    ep.ak4 = drive.Drive(robot, (pb, rb), ep.tmpl.rates, q, opening)
    ep.ak4_kin = robot.kin("right")


def ak4_act(ep: Episode, text: str) -> None:
    """Append the response and start its action."""
    ep.ticks[-1]["out"] = text.strip()
    if any(x.strip() == "done" for x in text.splitlines()):
        ep.done = True
    m = re.search(r"(?m)^act: ak4 .+$", text)
    line = m[0].strip() if m else ""
    try:
        got = ak4.parse(line, arms=1) if line else None
        ak4.check_next(int(got.next), ep.tmpl.rates) if got is not None else None
    except ValueError:  # unparsable, or a next past D_max: refused as unreadable
        line = ""
    ep.ak4.begin(line)
    ep.previous_act = line or ep.previous_act
    ep.ak4_ran = []


def ak4_command(ep: Episode, joints) -> list[float]:
    """Advance the executor using measured joints."""
    q = np.asarray(joints[:7], float)
    opening = 0.0 if ep.stick else float(np.clip(float(joints[7]) / 0.04, 0.0, 1.0))
    qc, gc = ep.ak4.step(q, opening)
    cp, cr = ep.ak4_kin.tcp(qc)
    ep.ak4_ran.append((cp, cr, gc))
    qc = np.asarray(qc, float)[:7]
    return qc.tolist() if ep.stick else [*qc.tolist(), 1.0 if float(gc) >= 0.5 else -1.0]
