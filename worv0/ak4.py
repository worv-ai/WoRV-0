"""Parse and render Adaptive Keypose commands. Text uses centimeters, internal poses use meters."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

PREFIX = "act: ak4 "
KEY_SEP = "|"
ARM_SEP = " ; "
MODES = ("pass", "stop", "touch", "free", "rest")


@dataclass(frozen=True)
class Key:
    p: np.ndarray | None  # (3,) m, base frame; None: "=" (resolved by the executor)
    R: np.ndarray | None  # (3, 3); None: "="
    mode: str = "stop"
    at: int | None = None  # arrival in control steps from the decision; None: @auto
    grip: float | None = None  # opening commanded on arrival
    guard: str | None = None  # "dwell" | "wait grip" | "wait arm"
    dwell: int = 0
    track: np.ndarray | None = None  # (3,) m/s, base frame
    sync: bool = False

    def __eq__(self, other):  # arrays compared by value
        if not isinstance(other, Key):
            return NotImplemented
        return _text_key(self, None) == _text_key(other, None)

    __hash__ = None


@dataclass(frozen=True)
class ArmAct:
    kind: str  # "keys" (replace), "continue" (keep, then append ``keys``), "hold"
    keys: tuple = ()


@dataclass(frozen=True)
class Act:
    arms: tuple  # ArmAct per arm
    next: int
    extra: dict = field(default_factory=dict)


def _f(v: float, dp: int) -> str:
    return f"{round(float(v), dp) + 0.0:.{dp}f}"


def _pos(p) -> str:
    return " ".join(_f(x * 100.0, 1) for x in p)


def _rot(R) -> str:
    R = np.asarray(R, float)
    return " ".join(_f(x, 3) for x in (*R[:, 0], *R[:, 1]))


def _text_key(k: Key, prev: tuple | None) -> str:
    """Reuse the previous key's position and rotation when unchanged."""
    if k.mode == "rest":
        out = ["rest"]
    else:
        pt = None if k.p is None else _pos(k.p)
        rt = None if k.R is None else _rot(k.R)
        out = [
            "=" if pt is None or (prev is not None and pt == prev[0]) else pt,
            "=" if rt is None or (prev is not None and rt == prev[1]) else rt,
            k.mode,
        ]
    out.append("@auto" if k.at is None else f"@{int(k.at)}")
    if k.grip is not None:
        out.append("g" + _f(k.grip, 2))
    if k.guard == "dwell":
        out.append(f"dwell {int(k.dwell)}")
    elif k.guard is not None:
        out.append(k.guard)
    if k.track is not None:
        out.append("track " + " ".join(_f(x * 100.0, 1) for x in k.track))
    if k.sync:
        out.append("sync")
    return " ".join(out)


def _key_texts(keys) -> list[str]:
    out, prev = [], None
    for k in keys:
        out.append(_text_key(k, prev))
        if k.mode == "rest":
            prev = None  # the rest pose has no text: a following "=" names it
        else:
            prev = (
                prev[0] if k.p is None and prev else (None if k.p is None else _pos(k.p)),
                prev[1] if k.R is None and prev else (None if k.R is None else _rot(k.R)),
            )
    return out


def render(act: Act) -> str:
    parts = []
    for a in act.arms:
        if a.kind == "hold":
            parts.append("hold")
            continue
        keys = _key_texts(a.keys)
        parts.append(KEY_SEP.join((["continue"] if a.kind == "continue" else []) + keys))
    return PREFIX + ARM_SEP.join([*parts, f"next {int(act.next)}"])


_NUM = r"-?\d+\.\d"
_ROT = r"-?\d\.\d{3}"
_POSE = rf"(?:{_NUM} {_NUM} {_NUM}|=) (?:{_ROT}(?: {_ROT}){{5}}|=) (?:pass|stop|touch|free)"
_TAIL = rf"(?: g\d\.\d\d)?(?: dwell \d+| wait grip| wait arm)?(?: track {_NUM} {_NUM} {_NUM})?(?: sync)?"
KEY_RE = rf"(?:{_POSE}|rest) @(?:auto|\d+){_TAIL}"
ARM_RE = rf"(?:hold|continue(?:\|{KEY_RE}){{0,29}}|{KEY_RE}(?:\|{KEY_RE}){{0,29}})"


def line_regex(arms: int) -> str:
    """The act line for ``arms`` arms (constrained decoding)."""
    return PREFIX + ARM_RE + (ARM_SEP + ARM_RE) * (arms - 1) + ARM_SEP + r"next \d+"  # (no regex metacharacters)


_FREE_LINE = r"(?:(?:[^a\n][^\n]*|a(?:[^c\n][^\n]*)?|ac(?:[^t\n][^\n]*)?|act(?:[^:\n][^\n]*)?)?\n)"


def turn_regex(arms: int) -> str:
    """A turn: free lines that do not start with "act:", then one AK4 act line."""
    return rf"{_FREE_LINE}*" + line_regex(arms)


def _r6(v) -> np.ndarray | None:
    """Orthonormalize two rotation columns. Reject degenerate inputs."""
    a, b = np.asarray(v[:3], float), np.asarray(v[3:6], float)
    if np.linalg.norm(a) < 0.5:
        return None
    a = a / np.linalg.norm(a)
    b = b - (a @ b) * a
    if np.linalg.norm(b) < 0.5:
        return None
    b = b / np.linalg.norm(b)
    return np.column_stack([a, b, np.cross(a, b)])


_KEY = re.compile(KEY_RE + "$")


def _parse_key(text: str, prev: Key | None) -> Key | None:
    if not _KEY.match(text):
        return None
    tok = text.split()
    if tok[0] == "rest":
        p = R = None
        mode, i = "rest", 1
    else:
        i = 0
        if tok[0] == "=":
            p, i = (prev.p if prev is not None and prev.mode != "rest" else None), 1
        else:
            p, i = np.array([float(x) for x in tok[0:3]]) / 100.0, 3
        if tok[i] == "=":
            R, i = (prev.R if prev is not None and prev.mode != "rest" else None), i + 1
        else:
            R = _r6([float(x) for x in tok[i : i + 6]])
            if R is None:
                return None
            i += 6
        mode, i = tok[i], i + 1
    arr = tok[i][1:]
    at = None if arr == "auto" else int(arr)
    i += 1
    grip = guard = track = None
    dwell, sync = 0, False
    while i < len(tok):
        t = tok[i]
        if t.startswith("g"):
            grip, i = float(t[1:]), i + 1
        elif t == "dwell":
            guard, dwell, i = "dwell", int(tok[i + 1]), i + 2
        elif t == "wait":
            guard, i = f"wait {tok[i + 1]}", i + 2
        elif t == "track":
            track, i = np.array([float(x) for x in tok[i + 1 : i + 4]]) / 100.0, i + 4
        elif t == "sync":
            sync, i = True, i + 1
        else:
            return None
    if mode == "pass" and (at is not None or guard is not None or track is not None or sync):
        return None  # a pass key is timed by the executor and never waits
    if at is not None and at < 1 or (grip is not None and not 0.0 <= grip <= 1.0) or (guard == "dwell" and dwell < 1):
        return None
    return Key(p, R, mode, at, grip, guard, dwell, track, sync)


def parse(text: str, arms: int | None = None) -> Act | None:
    """The act line -> ``Act``; None if malformed (or not ``arms`` arms)."""
    if not text.startswith(PREFIX):
        return None
    parts = text[len(PREFIX) :].strip().split(ARM_SEP)
    if len(parts) < 2 or not re.fullmatch(r"next \d+", parts[-1]):
        return None
    nxt = int(parts[-1].split()[1])
    if nxt < 1 or (arms is not None and len(parts) - 1 != arms):
        return None
    out = []
    for part in parts[:-1]:
        part = part.strip()
        if part == "hold":
            out.append(ArmAct("hold"))
            continue
        items = part.split(KEY_SEP)
        kind = "keys"
        if items[0] == "continue":
            kind, items = "continue", items[1:]
        keys, prev = [], None
        for item in items:
            k = _parse_key(item.strip(), prev)
            if k is None:
                return None
            keys.append(k)
            prev = k
        if kind == "keys" and not keys:
            return None
        if keys and keys[-1].mode == "pass":
            return None  # a plan ends at rest
        out.append(ArmAct(kind, tuple(keys)))
    return Act(tuple(out), nxt)


def is_ak4(text: str | None) -> bool:
    return bool(text) and text.startswith(PREFIX)


def canonical(text: str) -> str:
    got = parse(text)
    return text if got is None else render(got)


def check_next(n: int, rates) -> None:
    """ValueError unless ``n`` steps are whole rows within ``D_min``..``D_max``."""
    if n % rates.row_steps or not 1 <= n // rates.row_steps <= rates.max_rows:
        raise ValueError(f"next {n}: whole {rates.row_s:g} s rows, at most {rates.act_max_s:g} s")


def prompt(rates, arms: int) -> str:
    """The act sentence of the system prompt."""
    two = arms == 2
    return (
        "End each turn with one act line: act: ak4 "
        + ("<left> ; <right> ; next <n>" if two else "<arm> ; next <n>")
        + ". Per arm: hold, continue (keep the running plan, then optional keys), or keys separated by |. "
        "A key: x y z (gripper tip, robot base cm, 1 decimal) a1 a2 a3 b1 b2 b3 (first two rotation columns, "
        "3 decimals), = repeating a group of the previous key (first key: the commanded pose), or rest (the start "
        "posture); then the mode: pass (no stop), stop, touch (stop onto a contact, slowing near it) or free "
        "(stop, joint-space move); then @auto (as fast as the robot allows) or @<steps> only where the task needs "
        f"that arrival time ({rates.control_hz} Hz control steps from now); optional g<opening> (0 closed, 1 open) "
        "on arrival, dwell <steps> or wait grip or wait arm after it, track <vx vy vz> (cm/s: the key moves with a "
        "moving object), sync (both arms arrive together). Keys may reach past the next decision. "
        f"next <steps>: when you decide again at the latest, between D_min={rates.row_s:g} s and "
        f"D_max={rates.act_max_s:g} s, a multiple of {rates.row_steps}; a guard's end or a finished plan comes "
        "earlier. The state reports each arm's commanded velocity, destination, steps left and execution status."
    )
