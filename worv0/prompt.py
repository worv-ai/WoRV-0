"""Format robot state, camera geometry and execution feedback for control turns."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from worv0.rates import Rates

POS_DP, R6_DP, GRIP_DP = 3, 4, 3  # Precision for position (cm), rotation and opening.


def num(v: float, dp: int) -> str:
    """Strip trailing zeros and normalize negative zero."""
    t = f"{v:.{dp}f}".rstrip("0").rstrip(".") if dp else f"{v:.0f}"
    return "0" if t in ("-0", "") else t


def r6(r: np.ndarray) -> np.ndarray:
    return np.concatenate([r[:, 0], r[:, 1]])


def pose_text(p, r, g) -> str:
    """Format position, two rotation columns and gripper opening."""
    nums = [num(v, POS_DP) for v in np.asarray(p, float) * 100.0] + [num(v, R6_DP) for v in r6(np.asarray(r))]
    return " ".join(nums) + " " + num(float(np.clip(g, 0.0, 1.0)), GRIP_DP)


def vector(values, dp):
    return " ".join(num(x, dp) for x in values)


@dataclass(frozen=True)
class Camera:
    # Columns: image right, down and forward in the parent frame.
    center: np.ndarray
    axes: np.ndarray
    k: tuple[float, float, float, float]  # fx fy cx cy on the 0-1000 grid

    def mounted(self, p, r):
        return Camera(p + r @ self.center, r @ self.axes, self.k)

    def text(self):
        return f"K {vector(self.k, 3)} C {vector(self.center * 100, 3)} R {vector(self.axes.ravel(), 5)}"


@dataclass(frozen=True)
class Rig:
    fixed: str
    camera: Camera
    mounts: dict[str, Camera]  # wrist, or left_wrist and right_wrist in arm order

    def state(self, hands, outcomes):
        """Format measured hand poses and outcomes."""
        if not 1 <= len(self.mounts) <= 2:
            raise ValueError("expected one or two wrist cameras")
        poses = []
        cameras = {}
        for side, (name, mount), (p, r, g) in zip(
            ("L", "R")[: len(self.mounts)], self.mounts.items(), hands, strict=True
        ):
            poses.append((side + " " if len(hands) == 2 else "") + pose_text(p, r, g))
            cameras[name] = mount.mounted(p, r)
        lines = ["state: " + " ; ".join(poses), *(f"{name} {cam.text()}" for name, cam in cameras.items())]
        if len(outcomes) != len(hands):
            raise ValueError("expected one outcome per hand")
        lines.append("last: " + " ; ".join(outcomes))
        return "\n".join(lines), cameras


def rig_from_json(d: dict) -> Rig:
    cam = lambda c: Camera(np.asarray(c["center"], float), np.asarray(c["axes"], float), tuple(c["k"]))  # noqa: E731
    return Rig(d["fixed"], cam(d["camera"]), {n: cam(m) for n, m in d["mounts"].items()})


@dataclass(frozen=True)
class Arms:
    """Arm bases in world coordinates."""

    bases: tuple
    span_m: float

    def __post_init__(self):
        bases = tuple((np.asarray(p, float).reshape(3), np.asarray(r, float).reshape(3, 3)) for p, r in self.bases)
        if len(bases) not in (1, 2) or not self.span_m > 0:
            raise ValueError("Arms: one or two base frames and a positive span")
        object.__setattr__(self, "bases", bases)

    @staticmethod
    def from_header(header: dict) -> Arms:
        """A header's ``bases`` (per arm {"p", "R"}) and ``span_cm``."""
        return Arms(tuple((b["p"], b["R"]) for b in header["bases"]), float(header["span_cm"]) / 100.0)


def rates(header: dict) -> Rates:
    """The rates a header states: ``rates``, else one-second rows at its ``hz``."""
    if "rates" in header:
        return Rates.from_json(header["rates"])
    hz = header["hz"]
    return Rates(control_hz=int(hz) if isinstance(hz, float) and hz.is_integer() else hz)


def feedback(targets, position, opening_cm, previous_cm, *, span_cm=8):
    """Summarize measured progress since the last command."""
    if not targets:
        return "start"
    last, _, grip = targets[-1]
    if grip >= 0.5:
        result = "open" if opening_cm >= 0.8 * span_cm else "opening"
    elif opening_cm <= 0.2:
        result = "closed empty"
    elif len(targets) >= 4 and all(g < 0.5 for _, _, g in targets[-4:]) and abs(previous_cm - opening_cm) < 0.15:
        result = "close blocked"
    else:
        result = "closing"
    error = np.linalg.norm(last - position) * 100
    return f"{result}, gap {opening_cm:.1f} cm, target error {error:.1f} cm"


def state_block(rig: Rig, proprio: dict, rates: Rates, span_cm: float, arms: Arms) -> str:
    """Report motion in world coordinates and express hand and camera poses in the robot base frame."""
    if not isinstance(rates, Rates):
        raise TypeError(f"the state block takes Rates, got {rates!r}")
    hands = [(np.asarray(p, float), np.asarray(r, float), float(g)) for p, r, g in proprio["hands"]]
    ran = proprio.get("targets")
    reports = []
    refused = proprio.get("refused") or [False] * len(hands)
    for i, (p, _, _) in enumerate(hands):
        if refused[i]:  # the adapter refused the last command and holds
            reports.append("invalid command, holding")
            continue
        tg = [(np.asarray(a, float), np.asarray(b, float), float(c)) for a, b, c in ran[i]] if ran else None
        reports.append(feedback(tg, p, proprio["gap_cm"][i], proprio["gap_prev_cm"][i], span_cm=span_cm))
    pb, rb = (np.asarray(x, float) for x in arms.bases[0])
    hands = [(rb.T @ (p - pb), rb.T @ r, g) for p, r, g in hands]
    block = rig.state(hands, reports)[0]
    if proprio.get("exec") is not None:  # what the executor is doing
        block += "\n" + exec_line(proprio["exec"])
    return block


def exec_line(report: list) -> str:
    """Format commanded velocity in cm/s, destination, remaining steps and status."""
    arms = []
    for r in report:
        v = " ".join(f"{round(100 * x, 1) + 0.0:.1f}" for x in r["v"])
        to = "-" if r["to"] is None else " ".join(f"{round(100 * x, 1) + 0.0:.1f}" for x in r["to"])
        status = ", ".join(r["status"]) or "ok"
        arms.append(f"v {v} to {to} left {int(r['left'])} {status}")
    return "exec: " + (" ; ".join(("L " + arms[0], "R " + arms[1])) if len(arms) == 2 else arms[0])
