"""Camera frames, calibration and proprioception for the model prompt."""

from __future__ import annotations

import io

import numpy as np

from worv0.prompt import Camera, Rig
from worv0.rates import Rates

from . import simulator
from .kinematics import MOUNTS
from .x5 import FPS, SIDES


def rotation(q_wxyz):
    """Convert a recorded wxyz quaternion."""
    from scipy.spatial.transform import Rotation

    w, x, y, z = q_wxyz
    return Rotation.from_quat([x, y, z, w])


FEED = {"head": (640, 480), "left_wrist": (320, 224), "right_wrist": (320, 224)}  # wrists small: they come close
CAMS = tuple(FEED)
WRISTS = {"left": "left_wrist", "right": "right_wrist"}
FINGER_LO, FINGER_HI = -0.01, 0.044  # Finger targets in meters.
SPAN_CM = 2 * FINGER_HI * 100


def gap_cm(opening: float) -> float:
    return max(0.0, 2 * (FINGER_LO + float(opening) * (FINGER_HI - FINGER_LO))) * 100


def _camera(info: dict, cam: str) -> Camera:
    """Convert USD camera axes to image right, down and forward."""
    rot = np.asarray(info["rot"], float) @ np.diag([1.0, -1.0, -1.0])
    w, h = FEED[cam]
    f = info["focal_mm"] / info["h_aperture_mm"] * w  # fed pixels (square)
    return Camera(np.asarray(info["pos"], float), rot, (f / w * 1000, f / h * 1000, 500.0, 500.0))


GAP_LAG = 3  # Finger gap lookback in steps.
ROBOT = "Two ARX X5 arms with parallel grippers."


def ak4_rates(d_max_s: float = 1.0) -> Rates:
    """Sample at 4 Hz and at each decision on the 0.1 s grid."""
    return Rates(control_hz=FPS, obs_hz=4, decision_s=0.1, row_s=0.1, act_max_s=float(d_max_s), decision_frames=True)


def station_base(mounts: dict | None = None) -> dict:
    """Use the midpoint of the arm bases as the robot origin."""
    m = mounts or MOUNTS
    left, right = (np.asarray(m[s], float) for s in SIDES)
    if abs(float(left[3:] @ right[3:])) < 1 - 1e-6:
        raise ValueError("the arms' bases are not parallel: they share no base frame")
    return {"p": ((left[:3] + right[:3]) / 2).tolist(), "R": rotation(left[3:]).as_matrix().round(9).tolist()}


def rig_at(ctx, obs) -> Rig:
    """Build the head and wrist camera rig."""
    head = simulator.camera(ctx, "head")
    if head is None:
        raise ValueError("Missing head camera calibration")
    mounts = {}
    for side in SIDES:
        info = simulator.camera(ctx, WRISTS[side])
        if info is None:
            continue
        p0, r0 = ctx.arms[side].tcp(np.asarray(getattr(obs, f"{side}_arm"), float))
        cam = _camera(info, WRISTS[side])
        mounts[WRISTS[side]] = Camera(r0.T @ (cam.center - p0), r0.T @ cam.axes, cam.k)
    if len(mounts) != 2:
        raise ValueError("Mind2Act v2 records need both wrist cameras")
    return Rig("head", _camera(head, "head"), mounts)


def record_header(
    spec,
    instruction: str,
    index: int = 0,
    coupled_arms: bool = False,
    rates: Rates | None = None,
    mounts: dict | None = None,
    lines: str | None = None,
) -> dict:
    """Build the prompt metadata for the shared two-arm station frame."""
    rates = rates or ak4_rates()
    return {
        "episode": f"mind2act_{spec.task_id}_{spec.instance_id}",
        "task": spec.task_id,
        "suite": "mind2act",
        "instruction": instruction,
        "cameras": list(CAMS),
        "image_size": {c: list(FEED[c]) for c in CAMS},
        "episode_index": index,
        "robot": ROBOT,
        "hz": FPS,
        "span_cm": SPAN_CM,
        "coupled_arms": bool(coupled_arms),
        "codec": "ak4",
        "profile": "v2",
        "rates": rates.json(),
        "bases": [station_base(mounts)] * 2,
        **({"lines": lines} if lines else {}),
    }


class Proprio:
    """Track measured poses, finger gaps and command feedback."""

    def __init__(self, arms):
        self.arms = arms  # side -> Arm (tcp)
        self.gaps: dict[str, list] = {s: [] for s in SIDES}
        self.ran: dict[str, list] = {s: [] for s in SIDES}
        self.last: dict = {}  # side -> the world (position, rotation, opening) commanded last

    def now(self, obs) -> dict:
        hands, gaps, prev = [], [], []
        for side in SIDES:
            p, r = self.arms[side].tcp(np.asarray(getattr(obs, f"{side}_arm"), float))
            g = float(getattr(obs, f"{side}_gripper"))
            hands.append((p, r, g))
            gaps.append(gap_cm(g))
            seen = self.gaps[side]
            prev.append(seen[-GAP_LAG] if len(seen) >= GAP_LAG else (seen[0] if seen else gap_cm(g)))
        ran = [self.ran[s][-FPS:] for s in SIDES]
        return {"hands": hands, "gap_cm": gaps, "gap_prev_cm": prev, "targets": ran if all(ran) else None}

    def decided(self) -> None:
        """An act starts: the next report is about its commands alone."""
        self.ran = {s: [] for s in SIDES}

    def stepped(self, obs, commands: dict) -> None:
        """Record one control step."""
        for side in SIDES:
            q, g = commands[side]
            p, r = self.arms[side].tcp(np.asarray(q, float))
            self.last[side] = (p, r, float(g))
            self.ran[side] = [*self.ran[side], (p.tolist(), r.tolist(), float(g))][-FPS:]
        for s in SIDES:
            self.gaps[s] = [*self.gaps[s], gap_cm(getattr(obs, f"{s}_gripper"))][-GAP_LAG:]


FRAME_S = 0.25
SIZE = 224  # Default policy image size.


def frame_due(next_frame_t: float, t: float) -> bool:
    """Render only when the next observation is due."""
    return t + 1e-6 >= next_frame_t


def jpeg(rgb, size: int | None = None) -> bytes:
    """JPEG of an RGB frame: native size, or resized to size x size."""
    from PIL import Image

    img = Image.fromarray(np.asarray(rgb)[..., :3])
    if size:
        img = img.resize((size, size), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()
