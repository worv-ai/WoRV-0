"""Franka kinematics and motion limits for robosuite and ManiSkill."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from worv0.executor import timelaw
from worv0.executor.types import ExecutorId

HZ = 20  # LIBERO's control rate

# Robosuite link offsets in meters, quaternions in wxyz order.
_CHAIN = (
    ((0.0, 0.0, 0.333), (1.0, 0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (0.7071067811865475, -0.7071067811865475, 0.0, 0.0)),
    ((0.0, -0.316, 0.0), (0.7071067811865475, 0.7071067811865475, 0.0, 0.0)),
    ((0.0825, 0.0, 0.0), (0.7071067811865475, 0.7071067811865475, 0.0, 0.0)),
    ((-0.0825, 0.384, 0.0), (0.7071067811865475, -0.7071067811865475, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (0.7071067811865475, 0.7071067811865475, 0.0, 0.0)),
    ((0.088, 0.0, 0.0), (0.7071067811865475, 0.7071067811865475, 0.0, 0.0)),
)
# Link 7 to tool center by simulator.
TOOLS = {
    "robosuite": (
        ((0.0, 0.0, 0.1065), (0.923785244892942, 0.0, 0.0, -0.38291098354328656)),
        ((0.0, 0.0, 0.0), (0.7071067811865475, 0.0, 0.0, -0.7071067811865475)),
        ((0.0, 0.0, 0.097), (1.0, 0.0, 0.0, 0.0)),
    ),
    "maniskill": (
        ((0.0, 0.0, 0.107), (0.9238795325112867, 0.0, 0.0, -0.3826834323650898)),
        ((0.0, 0.0, 0.1034), (1.0, 0.0, 0.0, 0.0)),
    ),
    "maniskill_stick": (
        ((0.0, 0.0, 0.107), (0.9238795325112867, 0.0, 0.0, -0.3826834323650898)),
        ((0.0, 0.0, 0.15), (1.0, 0.0, 0.0, 0.0)),
    ),
    "molmospaces": (
        ((0.0, 0.0, 0.107), (0.9238795325112867, 0.0, 0.0, -0.3826834323650898)),
        ((0.0, 0.0, 0.104), (0.7071067811865476, 0.0, 0.0, -0.7071067811865476)),
    ),
}
ARTICULATION = np.array(
    [
        [-2.8973, 2.8973],
        [-1.7628, 1.7628],
        [-2.8973, 2.8973],
        [-3.0718, -0.0698],
        [-2.8973, 2.8973],
        [-0.0175, 3.7525],
        [-2.8973, 2.8973],
    ]
)
BOX_RAD = 0.05  # the planner keeps this far inside the hard limits
INIT_Q = np.array([0.0, -0.161037389, 0.0, -2.44459747, 0.0, 2.2267522, math.pi / 4])  # robosuite's Panda init_qpos
GAP_M = 0.08  # Finger travel in meters.

# Use the slowest joint's limits for all seven.
CAPS = timelaw.Caps(2.175, 7.5, 3750.0)
# Faster targets saturate OSC_POSE and cut corners.
V_FREE = 0.25
CLOSED = 0.5  # Commanded opening threshold.
# Empty fingers read 0.0125, lifted objects at least 0.043.
EMPTY_OPENING = 0.025
# A lower speed cap did not reduce slip.
V_HOLD = float("inf")
HOLD_CAPS = (timelaw.A_HOLD, timelaw.W_HOLD, timelaw.ALPHA_HOLD)  # the module's (Mind2Act's), not measured here
# Waiting for measured arrival can exhaust the step budget on blocked grasps.
SETTLE = None
IK_TOL_M = 0.003  # a key's grasp point may be missed by this much
IK_TOL_RAD = 0.03
RESTARTS, RESTART_RAD = 8, 0.15  # the second IK's seeds around the first's
MAX_JUMP = 0.3  # rad between IK samples: more is a branch change
# Minimum hand clearance from the base column.
BASE_CLEAR_M = 0.12

EXECUTOR_ID = ExecutorId(
    robot="franka_panda",
    tool="panda_gripper",
    interface="osc_pose_delta",
    hz=HZ,
    controller="ak4-franka: AK4 joint plan, grip_site goal per step through OSC_POSE (0.05 m, 0.5 rad per unit)",
    version="0.1",
    config={
        "caps": [CAPS.v, CAPS.a, CAPS.j],
        "hold_caps": [*HOLD_CAPS, V_HOLD],
        "v_free": V_FREE,
        "settle": SETTLE,
        "empty_opening": EMPTY_OPENING,
        "capabilities": [
            "ik",
            "joint_box",
            "base_clearance",
            "joint_caps",
            "grasp_point_caps",
            "moving_splice",
            "brake",
            "track",
            "grip_guard",
            "arm_guard",
        ],  # fmt: skip
        "no": ["scene_collision", "link_self_collision", "sync_group"],
    },
)


def _tf(pos, quat) -> np.ndarray:
    T = np.eye(4)
    w, x, y, z = quat
    T[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    T[:3, 3] = pos
    return T


_LINKS = [_tf(*c) for c in _CHAIN]
_TOOL_T = {name: np.linalg.multi_dot([_tf(*c) for c in chain]) if len(chain) > 1 else _tf(*chain[0])
           for name, chain in TOOLS.items()}  # fmt: skip


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4)
    T[0, 0], T[0, 1], T[1, 0], T[1, 1] = c, -s, s, c
    return T


def frames(q, base: np.ndarray, tool: str = "robosuite") -> list[np.ndarray]:
    """Return world transforms for joints 1–7 and the grasp point."""
    T = base
    out = []
    for i in range(7):
        T = T @ _LINKS[i] @ _rz(float(q[i]))
        out.append(T)
    out.append(T @ _TOOL_T[tool])
    return out


class PandaKin:
    """Panda grasp-point kinematics in world coordinates."""

    side = "right"

    def __init__(self, base=(np.zeros(3), np.eye(3)), tool: str = "robosuite"):
        self.tool = tool
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = np.asarray(base[1], float), np.asarray(base[0], float)
        self.base = T
        self.box = ARTICULATION + np.array([BOX_RAD, -BOX_RAD])
        self.arm = _Restarts(self)  # the executor's second solver, where the first misses

    def tcp(self, q) -> tuple[np.ndarray, np.ndarray]:
        T = frames(q, self.base, self.tool)[-1]
        return T[:3, 3].copy(), T[:3, :3].copy()

    def frames(self, q) -> list[np.ndarray]:
        """Include the base before the joint and tool frames."""
        return [self.base, *frames(q, self.base, self.tool)]

    def jacobian(self, q) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(6x7 geometric Jacobian of the grasp point, its position, its rotation)."""
        Fs = frames(q, self.base, self.tool)
        p = Fs[-1][:3, 3]
        J = np.zeros((6, 7))
        for i in range(7):
            z, o = Fs[i][:3, 2], Fs[i][:3, 3]
            J[:3, i] = np.cross(z, p - o)
            J[3:, i] = z
        return J, p.copy(), Fs[-1][:3, :3].copy()

    def solve(self, p, R, q, *, iters: int = 60, lo=None, hi=None) -> tuple[np.ndarray, float, float]:
        """Solve bounded IK by damped least squares."""
        lo = self.box[:, 0] if lo is None else np.asarray(lo, float)
        hi = self.box[:, 1] if hi is None else np.asarray(hi, float)
        p, R = np.asarray(p, float), np.asarray(R, float)
        q = np.clip(np.asarray(q, float).copy(), lo, hi)
        best = (q.copy(), np.inf, np.inf)
        for _ in range(iters):
            J, pc, Rc = self.jacobian(q)
            ep = p - pc
            er = Rotation.from_matrix(R @ Rc.T).as_rotvec()
            em, ea = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
            if em + 0.1 * ea < best[1] + 0.1 * best[2]:
                best = (q.copy(), em, ea)
            if em < 1e-5 and ea < 1e-4:
                break
            e = np.r_[ep, er]
            lam = 0.01 + 0.1 * min(1.0, em + 0.1 * ea)
            free = np.ones(7, bool)  # Freeze joints at their limits.
            for _ in range(7):
                Jf = J * free
                dq = Jf.T @ np.linalg.solve(Jf @ Jf.T + lam**2 * np.eye(6), e)
                stuck = (
                    free
                    & (((q + dq) < lo) & (dq < 0) | ((q + dq) > hi) & (dq > 0))
                    & ((q <= lo + 1e-9) | (q >= hi - 1e-9))
                )
                if not stuck.any():
                    break
                free &= ~stuck
            step = np.abs(dq).max()
            if step > 0.3:
                dq *= 0.3 / step
            q = np.clip(q + dq, lo, hi)
        return best

    def margin(self, q) -> float:
        q = np.asarray(q, float)
        return float(np.min(np.minimum(q - self.box[:, 0], self.box[:, 1] - q)))

    def hand_points(self, q) -> np.ndarray:
        """Joint 6's and 7's origins and the grasp point (world)."""
        Fs = frames(q, self.base, self.tool)
        return np.array([Fs[5][:3, 3], Fs[6][:3, 3], Fs[7][:3, 3]])


class _Restarts:
    """Retry IK from nearby seeds."""

    def __init__(self, k: PandaKin):
        self.k = k

    def solve(self, p, R, q):
        q = np.asarray(q, float)
        rng = np.random.default_rng(0)
        best, err = q, np.inf
        for _ in range(RESTARTS):
            seed = np.clip(q + rng.normal(0.0, RESTART_RAD, 7), ARTICULATION[:, 0], ARTICULATION[:, 1])
            q1, em, er = self.k.solve(p, R, seed, iters=100, lo=ARTICULATION[:, 0], hi=ARTICULATION[:, 1])
            if em <= IK_TOL_M and er <= IK_TOL_RAD:
                d = float(np.abs(q1 - q).max())
                if d < err:
                    best, err = q1, d
        return best, err


def branch_seeds(k: PandaKin, q) -> list[np.ndarray]:
    """Generate seeds for alternative IK branches."""
    q = np.asarray(q, float)
    lo, hi = ARTICULATION[:, 0], ARTICULATION[:, 1]
    out = []
    for d5 in (0.0, math.pi, -math.pi, math.pi / 2, -math.pi / 2):
        for d7 in (0.0, math.pi / 2, -math.pi / 2, math.pi, -math.pi, 1.5 * math.pi, -1.5 * math.pi):
            s = q.copy()
            s[4] += d5
            s[6] += d7
            if np.all(s >= lo) and np.all(s <= hi):
                out.append(s)
    return out


class FrankaRobot:
    """Single-arm Panda with robosuite conventions."""

    sides = ("right",)
    fps = HZ
    caps = CAPS
    hold_caps = HOLD_CAPS
    v_hold = V_HOLD
    v_free = V_FREE
    settle = SETTLE
    closed = CLOSED
    empty_opening = EMPTY_OPENING
    articulation = ARTICULATION
    max_jump = MAX_JUMP
    ik_tol = (IK_TOL_M, IK_TOL_RAD)
    executor_id = EXECUTOR_ID

    def __init__(self, base=(np.zeros(3), np.eye(3))):
        self.base = (np.asarray(base[0], float), np.asarray(base[1], float))

    def kin(self, side: str) -> PandaKin:
        if side != "right":
            raise KeyError(side)
        return PandaKin(self.base)

    def self_check(self, k: PandaKin, qs) -> str:
        """Check hand clearance from the base column."""
        a = k.base[:3, 3]
        b = (k.base @ _LINKS[0])[:3, 3]
        ab = b - a
        for q in np.asarray(qs, float)[::2]:
            for x in k.hand_points(q):
                t = float(np.clip((x - a) @ ab / (ab @ ab), 0.0, 1.0))
                if np.linalg.norm(x - (a + t * ab)) < BASE_CLEAR_M:
                    return "self: hand at the base column"
        return ""

    def arms_clear(self, k_a, qs_a, k_b, qs_b) -> bool:
        return True  # one arm
