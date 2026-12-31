"""Dual-arm X5 kinematics and motion limits for the shared executor."""

import dataclasses

import numpy as np

from worv0.executor import executor as _ex
from worv0.executor import timelaw
from worv0.executor.types import ExecutorId

from . import collision
from .kinematics import TCP_OFFSET_M, Arm

ARTICULATION = np.array([[-10.0, 10.0]] * 5 + [[-3.14, 3.14]])
ROBOT_V = 0.9 * 5.0  # 10% below the drive limit.
ROBOT_A = 100.0
ROBOT_J = 3000.0  # A x 30: the ramp takes a control step
MAX_JUMP = 0.15  # rad between IK samples: more is an IK branch change
REST_Q = np.array([0.0, 1.1344640137963142, 1.7453292519943295, -1.1344640137963142, 0.0, 0.0])
WINDING = np.pi + 1.0  # rad from rest, joints 1-5


def box() -> np.ndarray:
    out = ARTICULATION.copy()
    out[:5, 0] = np.maximum(out[:5, 0], REST_Q[:5] - WINDING)
    out[:5, 1] = np.minimum(out[:5, 1], REST_Q[:5] + WINDING)
    return out


SIDES = ("left", "right")
FPS = 30
CAPS = timelaw.Caps(ROBOT_V, ROBOT_A, ROBOT_J)
CLOSED = 0.5  # Closure threshold.
IK_TOL_M = 0.006
IK_TOL_RAD = 0.05
# Cap carrying speed to prevent slip.
V_HOLD = 0.45
# A residual finger gap distinguishes an object from an empty grasp.
EMPTY_OPENING = 0.25

EXECUTOR_ID = ExecutorId(
    robot="ARX X5 pair",
    tool="parallel gripper",
    interface="joint_pos",
    hz=FPS,
    controller="ak4-x5",
    version="0.1",
    config={
        "caps": [ROBOT_V, ROBOT_A, ROBOT_J],
        "hold_caps": [timelaw.A_HOLD, timelaw.W_HOLD, timelaw.ALPHA_HOLD, V_HOLD],
        "capabilities": [
            "ik",
            "joint_box",
            "self_collision",
            "joint_caps",
            "grasp_point_caps",
            "moving_splice",
            "brake",
            "sync_group",
            "track",
            "grip_guard",
            "arm_guard",
        ],
        "no": ["scene_collision", "other_arm_collision_outside_sync"],
    },
)


class ArmMotion:
    """Grasp-point IK within the executor's winding limits."""

    def __init__(self, arm: Arm):
        self.arm = arm
        self.side = arm.side
        self.box = box()

    def tcp(self, q):
        return self.arm.tcp(q)

    def self_clear(self, q):
        d, pair = collision.self_model().distance([self.arm.mount, *self.arm.links(q)])
        return d - collision.SELF_M, pair

    def solve(self, p, r, q0, iters=60, lo=None, hi=None):
        return self.arm.inverse(
            p,
            r,
            q0,
            self.box[:, 0] if lo is None else lo,
            self.box[:, 1] if hi is None else hi,
            offset=TCP_OFFSET_M,
            iters=iters,
            tol_m=2e-4,
            tol_rad=2e-3,
        )

    def margin(self, q):
        return float(np.min(np.minimum(q - self.box[:, 0], self.box[:, 1] - q)))

    def samples(self, q):
        return collision.samples(self.arm, q)


class X5Robot:
    sides = SIDES
    fps = FPS
    caps = CAPS
    hold_caps = (timelaw.A_HOLD, timelaw.W_HOLD, timelaw.ALPHA_HOLD)
    v_hold = V_HOLD
    closed = CLOSED
    empty_opening = EMPTY_OPENING
    articulation = ARTICULATION
    max_jump = MAX_JUMP
    ik_tol = (IK_TOL_M, IK_TOL_RAD)
    executor_id = EXECUTOR_ID

    def __init__(self, arms: dict | None = None, v_hold: float | None = None):
        """Use v_hold to match the recorded carrying speed in m/s."""
        self.arms = arms or {}
        if v_hold is not None:
            self.v_hold = float(v_hold)
            hold = [*EXECUTOR_ID.config["hold_caps"][:-1], self.v_hold]
            self.executor_id = dataclasses.replace(EXECUTOR_ID, config=EXECUTOR_ID.config | {"hold_caps": hold})

    def kin(self, side: str):
        return ArmMotion(self.arms[side])

    def self_check(self, k, qs) -> str:
        ok, why = collision.self_check(k, qs, every=2)
        return "" if ok else why

    def arms_clear(self, k_a, qs_a, k_b, qs_b) -> bool:
        return collision.arms_clear(k_a, qs_a, k_b, qs_b)


class X5Executor(_ex.Executor):
    """Execute both arms in the shared station frame."""

    id = EXECUTOR_ID

    def __init__(self, arms: dict, base, rates, v_hold: float | None = None):
        super().__init__(X5Robot(arms, v_hold), base, rates)
