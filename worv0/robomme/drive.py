"""Adapt Panda keyposes to RoboMME joint-angle commands."""

from __future__ import annotations

import numpy as np

from worv0 import ak4
from worv0.executor import franka
from worv0.executor.executor import Executor
from worv0.executor.timelaw import Caps
from worv0.executor.types import ExecutorId

HZ = 20
# Joint limits alone allow excessive tool speeds on button presses.
V_FREE = 0.45
SETTLE = (0.005, 0.05, 10)  # Wait for measured arrival.
EMPTY_OPENING = 0.025  # closed fingers on nothing read 0.0


def _executor_id(stick: bool) -> ExecutorId:
    return ExecutorId(
        robot="franka_panda" + (" with stick" if stick else ""),
        tool="stick" if stick else "panda_gripper",
        interface="joint_pos",
        hz=HZ,
        controller="ak4-panda-robomme: AK4 joint plan sent as pd_joint_pos targets",
        version="0.2",
        config={"caps": [franka.CAPS.v, franka.CAPS.a, franka.CAPS.j], "v_free": V_FREE, "settle": SETTLE,
                "empty_opening": EMPTY_OPENING, "branch_seeds": "joint 7 quarter turns x joint 5 half/quarter turns",
                "no": ["scene_collision", "link_self_collision", "sync_group"]},
    )  # fmt: skip


class RoboMMEPanda(franka.FrankaRobot):
    """Use the ManiSkill tool frame."""

    caps = Caps(franka.CAPS.v, franka.CAPS.a, franka.CAPS.j)
    v_free = V_FREE
    settle = SETTLE
    empty_opening = EMPTY_OPENING

    def __init__(self, base, stick: bool = False):
        super().__init__(base)
        self.tool = "maniskill"  # the Panda TCP, a stick's too (acts write it)
        self.executor_id = _executor_id(stick)

    def kin(self, side: str) -> franka.PandaKin:
        if side != "right":
            raise KeyError(side)
        return franka.PandaKin(self.base, self.tool)

    def branch_seeds(self, k, q) -> list[np.ndarray]:
        """Try alternative IK branches for unreachable keys."""
        return franka.branch_seeds(k, q)


class Drive:
    """One episode's AK4 executor."""

    def __init__(self, robot: RoboMMEPanda, base, rates, q0, opening0: float):
        self.robot, self.rates = robot, rates
        self.ex = Executor(robot, base, rates)
        self.ex.reset({"q": {"right": np.asarray(q0, float)[:7]}, "g": {"right": float(opening0)}})
        self.plan: list[ak4.Key] = []  # the keys of the last replacing act
        self.planned_at = 0  # the executor's step it was given at
        self.next = rates.max_rows * rates.row_steps

    def due(self) -> bool:
        return self.ex.due()

    def begin(self, line: str) -> None:
        """Run ``line`` (empty: hold, reported as refused)."""
        got = ak4.parse(line, arms=1)
        self.seen = len(self.ex.s.get("why", []))
        self.ex.begin(line)
        if got is None or got.arms[0].kind == "hold":
            self.plan = []
        elif got.arms[0].kind == "keys":
            self.plan, self.planned_at = list(got.arms[0].keys), int(self.ex.s["t"])
        elif got.arms[0].keys:  # continue, then keys
            self.plan = [*self.plan, *got.arms[0].keys]

    def step(self, q, opening: float) -> tuple[np.ndarray, float]:
        st = self.ex.step({"right": {"q": np.asarray(q, float)[:7], "opening": float(opening)}})
        return st.command[:7].copy(), float(st.command[7])

    def report(self) -> list:
        return [self.ex.report()["right"]]

    def rejected(self) -> list:
        """The executor's rejections since the last act began."""
        return list(self.ex.s.get("why", [])[getattr(self, "seen", 0) :])
