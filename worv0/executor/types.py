"""The executor's identity and its per-step output."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass(frozen=True)
class ExecutorId:
    robot: str
    tool: str
    interface: str  # e.g. "ee_pose_abs", "joint_pos"
    hz: int
    controller: str  # controller config name
    version: str
    config: dict = field(default_factory=dict)

    def json(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Step:
    """Command and decision status for one step."""

    command: np.ndarray
    status: str = "ok"  # ok | refused | hold
    detail: dict = field(default_factory=dict)
