"""Interpolate keyposes for the motion planner."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROUND_M = 0.02
STEP_M, STEP_RAD = 0.004, 0.03  # IK sample spacing


def _angle(r0, r1) -> float:
    return float(np.linalg.norm(Rotation.from_matrix(np.asarray(r1) @ np.asarray(r0).T).as_rotvec()))


def shape(ps, rs, speeds, turn: float = 1.5):
    """Sample positions, rotations and segment indices along the spline."""
    n = len(ps)
    seg_t = []
    for i in range(n - 1):
        d = float(np.linalg.norm(ps[i + 1] - ps[i]))
        seg_t.append(max(1.875 * d / speeds[i], 1.875 * _angle(rs[i], rs[i + 1]) / turn, 0.15))
    times = np.r_[0.0, np.cumsum(seg_t)]
    tang = [np.zeros(3)]
    for i in range(1, n - 1):
        m = (ps[i + 1] - ps[i - 1]) / (times[i + 1] - times[i - 1])
        cap = 1.25 * max(
            np.linalg.norm(ps[i] - ps[i - 1]) / seg_t[i - 1], np.linalg.norm(ps[i + 1] - ps[i]) / seg_t[i]
        )
        cap = min(cap, 8.0 * ROUND_M / min(seg_t[i - 1], seg_t[i]))
        sp = float(np.linalg.norm(m))
        tang.append(m * (cap / sp) if sp > cap else m)
    tang.append(np.zeros(3))
    P, R, S = [np.asarray(ps[0], float)], [np.asarray(rs[0], float)], [0]
    for i in range(n - 1):
        h = seg_t[i]
        d = float(np.linalg.norm(ps[i + 1] - ps[i]))
        a = _angle(rs[i], rs[i + 1])
        k = max(3, int(np.ceil(d / STEP_M)), int(np.ceil(a / STEP_RAD)))
        sl = Slerp([0, 1], Rotation.from_matrix([rs[i], rs[i + 1]]))
        for u in np.arange(1, k + 1) / k:
            u2, u3 = u * u, u * u * u
            p = (
                (2 * u3 - 3 * u2 + 1) * ps[i]
                + (u3 - 2 * u2 + u) * h * tang[i]
                + (-2 * u3 + 3 * u2) * ps[i + 1]
                + (u3 - u2) * h * tang[i + 1]
            )
            P.append(p)
            R.append(sl([u**3 * (10 - 15 * u + 6 * u**2)]).as_matrix()[0])
            S.append(i)
    return np.array(P), np.array(R), np.array(S)
