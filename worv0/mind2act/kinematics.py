"""X5 forward kinematics and damped least-squares inverse kinematics."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover - the simulator's venv has numba

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f


def chain_arrays(kin, side: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the mount, six joint origins and axes from the arm URDF."""
    mount = np.array(kin.mounts[side], dtype=np.float64)
    u, _, vt = np.linalg.svd(mount[:3, :3])
    mount[:3, :3] = u @ vt
    origins = np.ascontiguousarray(np.stack([np.asarray(o, float) for o, _ in kin.joints]))
    axes = np.ascontiguousarray(np.stack([np.asarray(a, float) for _, a in kin.joints]))
    return mount, origins, axes


@njit(cache=True)
def _axis_matrix(axis, angle):
    x, y, z = axis[0], axis[1], axis[2]
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


@njit(cache=True)
def chain(q, mount, origins, axes):
    """Return the flange transform and world joint axes and origins."""
    t = mount.copy()
    w_axes = np.empty((6, 3))
    w_orig = np.empty((6, 3))
    m = np.eye(4)
    for j in range(6):
        t = t @ origins[j]
        w_axes[j] = t[:3, :3] @ axes[j]
        w_orig[j] = t[:3, 3]
        m[:3, :3] = _axis_matrix(axes[j], q[j])
        t = t @ m
    return t, w_axes, w_orig


@njit(cache=True)
def link_frames(q, mount, origins, axes):
    """The six link transforms (after each joint), 6x4x4."""
    t = mount.copy()
    out = np.empty((6, 4, 4))
    m = np.eye(4)
    for j in range(6):
        t = t @ origins[j]
        m[:3, :3] = _axis_matrix(axes[j], q[j])
        t = t @ m
        out[j] = t
    return out


@njit(cache=True)
def rot_error(r_now, r_goal):
    """World-frame rotation vector from current to target orientation."""
    d = r_goal @ r_now.T
    c = (d[0, 0] + d[1, 1] + d[2, 2] - 1.0) / 2.0
    angle = np.arccos(min(1.0, max(-1.0, c)))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]]) / (2.0 * np.sin(angle))
    return axis * angle


@njit(cache=True)
def dls(
    p_goal,
    r_goal,
    q0,
    lo,
    hi,
    mount,
    origins,
    axes,
    tcp_offset,
    iters,
    tol_m,
    tol_rad,
    lam2,
    w,
    max_step,
):
    """Solve grasp-point IK by damped least squares."""
    q = q0.copy()
    for _ in range(iters):
        t, w_axes, w_orig = chain(q, mount, origins, axes)
        p = t[:3, 3] + t[:3, 0] * tcp_offset
        ep = p_goal - p
        er = rot_error(t[:3, :3], r_goal)
        if np.linalg.norm(ep) < tol_m and np.linalg.norm(er) < tol_rad:
            break
        jac = np.empty((6, 6))
        e = np.empty(6)
        e[:3] = ep
        e[3:] = w * er
        for j in range(6):
            jac[:3, j] = np.cross(w_axes[j], p - w_orig[j])
            jac[3:, j] = w * w_axes[j]
        step = jac.T @ np.linalg.solve(jac @ jac.T + lam2 * np.eye(6), e)
        q = np.minimum(np.maximum(q + np.minimum(np.maximum(step, -max_step), max_step), lo), hi)
    t, _, _ = chain(q, mount, origins, axes)
    p = t[:3, 3] + t[:3, 0] * tcp_offset
    pos = np.linalg.norm(p_goal - p)
    rot = np.linalg.norm(rot_error(t[:3, :3], r_goal))
    return q, pos, rot


def f64(x) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float64)


def joints(q) -> np.ndarray:
    """Validate six joint angles in radians."""
    q = np.ascontiguousarray(q, dtype=np.float64)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError(f"six finite joint values expected, got {q!r}")
    return q


def rotation(r) -> np.ndarray:
    """Validate a finite 3×3 rotation matrix."""
    r = np.ascontiguousarray(r, dtype=np.float64)
    if r.shape != (3, 3) or not np.isfinite(r).all():
        raise ValueError(f"a finite 3x3 rotation expected, got shape {r.shape}")
    return r


TCP_OFFSET_M = 0.145  # Tool center between the jaws.

# Base poses in xyz, qwxyz order.
MOUNTS = {
    "left": [-0.3, -0.45, 0.765, 0.70710678, 0, 0, 0.70710678],
    "right": [0.3, -0.45, 0.765, 0.70710678, 0, 0, 0.70710678],
}


def joint_limits(urdf: str | Path) -> np.ndarray:
    tree = ET.fromstring(Path(urdf).read_bytes())
    out = []
    for i in range(1, 7):
        lim = tree.find(f"joint[@name='joint{i}']/limit")
        out.append((float(lim.attrib["lower"]), float(lim.attrib["upper"])))
    return np.array(out)


class Arm:
    """X5 arm kinematics in world coordinates."""

    def __init__(self, kin, side: str, urdf: str):
        self.side = side
        self.mount, self.origins, self.axes = chain_arrays(kin, side)
        self.limits = joint_limits(urdf)

    def tcp(self, q):
        t, _, _ = chain(joints(q), self.mount, self.origins, self.axes)
        return t[:3, 3] + t[:3, 0] * TCP_OFFSET_M, t[:3, :3].copy()

    def links(self, q):
        return link_frames(joints(q), self.mount, self.origins, self.axes)

    def inverse(self, p, r, q0, lo, hi, *, offset, iters, tol_m, tol_rad):
        return dls(
            f64(p),
            rotation(r),
            joints(q0),
            f64(lo),
            f64(hi),
            self.mount,
            self.origins,
            self.axes,
            offset,
            iters,
            tol_m,
            tol_rad,
            1e-4,
            0.3,
            0.2,
        )

    def solve(self, p_tcp, r, q0):
        r = np.asarray(r, float)
        flange = np.asarray(p_tcp, float) - r[:, 0] * TCP_OFFSET_M
        q, pos, rot = self.inverse(flange, r, q0, *self.limits.T, offset=0.0, iters=200, tol_m=5e-4, tol_rad=5e-3)
        return q, float(pos + 0.3 * rot)
