"""Time a joint path under jerk, joint and tool limits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

FPS = 30
HZ = 120  # the time grid of the smoothing and the dense check
KNOT_RAD = 0.015
# Approach speeds from the 75th percentile of demonstrations.
V_NEAR = 0.12
V_AT_D = 0.31
D_NEAR = 0.03
A_HOLD = 2.4
# Limit rotation to prevent held tools from slipping.
W_HOLD = 3.5
ALPHA_HOLD = 13.0
V_HOLD = float("inf")
HOLD_CAP = None  # Grasp points to speed caps (m/s).
ROT = None  # Joint angles to grasp rotation.
# Prefer a minimum-jerk quintic for moves with little cruise time.
CRUISE_MIN = 0.15
QUINTIC_SLACK = 1.05  # the quintic may take this much of the S-curve time


@dataclass
class Caps:
    v: float  # rad/s per joint
    a: float  # rad/s^2 per joint
    j: float  # rad/s^3 per joint


def _knots(qs: np.ndarray, knot: float, marks=None) -> np.ndarray:
    """Space knots far enough apart to suppress IK noise."""
    keep = [0]
    marks = set() if marks is None else set(int(i) for i in marks)
    for i in range(1, len(qs) - 1):
        if np.abs(qs[i] - qs[keep[-1]]).max() >= knot or (i in marks and np.any(qs[i] != qs[keep[-1]])):
            keep.append(i)
    if len(keep) > 1 and np.abs(qs[-1] - qs[keep[-1]]).max() < knot / 2:
        keep[-1] = len(qs) - 1
    else:
        keep.append(len(qs) - 1)
    return np.asarray(keep)


def _cart_speed_cap(d: np.ndarray, cap: float) -> np.ndarray:
    """Grasp-point speed cap at distance d from a contact end."""
    near = V_NEAR + (V_AT_D - V_NEAR) * np.clip(d / D_NEAR, 0.0, 1.0)
    return np.where(d < D_NEAR, np.minimum(near, cap), cap)


def _end_d(P, end, near_end) -> np.ndarray:
    """Distance to contact at the end of the path."""
    off = float(near_end) if isinstance(near_end, float) else 0.0
    return np.maximum(np.linalg.norm(P - end, axis=1) - off, 0.0)


def law(
    qs,
    caps: Caps,
    tcp=None,
    *,
    near_start: bool = False,
    near_end: bool | float = False,
    holding: bool = False,
    cart_cap: float | None = None,
    min_steps: int = 0,
    steps: int | None = None,
    marks=None,
    prev=None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return joint targets and source indices, or None if infeasible. A splice preserves its initial speed."""
    import toppra as ta
    import toppra.algorithm as algo
    import toppra.constraint as con

    qs = np.asarray(qs, float)
    kept_all = qs
    kept = np.where(np.r_[True, np.abs(np.diff(qs, axis=0)).max(axis=1) > 1e-7])[0]
    qs = qs[kept]
    if len(qs) < 2:  # Hold the endpoint.
        if prev is not None and np.abs(qs[-1] - np.asarray(prev[-1], float)).max() > 1e-7:
            return None  # Moving starts need braking time.
        n = max(steps or min_steps, 1)
        return np.repeat(qs[-1:], n, axis=0), np.full(n, kept[-1])
    pos = {int(j): i for i, j in enumerate(kept)}
    ki = _knots(qs, KNOT_RAD, None if marks is None else [pos[m] for m in marks if m in pos])
    if len(ki) == 2:  # Preserve the turning point.
        far = int(np.argmax(np.linalg.norm(qs - qs[0], axis=1)))
        if 0 < far < len(qs) - 1:
            ki = np.array([0, far, len(qs) - 1])
    gaps = np.linalg.norm(np.diff(qs[ki], axis=0), axis=1)
    ki = ki[np.r_[True, gaps > 1e-9]]  # strictly increasing arc length
    kq = qs[ki]
    if len(kq) == 2:  # a straight joint move: a midpoint keeps the cubic straight
        kq = np.vstack([kq[0], 0.5 * (kq[0] + kq[1]), kq[1]])
        ki = np.array([ki[0], ki[0], ki[1]])
    ss = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(kq, axis=0), axis=1))]
    if len(kq) < 2 or ss[-1] < 1e-9:
        if prev is not None and np.abs(qs[0] - np.asarray(prev[-1], float)).max() > 1e-7:
            return None  # as above: a moving arm cannot stop in one step
        n = max(steps or min_steps, 1)
        return np.repeat(qs[-1:], n, axis=0), np.full(n, kept[-1])
    S = float(ss[-1])
    sd0 = 0.0
    if prev is not None:  # Preserve the incoming tangent.
        v0 = (np.asarray(qs[0], float) - np.asarray(prev[-1], float)) * FPS
        sp = float(np.linalg.norm(v0))
        if sp > 1e-6:
            path = ta.SplineInterpolator(ss, kq, bc_type=((1, v0 / sp), "not-a-knot"))
            sd0 = sp
        else:
            path = ta.SplineInterpolator(ss, kq)
    else:
        path = ta.SplineInterpolator(ss, kq)
    grid = np.linspace(0.0, S, max(40, int(np.ceil(S / 0.01)) + 1))
    cons = [con.JointAccelerationConstraint(np.full(qs.shape[1], caps.a))]
    vmax = np.full(qs.shape[1], caps.v)
    if tcp is not None:
        P = np.array([tcp(q) for q in path(grid)])
        ps = np.gradient(P, grid, axis=0)
        speed_cap = np.full(len(grid), V_HOLD if holding else np.inf)
        if holding and HOLD_CAP is not None:
            speed_cap = np.minimum(speed_cap, HOLD_CAP(P))
        if cart_cap is not None:  # Per-sample or global speed cap.
            cc = np.broadcast_to(np.asarray(cart_cap, float), (len(kept_all),))[kept]
            kk = np.clip(np.searchsorted(ss, grid, side="right") - 1, 0, len(ki) - 1)
            speed_cap = np.minimum(speed_cap, cc[ki[kk]])
        if near_start:
            speed_cap = np.minimum(speed_cap, _cart_speed_cap(np.linalg.norm(P - P[0], axis=1), speed_cap))
        if near_end:
            speed_cap = np.minimum(speed_cap, _cart_speed_cap(_end_d(P, P[-1], near_end), speed_cap))
        pn = np.linalg.norm(ps, axis=1)

        def vlim(s):
            i = min(int(np.searchsorted(grid, s)), len(grid) - 1)
            qd = np.abs(path(s, 1))
            sd_max = speed_cap[i] / pn[i] if pn[i] > 1e-6 else np.inf  # ds/dt from the grasp-point cap
            v = np.minimum(vmax, np.maximum(qd * sd_max, 1e-9))
            return np.c_[-v, v]

        cons.append(con.JointVelocityConstraintVarying(vlim))
        if holding:

            def acc(q, qd, qdd):  # grasp-point acceleration J qdd + qd' H qd, by central differences
                e = 1e-4
                lin = (tcp(q + e * qdd) - tcp(q - e * qdd)) / (2 * e)
                quad = (tcp(q + e * qd) - 2 * tcp(q) + tcp(q - e * qd)) / (e * e)
                return lin + quad

            F = np.vstack([np.eye(3), -np.eye(3)])
            g = np.full(6, A_HOLD)
            cons.append(con.SecondOrderConstraint(acc, lambda q: F, lambda q: g, qs.shape[1]))
    else:
        cons.append(con.JointVelocityConstraint(np.c_[-vmax, vmax]))
    try:
        inst = algo.TOPPRA(cons, path, gridpoints=grid)
        _, sd, _ = inst.compute_parameterization(sd0, 0)
    except Exception:  # noqa: BLE001 - toppra's numerical failures
        sd = None
    if sd is None or not np.all(np.isfinite(sd)):
        return None
    sd = np.maximum(sd, 0.0)
    ds = np.diff(grid)
    tg = np.r_[0.0, np.cumsum(2 * ds / np.maximum(sd[:-1] + sd[1:], 1e-9))]
    quintic = None
    if sd0 == 0:  # a move that reaches no cruise: the minimum-jerk shape instead
        top = sd.max()
        cruise = np.diff(tg)[(sd[:-1] >= 0.95 * top) & (sd[1:] >= 0.95 * top)].sum() / max(tg[-1], 1e-9)
        if cruise < CRUISE_MIN:
            quintic = _quintic_T(path, S, caps, tcp, speed_cap if tcp is not None else None, grid, holding)
            # A local speed limit can stretch the whole quintic.
            w0 = max(1, int(round(2 * caps.a / caps.j * HZ)))
            if quintic > (tg[-1] + w0 / HZ) * QUINTIC_SLACK:
                quintic = None
    if quintic is not None:
        T = np.ceil(quintic * HZ) / HZ
        tq = np.r_[np.arange(0.0, T, 1.0 / HZ), T]
        uq = tq / T
        s_f = S * uq**3 * (10 - 15 * uq + 6 * uq**2)
    else:
        t = np.arange(0.0, tg[-1], 1.0 / HZ)
        if len(t) < 3:
            t = np.linspace(0.0, tg[-1], 4)[:-1]
        i = np.clip(np.searchsorted(tg, t, side="right") - 1, 0, len(grid) - 2)
        h = t - tg[i]
        acc_s = (sd[i + 1] ** 2 - sd[i] ** 2) / (2 * np.maximum(ds[i], 1e-12))
        sdot = np.maximum(sd[i] + acc_s * h, 0.0)
        w = max(1, int(round(2 * caps.a / caps.j * HZ)))
        if sd0 > 0:  # Pad with the incoming speed before filtering.
            sdot = np.convolve(np.r_[np.full(w - 1, sd0), sdot, np.zeros(w)], np.ones(w) / w, mode="valid")
        else:
            sdot = np.convolve(np.r_[sdot, 0.0], np.ones(w) / w)  # full: rest kept, distance kept, w/HZ added
        if sd0 > 0 and np.isfinite(sdot).all() and sdot.sum() > 0:
            # Correct integrated distance without changing the initial speed.
            ramp = np.arange(len(sdot)) / max(len(sdot) - 1, 1)
            i0, i1 = sdot.sum() / HZ, (sdot * ramp).sum() / HZ
            c = 1.0 + (S - i0) / max(i1, 1e-12)
            if c <= 0:
                return None
            sdot = sdot * (1.0 + (c - 1.0) * ramp)
        s_f = np.r_[0.0, np.cumsum(sdot) / HZ]
        if not np.isfinite(s_f[-1]) or s_f[-1] <= 0:
            return None
        s_f *= S / s_f[-1]
    T = (len(s_f) - 1) / HZ
    return _emit(
        s_f,
        T,
        path,
        qs,
        kept,
        ki,
        ss,
        caps,
        tcp,
        near_start,
        near_end,
        holding,
        cart_cap,
        kept_all,
        P if tcp is not None else None,
        min_steps,
        steps,
        prev,
    )


def _quintic_T(path, S, caps, tcp, speed_cap, grid, holding) -> float:
    """Find the shortest feasible minimum-jerk duration."""
    u = np.linspace(0.0, 1.0, 401)
    s = S * u**3 * (10 - 15 * u + 6 * u**2)
    q = path(s)
    du = u[1] - u[0]
    v1 = np.abs(np.diff(q, axis=0)).max() / du
    a1 = np.abs(np.diff(q, 2, axis=0)).max() / du**2
    j1 = np.abs(np.diff(q, 3, axis=0)).max() / du**3
    T = max(v1 / caps.v, np.sqrt(a1 / caps.a), np.cbrt(j1 / caps.j), 1.0 / HZ)
    if tcp is not None:
        p = np.array([tcp(x) for x in q])
        pv = np.linalg.norm(np.diff(p, axis=0), axis=1) / du
        cap = np.interp(0.5 * (s[1:] + s[:-1]), grid, speed_cap)
        T = max(T, float((pv / np.maximum(cap, 1e-9)).max()))
        if holding:
            T = max(T, float(np.sqrt(np.abs(np.diff(p, 2, axis=0)).max() / du**2 / A_HOLD)))
    return T


def _emit(
    s_f,
    T,
    path,
    qs,
    kept,
    ki,
    ss,
    caps,
    tcp,
    near_start,
    near_end,
    holding,
    cart_cap,
    kept_all,
    P,
    min_steps,
    steps,
    prev,
):
    """Sample the profile at control frequency and check motion limits."""

    def sample(n):
        tk = np.arange(1, n + 1) / n * T  # n samples spread over the profile: a uniform dilation of time
        sk = np.interp(tk, np.arange(len(s_f)) / HZ, s_f)
        src = kept[ki[np.clip(np.searchsorted(ss, sk, side="right") - 1, 0, len(ki) - 1)]]
        return path(sk), src

    n = max(int(np.ceil(T * FPS - 1e-9)), min_steps, 1)
    if steps is not None:
        n = steps
    for _ in range(4):
        out, src = sample(n)
        if prev is not None:  # the commands already sent, then this law's
            e = np.vstack([np.asarray(prev, float)[-2:], qs[:1], out, out[-1:], out[-1:]])
        else:
            e = np.vstack([qs[:1], qs[:1], out, out[-1:], out[-1:]])
        r = [
            np.abs(np.diff(e, axis=0)).max() * FPS / caps.v,
            np.sqrt(np.abs(np.diff(e, 2, axis=0)).max() * FPS**2 / caps.a),
            np.cbrt(np.abs(np.diff(e, 3, axis=0)).max() * FPS**3 / caps.j),
        ]
        if tcp is not None:
            pe = np.array([tcp(q) for q in e])
            v = np.linalg.norm(np.diff(pe, axis=0), axis=1) * FPS
            cap_k = np.full(len(v), V_HOLD if holding else np.inf)
            if cart_cap is not None:  # Use the arrival sample's cap.
                cc = np.broadcast_to(np.asarray(cart_cap, float), (len(kept_all),))
                lead = len(v) - len(src) - 2  # Steps preceding the first sample.
                arrive = np.r_[np.zeros(lead, int), src, src[-1:], src[-1:]]
                cap_k = np.minimum(cap_k, cc[arrive])
            mid = 0.5 * (pe[1:] + pe[:-1])
            if holding and HOLD_CAP is not None:
                cap_k = np.minimum(cap_k, HOLD_CAP(mid))
            for flag, end in ((near_start, P[0]), (near_end, P[-1])):
                if flag:
                    d = _end_d(mid, end, flag if flag is near_end else True)
                    cap_k = np.minimum(cap_k, _cart_speed_cap(d, cap_k))
            r.append((v / cap_k).max())
            if holding:
                r.append(np.sqrt(np.abs(np.diff(pe, 2, axis=0)).max() * FPS**2 / A_HOLD))
                if ROT is not None:
                    re = np.array([ROT(q) for q in e])
                    w = np.array([Rotation.from_matrix(re[i + 1] @ re[i].T).as_rotvec() for i in range(len(re) - 1)])
                    w *= FPS
                    r.append(np.linalg.norm(w, axis=1).max() / W_HOLD)
                    r.append(np.sqrt(np.linalg.norm(np.diff(w, axis=0), axis=1).max() * FPS / ALPHA_HOLD))
        if not np.all(np.isfinite(r)):
            return None
        lam = max(1.0, *r)
        if lam <= 1.0 + 1e-6:
            return out, src
        if steps is not None or prev is not None:  # a fixed count or a moving start: no dilation, the caller decides
            return None
        n = int(np.ceil(n * lam))
    return None
