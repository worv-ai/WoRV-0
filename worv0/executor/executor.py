"""Execute keyposes one control step at a time. A continuation preserves deadlines and active guards."""

from __future__ import annotations

import copy
import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from worv0 import ak4
from worv0.executor import timelaw
from worv0.executor.path import shape
from worv0.executor.types import Step

NOMINAL_M_S = 0.3  # Shapes pass tangents only. The time law sets speed.
GRIP_MIN, GRIP_MAX, GRIP_STILL = 4, 20, 0.003  # wait grip
ARM_TOL, ARM_MAX, JAM_M = 0.01, 25, 0.05  # wait arm
MOVING = 1e-7  # rad per step: the arm is moving
SPLICES = (3, 6, 12, 24)  # Look ahead for a feasible splice.
CART_MAX = 240  # longest Cartesian (tracking) run searched, steps
BRANCH_ITERS = 150  # IK iterations per branch seed (``branches``)
BRANCH_SAME_RAD = 0.05  # branch solutions this close (every joint) are one


def _law(rb, k, qs, *, holding: bool, held=True, near_start=False, near_end=False, seg=None, prev=None, steps=None):
    """Apply the robot's motion limits, including tighter limits while carrying an object."""
    tcp = lambda q: k.tcp(q)[0]  # noqa: E731
    timelaw.ROT = (lambda q: k.tcp(q)[1]) if holding else None
    timelaw.HOLD_CAP = None
    keep = (timelaw.FPS, timelaw.A_HOLD, timelaw.W_HOLD, timelaw.ALPHA_HOLD, timelaw.V_HOLD)
    timelaw.FPS = rb.fps
    timelaw.A_HOLD, timelaw.W_HOLD, timelaw.ALPHA_HOLD = rb.hold_caps
    timelaw.V_HOLD = rb.v_hold if held else float("inf")
    try:
        marks = None if seg is None else np.where(np.diff(seg) != 0)[0]
        v_free = getattr(rb, "v_free", float("inf"))  # the robot's grasp-point cruise cap, as the law's own cap
        return timelaw.law(
            qs, rb.caps, tcp, near_start=near_start, near_end=near_end, holding=holding, marks=marks, prev=prev,
            steps=steps, cart_cap=v_free if np.isfinite(v_free) else None,
        )  # fmt: skip
    finally:
        timelaw.ROT = None
        timelaw.FPS, timelaw.A_HOLD, timelaw.W_HOLD, timelaw.ALPHA_HOLD, timelaw.V_HOLD = keep


def _ik(rb, k, p, R, q, lo, hi):
    """Retry bounded IK with full joint limits, then use the arm solver."""
    q1, em, er = k.solve(p, R, q, lo=lo, hi=hi)
    tol_m, tol_rad = rb.ik_tol
    if em <= tol_m and er <= tol_rad:
        return q1, em, er
    q1, em, er = k.solve(p, R, q, iters=200, lo=rb.articulation[:, 0], hi=rb.articulation[:, 1])
    arm = getattr(k, "arm", None)
    if (em > tol_m or er > tol_rad) and arm is not None:
        q2, _ = arm.solve(np.asarray(p, float), np.asarray(R, float), q)
        p2, r2 = k.tcp(q2)
        em2 = float(np.linalg.norm(p2 - np.asarray(p, float)))
        er2 = float(np.linalg.norm(Rotation.from_matrix(np.asarray(R, float) @ r2.T).as_rotvec()))
        if em2 + 0.1 * er2 < em + 0.1 * er:
            q1, em, er = np.asarray(q2, float), em2, er2
    return q1, em, er


def _ik_path(rb, k, q0, P, R):
    """Seed each IK solve with the previous sample."""
    qs, q = [np.asarray(q0, float)], np.asarray(q0, float)
    lo, hi = np.minimum(k.box[:, 0], q), np.maximum(k.box[:, 1], q)
    for i in range(1, len(P)):
        q1, em, er = _ik(rb, k, P[i], R[i], q, lo, hi)
        lo, hi = np.maximum(lo, np.minimum(k.box[:, 0], q1)), np.minimum(hi, np.maximum(k.box[:, 1], q1))
        if em > rb.ik_tol[0] or er > rb.ik_tol[1]:
            p = np.round(np.asarray(P[i]) * 100, 1).tolist()
            return (
                None,
                f"unreachable: IK misses by {em * 1000:.1f} mm, {np.degrees(er):.1f} deg at {p} ({i}/{len(P) - 1})",
            )
        if np.abs(q1 - q).max() > rb.max_jump:
            return None, "unreachable: IK branch change"
        qs.append(q1)
        q = q1
    return np.array(qs), ""


def reaches(rb, k, p, R, seed) -> bool:
    """Check reachability from the given seed."""
    q, em, er = _ik(
        rb, k, np.asarray(p, float), np.asarray(R, float), np.asarray(seed, float), k.box[:, 0], k.box[:, 1]
    )
    return em <= rb.ik_tol[0] and er <= rb.ik_tol[1]


def _self_ok(rb, k, qs) -> str:
    return rb.self_check(k, qs)


def branches(rb, k, p, R, q0) -> list[np.ndarray]:
    """Find feasible IK solutions on alternative branches."""
    seeds = getattr(rb, "branch_seeds", None)
    if seeds is None:
        return []
    q0, p, R = np.asarray(q0, float), np.asarray(p, float), np.asarray(R, float)
    tol_m, tol_rad = rb.ik_tol
    out = []
    for s in seeds(k, q0):
        q, em, er = k.solve(p, R, s, iters=BRANCH_ITERS, lo=k.box[:, 0], hi=k.box[:, 1])
        if em > tol_m or er > tol_rad or k.margin(q) < 0:
            continue
        if any(np.abs(q - x).max() < BRANCH_SAME_RAD for x in out):
            continue
        out.append(q)
    return sorted(out, key=lambda q: (float(np.abs(q - q0).max()), float(np.abs(q - q0).sum())))


def plan_line(rb, k, q0, poses, *, holding, near_start, touch, prev=None, steps=None, held=True):
    """Plan joint targets through pass keys to a final stop."""
    p0, r0 = k.tcp(q0)
    ps = np.array([p0] + [np.asarray(p, float) for p, _ in poses])
    rs = np.array([r0] + [np.asarray(r, float) for _, r in poses])
    P, R, S = shape(ps, rs, [NOMINAL_M_S] * (len(ps) - 1))
    qs, why = _ik_path(rb, k, q0, P, R)
    if qs is None:
        return None, None, why
    why = _self_ok(rb, k, qs)
    if why:
        return None, None, why
    got = _law(
        rb, k, qs, holding=holding, held=held, near_start=near_start, near_end=touch, seg=S, prev=prev, steps=steps
    )
    if got is None:
        return None, None, "timing"
    out, src = got
    why = _final(rb, k, q0, out)
    if why:
        return None, None, why
    return [q.copy() for q in out], [int(S[i]) for i in src], ""


def _final(rb, k, q0, out) -> str:
    """Check interpolated commands against joint limits."""
    lo = np.minimum(rb.articulation[:, 0], np.asarray(q0, float))
    hi = np.maximum(rb.articulation[:, 1], np.asarray(q0, float))
    out = np.asarray(out, float)
    if len(out) and (np.any(out < lo - 1e-6) or np.any(out > hi + 1e-6)):
        return "interpolated commands leave the joint limits"
    return _self_ok(rb, k, np.vstack([np.asarray(q0, float)[None], out])) if len(out) else ""


def plan_joints(rb, k, q0, q1, *, holding, prev=None, steps=None, held=True):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    if k.margin(q1) < 0:
        return None, "unreachable: outside the joint box"
    n = max(2, int(np.ceil(np.abs(q1 - q0).max() / 0.02)))
    qs = q0 + (q1 - q0) * (np.arange(n + 1) / n)[:, None]
    why = _self_ok(rb, k, qs)
    if why:
        return None, why
    got = _law(rb, k, qs, holding=holding, held=held, prev=prev, steps=steps)
    if got is None:
        return None, "timing"
    why = _final(rb, k, q0, got[0])
    if why:
        return None, why
    return [q.copy() for q in got[0]], ""


def _quintic(x0, v0, a0, x1, v1, T, t):
    """Fit a quintic to position, velocity and acceleration at both ends."""
    T2, T3, T4, T5 = T * T, T**3, T**4, T**5
    c0, c1, c2 = x0, v0, a0 / 2
    d = x1 - (c0 + c1 * T + c2 * T2)
    dv = v1 - (c1 + 2 * c2 * T)
    da = -2 * c2
    c3 = (10 * d - 4 * dv * T + 0.5 * da * T2) / T3
    c4 = (-15 * d + 7 * dv * T - da * T2) / T4
    c5 = (6 * d - 3 * dv * T + 0.5 * da * T2) / T5
    t = np.asarray(t, float)[:, None]
    return c0 + c1 * t + c2 * t**2 + c3 * t**3 + c4 * t**4 + c5 * t**5


def caps_ok(rb, k, sent, out, holding: bool, held=True) -> bool:
    """Check motion limits across the splice with previously sent commands."""
    fps, caps, (a_hold, w_hold, alpha_hold) = rb.fps, rb.caps, rb.hold_caps
    e = np.vstack([np.asarray(sent, float)[-3:], np.asarray(out, float)])
    if np.abs(np.diff(e, axis=0)).max() * fps > caps.v * (1 + 1e-6):
        return False
    v_free = getattr(rb, "v_free", float("inf"))
    if np.isfinite(v_free):
        pe = np.array([k.tcp(q)[0] for q in e])
        if np.linalg.norm(np.diff(pe, axis=0), axis=1).max() * fps > v_free * (1 + 1e-6):
            return False
    if len(e) > 2 and np.abs(np.diff(e, 2, axis=0)).max() * fps**2 > caps.a * (1 + 1e-6):
        return False
    if len(e) > 3 and np.abs(np.diff(e, 3, axis=0)).max() * fps**3 > caps.j * (1 + 1e-6):
        return False
    if holding:
        tcp = [k.tcp(q) for q in e]
        pe = np.array([p for p, _ in tcp])
        if held and np.linalg.norm(np.diff(pe, axis=0), axis=1).max() * fps > rb.v_hold * (1 + 1e-6):
            return False
        if len(pe) > 2 and np.abs(np.diff(pe, 2, axis=0)).max() * fps**2 > a_hold * (1 + 1e-6):
            return False
        w = np.array([Rotation.from_matrix(tcp[i + 1][1] @ tcp[i][1].T).as_rotvec() for i in range(len(tcp) - 1)])
        w *= fps
        if len(w) and np.linalg.norm(w, axis=1).max() > w_hold * (1 + 1e-6):
            return False
        if len(w) > 1 and np.linalg.norm(np.diff(w, axis=0), axis=1).max() * fps > alpha_hold * (1 + 1e-6):
            return False
    return True


def plan_cartesian(rb, k, sent, p1, R1, v1, n, holding, held=True):
    """Reach the target at velocity v1 in n steps. Return None on IK or limit failure."""
    sent, fps = [np.asarray(q, float) for q in sent], rb.fps
    P = np.array([k.tcp(q)[0] for q in sent[-3:]])
    while len(P) < 3:
        P = np.vstack([P[:1], P])
    x0, v0, a0 = P[-1], (P[-1] - P[-2]) * fps, (P[-1] - 2 * P[-2] + P[-3]) * fps**2
    T = n / fps
    t = np.arange(1, n + 1) / fps
    pos = _quintic(x0, v0, a0, np.asarray(p1, float), np.asarray(v1, float), T, t)
    r0 = k.tcp(sent[-1])[1]
    u = t / T
    sl = Slerp([0, 1], Rotation.from_matrix([r0, np.asarray(R1, float)]))
    rots = sl(u**3 * (10 - 15 * u + 6 * u**2)).as_matrix()
    out, q = [], sent[-1]
    lo, hi = np.minimum(k.box[:, 0], q), np.maximum(k.box[:, 1], q)
    for p, r in zip(pos, rots, strict=True):
        q1, em, er = _ik(rb, k, p, r, q, lo, hi)
        if em > rb.ik_tol[0] or er > rb.ik_tol[1] or np.abs(q1 - q).max() > rb.max_jump:
            return None
        out.append(q1)
        q = q1
    if not caps_ok(rb, k, sent, out, holding, held) or _self_ok(rb, k, np.vstack([sent[-1:], out])):
        return None
    return out


def _world_key(key: ak4.Key, base) -> dict:
    pb, Rb = base
    return {
        "p": None if key.p is None else (Rb @ key.p + pb).tolist(),
        "R": None if key.R is None else (Rb @ key.R).tolist(),
        "mode": key.mode,
        "at": key.at,
        "grip": key.grip,
        "guard": key.guard,
        "dwell": key.dwell,
        "track": None if key.track is None else (Rb @ key.track).tolist(),
        "sync": key.sync,
    }


class Executor:
    """Use the robot base pose to transform keyposes into world coordinates."""

    def __init__(self, robot, base, rates):
        self.robot = robot
        self.id = robot.executor_id
        self.kin = {s: robot.kin(s) for s in robot.sides}
        self.base = (np.asarray(base[0], float), np.asarray(base[1], float))
        self.rates = rates
        self.s: dict = {}

    def reset(self, initial: dict) -> None:
        """Initialize each arm from its joints, gripper opening and rest posture."""
        rest = initial.get("rest") or initial["q"]
        self.s = {
            "t": 0,
            "decided": None,
            "next": 0,
            "event": False,
            "arms": {
                side: {
                    "q": list(map(float, initial["q"][side])),
                    "hist": [list(map(float, initial["q"][side]))] * 2,
                    "g": float(initial["g"][side]),
                    "felt": float(initial["g"][side]),
                    "rest": list(map(float, rest[side])),
                    "phases": [],
                    "status": [],
                    "contact": False,
                    "ride": None,
                }
                for side in self.robot.sides
            },
        }

    def snapshot(self) -> dict:
        return copy.deepcopy(self.s)

    def restore(self, state: dict) -> None:
        self.s = copy.deepcopy(state)

    def due(self) -> bool:
        """The coming step is a decision."""
        s = self.s
        if s["decided"] is None:
            return True
        t, row = s["t"], self.rates.row_steps
        if t % row or t - s["decided"] < row:
            return False
        return s["event"] or t >= s["next"]

    def begin(self, act: str | None) -> None:
        """Apply a decision. Brake on missing or invalid commands."""
        s = self.s
        got = ak4.parse(act, arms=len(self.robot.sides)) if act else None
        s["decided"], s["event"] = s["t"], False
        if got is None:
            s["next"] = s["t"] + self.rates.row_steps
            for side in self.robot.sides:
                s["arms"][side]["status"] = []
                self._hold(side)  # (a pending arrival's lateness is reported with the refusal)
                s["arms"][side]["status"].append("refused")
            return
        s["next"] = s["t"] + int(got.next)
        for side in self.robot.sides:
            s["arms"][side]["status"] = []
        groups = {}
        for side, a in zip(self.robot.sides, got.arms, strict=True):
            st = s["arms"][side]
            if a.kind == "hold":
                self._hold(side)
                continue
            keys = [_world_key(k, self.base) for k in a.keys]
            if a.kind == "continue":
                st["phases"] += self._phases(keys, self._plan_end(side))
                continue
            self._replace(side, keys)
            first = st["phases"][0] if st["phases"] else None
            if first is not None and first["kind"] == "run" and first["keys"] and first["keys"][-1]["sync"]:
                groups[side] = first
        if len(groups) == 2:
            self._sync(groups)

    def step(self, measured: dict) -> Step:
        """Advance one step using measured joints and gripper openings."""
        s = self.s
        out = {}
        for side in self.robot.sides:
            out[side] = self._step_arm(side, measured[side])
        s["t"] += 1
        sides = self.robot.sides  # per arm its joints, then the openings (two arms: left first)
        cmd = np.concatenate([*(out[side][0] for side in sides), [out[side][1] for side in sides]])
        return Step(cmd, "ok", {side: list(s["arms"][side]["status"]) for side in self.robot.sides})

    def report(self) -> dict:
        """Report commanded velocity, destination, remaining steps and execution status per arm."""
        out = {}
        pb, Rb = self.base
        for side in self.robot.sides:
            st, k = self.s["arms"][side], self.kin[side]
            p1 = k.tcp(np.asarray(st["q"], float))[0]
            p0 = k.tcp(np.asarray(st["hist"][-1], float))[0]
            dest, left = None, 0
            for ph in st["phases"]:
                if ph["kind"] == "run":
                    end = ph.get("end")
                    if end is not None:
                        dest = Rb.T @ (np.asarray(end, float) - pb)
                    cmds = ph.get("cmds")
                    left += (len(cmds) - ph["k"]) if cmds is not None else 0
                    break
                left += max(0, ph.get("n", 0) - ph.get("k", 0)) if ph["kind"] == "dwell" else 0
            out[side] = {
                "v": (Rb.T @ ((p1 - p0) * self.robot.fps)).tolist(),
                "to": None if dest is None else dest.tolist(),
                "left": int(left),
                "status": list(st["status"]),
            }
        return out

    def busy(self, side: str) -> bool:
        return bool(self.s["arms"][side]["phases"])

    def commanded(self, side: str) -> tuple[np.ndarray, float]:
        st = self.s["arms"][side]
        return np.asarray(st["q"], float), float(st["g"])

    def _plan_end(self, side: str):
        """Return the final planned world pose."""
        st = self.s["arms"][side]
        for ph in reversed(st["phases"]):
            if ph["kind"] == "run" and ph.get("end") is not None:
                return ph["end"], ph["endR"]
        p, r = self.kin[side].tcp(np.asarray(st["q"], float))
        return p.tolist(), r.tolist()

    def _phases(self, keys: list, start) -> list:
        """Split keys into runs ending at stops, followed by optional guards."""
        out, run, (p, R) = [], [], start
        for key in keys:
            if key["mode"] != "rest":
                key = dict(key, p=key["p"] if key["p"] is not None else p, R=key["R"] if key["R"] is not None else R)
                p, R = key["p"], key["R"]
            run.append(key)
            if key["mode"] == "pass":
                continue
            if len(run) > 1 and (key["mode"] in ("free", "rest") or key["track"] is not None):
                # Joint and tracked moves target only the last key.
                for x in run[:-1]:
                    out.append({"kind": "run", "keys": [dict(x, mode="stop")], "cmds": None, "k": 0, "end": x["p"],
                                "endR": x["R"], "deadline": None})  # fmt: skip
                run = [key]
            end = None if key["mode"] == "rest" else (key["p"], key["R"])
            out.append({"kind": "run", "keys": run, "cmds": None, "k": 0, "end": end and end[0],
                        "endR": end and end[1], "deadline": None})  # fmt: skip
            if key["at"] is not None:
                out[-1]["deadline"] = self.s["t"] + int(key["at"])
            if key["guard"] == "dwell":
                out.append({"kind": "dwell", "n": int(key["dwell"]), "k": 0})
            elif key["guard"] in ("wait grip", "wait arm"):
                out.append({"kind": key["guard"].replace(" ", "_"), "k": 0, "last": None})
            run = []
            if key["mode"] == "rest":
                p, R = None, None  # resolved when the run is planned
        return out

    def _moving(self, side: str) -> bool:
        """Check for motion using the last two commands and arrival state."""
        st = self.s["arms"][side]
        if st.get("at_rest") == st["q"]:
            return False
        return float(np.abs(np.asarray(st["q"]) - np.asarray(st["hist"][-1])).max()) > MOVING

    def _pending(self, side: str) -> bool:
        """Handle a pending arrival before replacing the plan."""
        st = self.s["arms"][side]
        ph = st["phases"][0] if st["phases"] else None
        if ph is not None and ph["kind"] == "run" and ph.get("cmds") is not None and ph["k"] >= len(ph["cmds"]):
            if self._settling(ph):
                before = st["g"]
                self._late_arrival(side, ph)
                self._arrive(side, ph)
                st["phases"].pop(0)
                return st["g"] != before
        return False

    def _late_arrival(self, side: str, ph: dict) -> None:
        """A settled arrival past its run's deadline reports how late it is."""
        if ph["deadline"] is not None and self.s["t"] > ph["deadline"] and ph.get("settle"):
            self.s["arms"][side]["status"].append(f"late {self.s['t'] - ph['deadline']}")

    def _hold(self, side: str) -> None:
        """Stop where commanded: a moving arm brakes along its path."""
        st = self.s["arms"][side]
        self._pending(side)
        st["phases"] = self._stopping(side)
        st["ride"] = None

    def _stopping(self, side: str) -> list:
        """Brake along the active path if the arm is moving."""
        st = self.s["arms"][side]
        if not self._moving(side):
            return []
        brake = self._brake(side)
        if brake is not None:
            return [brake]
        cur = st["phases"][0] if st["phases"] else None
        if cur is not None and cur["kind"] == "run" and cur.get("cmds") and cur["k"] < len(cur["cmds"]):
            rest = cur["cmds"][cur["k"] :]
            return [{**self._ready_run([c[0] for c in rest], st["g"]), "cmds": copy.deepcopy(rest)}]
        return []

    def _brake(self, side: str):
        """Find a feasible stop under the motion limits."""
        st, k = self.s["arms"][side], self.kin[side]
        sent = [np.asarray(x, float) for x in (*st["hist"], st["q"])]
        holding, held = st["g"] < self.robot.closed, self._held(st)
        ahead = []
        cur = st["phases"][0] if st["phases"] else None
        if cur is not None and cur["kind"] == "run" and cur.get("cmds"):
            ahead = [np.asarray(c[0], float) for c in cur["cmds"][cur["k"] :]]
        n = 2
        while n <= len(ahead):
            got = _law(self.robot, k, np.vstack([sent[-1:], ahead[:n]]), holding=holding, held=held, prev=sent[-3:-1])
            if got is not None:
                return self._ready_run(got[0], st["g"])
            n *= 2
        p0 = k.tcp(sent[-1])
        for t_stop in (6, 9, 15, 24):  # a Cartesian stop: the velocity decays to rest
            fps = self.robot.fps
            v0 = (p0[0] - k.tcp(sent[-2])[0]) * fps
            got = plan_cartesian(
                self.robot, k, sent, p0[0] + v0 * t_stop / fps / 2, p0[1], np.zeros(3), t_stop, holding, held
            )
            if got is not None:
                return self._ready_run(got, st["g"])
        return None

    def _held(self, st) -> bool:
        """Detect an object from the gap between commanded and measured closure."""
        return st["g"] < self.robot.closed and st.get("felt", 1.0) > self.robot.empty_opening

    def _ready_run(self, qs, g) -> dict:
        """A run already timed (a brake): its commands, no keys."""
        return {"kind": "run", "keys": [], "cmds": [[list(map(float, q)), float(g)] for q in qs], "k": 0,
                "end": None, "endR": None, "deadline": None, "brake": True}  # fmt: skip

    def _replace(self, side: str, keys: list) -> None:
        st = self.s["arms"][side]
        sent_first = self._pending(side)
        start = self.kin[side].tcp(np.asarray(st["q"], float))
        phases = self._phases(keys, (start[0].tolist(), start[1].tolist()))
        st["ride"] = None if not phases else st["ride"]
        if not self._moving(side):
            first_sync = (
                bool(phases)
                and phases[0]["kind"] == "run"
                and bool(phases[0]["keys"])
                and phases[0]["keys"][-1]["sync"]
            )
            # Send grip changes first unless both arms start together.
            st["phases"] = ([{"kind": "dwell", "n": 1, "k": 0}] if sent_first and not first_sync else []) + phases
            st["ride"] = None
            return
        # Try progressively later splice points.
        sent = [np.asarray(x, float) for x in (*st["hist"], st["q"])]
        cur = st["phases"][0] if st["phases"] and st["phases"][0]["kind"] == "run" else None
        ahead = (
            [] if cur is None or not cur.get("cmds") else [np.asarray(c[0], float) for c in cur["cmds"][cur["k"] :]]
        )
        # Exhaust the current IK branch before switching.
        tries = [(x, False) for x in (0, *SPLICES, len(ahead))]
        if getattr(self.robot, "branch_seeds", None) is not None:
            tries.append((0, True))
        for extra, branch in tries:
            if extra > len(ahead):
                continue
            path = sent + ahead[:extra]
            if ahead and extra == len(ahead):  # The segment ends at rest.
                path = path + [ahead[-1]] * 2
            first = copy.deepcopy(phases[0]) if phases else None
            if first is None or first["kind"] != "run":
                break
            ok = self._plan_run(side, first, sent=path, start_step=self.s["t"] + extra, dry=True, branch=branch)
            if ok:
                keep = []
                if extra:
                    keep = [{**copy.deepcopy(cur), "cmds": cur["cmds"][cur["k"] : cur["k"] + extra], "k": 0,
                             "end": None, "endR": None, "deadline": None, "keys": [], "brake": False}]  # fmt: skip
                st["phases"] = keep + [first] + phases[1:]
                if extra:
                    st["status"].append(f"spliced {extra}")
                return
        st["phases"] = self._stopping(side)
        st["status"].append("rejected")
        why = (first or {}).get("why", "") if phases else ""
        self.s.setdefault("why", []).append([self.s["t"], side, f"moving: {why}"])
        self.s["event"] = True

    def _sync(self, groups: dict) -> None:
        """Plan synchronized runs with a shared duration."""
        plans = {}
        for side, ph in groups.items():
            trial = copy.deepcopy(ph)
            if not self._plan_run(side, trial, dry=True):
                plans = None
                break
            plans[side] = trial
        if plans is not None:
            n = max(len(p["cmds"]) for p in plans.values())
            for side, ph in groups.items():
                trial = copy.deepcopy(ph)
                if not self._plan_run(side, trial, dry=True, steps=n):
                    plans = None
                    break
                plans[side] = trial
        if plans is not None:
            qa = [np.asarray(c[0], float) for c in plans["left"]["cmds"]] or [np.asarray(self.s["arms"]["left"]["q"])]
            qb = [np.asarray(c[0], float) for c in plans["right"]["cmds"]] or [
                np.asarray(self.s["arms"]["right"]["q"])
            ]
            if not self.robot.arms_clear(self.kin["left"], qa, self.kin["right"], qb):
                plans = None
        for side, ph in groups.items():
            st = self.s["arms"][side]
            if plans is None:
                self._hold(side)
                st["status"].append("rejected")
                self.s["event"] = True
            else:
                st["phases"][0] = plans[side]

    def _plan_run(self, side, ph, *, sent=None, start_step=None, dry=False, steps=None, branch=False) -> bool:
        """Plan the next run from the current command or a splice point."""
        st, k = self.s["arms"][side], self.kin[side]
        sent = sent if sent is not None else [np.asarray(x, float) for x in (*st["hist"], st["q"])]
        q0 = np.asarray(sent[-1], float)
        moving = float(np.abs(q0 - np.asarray(sent[-2], float)).max()) > MOVING
        if moving and st.get("at_rest") == list(map(float, q0)):
            moving = False
        prev = [np.asarray(x, float) for x in sent[-3:-1]] if moving else None
        t0 = self.s["t"] if start_step is None else start_step
        holding, held = st["g"] < self.robot.closed, self._held(st)
        here = k.tcp(q0)
        keys = [x if x["mode"] == "rest" else dict(x, p=here[0].tolist() if x["p"] is None else x["p"],
                                                   R=here[1].tolist() if x["R"] is None else x["R"])
                for x in ph["keys"]]  # fmt: skip
        ph["keys"] = keys
        last = keys[-1]
        if last["mode"] != "rest" and ph.get("end") is None:
            ph["end"], ph["endR"] = last["p"], last["R"]
        if steps is None and ph["deadline"] is not None:
            steps = max(1, ph["deadline"] - t0)
        g = st["g"]
        grips = []  # (first command index, opening)
        if last["track"] is not None and float(np.linalg.norm(last["track"])) > getattr(
            self.robot, "v_free", float("inf")
        ) * (1 + 1e-6):
            ph["why"] = "unreachable: a tracked frame faster than the robot's grasp-point cap"
            return False
        if last["track"] is not None and last["mode"] in ("free", "rest") and getattr(self.robot, "settle", None):
            ph["why"] = "unsupported: a joint-space tracked key on a settling robot"
            return False
        if last["mode"] == "rest" or last["mode"] == "free":
            if last["mode"] == "rest":
                q1 = np.asarray(st["rest"], float)
            else:
                q1, em, er = _ik(
                    self.robot,
                    k,
                    np.asarray(last["p"], float),
                    np.asarray(last["R"], float),
                    q0,
                    k.box[:, 0],
                    k.box[:, 1],
                )
                if em > self.robot.ik_tol[0] or er > self.robot.ik_tol[1]:
                    q1 = None
                    ph["why"] = f"unreachable: IK misses by {em * 1000:.1f} mm"
            cmds, why = (None, ph.get("why", "")) if q1 is None else self._timed(
                lambda n: plan_joints(self.robot, k, q0, q1, holding=holding, prev=prev, steps=n, held=held), steps
            )  # fmt: skip
            off_branch = why.startswith("unreachable") and not st["contact"]
            if cmds is None and branch and last["mode"] == "free" and off_branch:
                cmds, q1, why = self._branch_move(k, q0, last, holding, held, prev, steps, why)
            if cmds is None:
                ph["why"] = why
                return False
            p, r = k.tcp(q1)
            ph["end"], ph["endR"] = p.tolist(), r.tolist()
        elif not moving and len(keys) == 1 and last["track"] is None and np.allclose(last["p"], here[0], atol=1e-6) \
                and np.allclose(last["R"], here[1], atol=1e-6):  # fmt: skip
            cmds = [q0] * (steps or 0)  # Wait in place.
        elif last["track"] is not None or (moving and st.get("ride") is not None):
            v1 = np.zeros(3) if last["track"] is None else np.asarray(last["track"], float)
            over = None
            if ph["deadline"] is not None and getattr(self.robot, "settle", None) is not None:
                over = t0 - ph["deadline"]  # Settling can delay the start.
            got = self._cartesian(k, sent, last, v1, holding, steps, held, over)
            if got is None:
                ph["why"] = "unreachable: no tracked approach within the caps"
                return False
            cmds, ph["end"] = got
        else:
            poses = [(np.asarray(x["p"], float), np.asarray(x["R"], float)) for x in keys]

            def plan(n):
                got, seg, why = plan_line(self.robot, k, q0, poses, holding=holding, near_start=st["contact"],
                                          touch=last["mode"] == "touch", prev=prev, steps=n, held=held)  # fmt: skip
                if got is not None:
                    grips[:] = [(next((i for i, s_ in enumerate(seg) if s_ > j), len(seg)), x["grip"])
                                for j, x in enumerate(keys[:-1]) if x["grip"] is not None]  # fmt: skip
                return got, why

            cmds, why = self._timed(plan, steps)
            if (
                cmds is None
                and branch
                and why.startswith("unreachable")
                and len(keys) == 1
                and last["mode"] != "touch"
                and not st["contact"]
            ):  # A joint move would skip pass keys.
                cmds, _, why = self._branch_move(k, q0, last, holding, held, prev, steps, why)
            if cmds is None:
                ph["why"] = why
                return False
        late = 0
        if ph["deadline"] is not None and steps is not None and len(cmds) != steps:
            late = t0 + len(cmds) - ph["deadline"]
        elif ph["deadline"] is not None and getattr(self.robot, "settle", None) is not None:
            late = t0 + len(cmds) - ph["deadline"]  # settling before it may have used up its time
        out = []
        for i, q in enumerate(cmds):
            for at, o in grips:
                if i >= at:
                    g = o
            out.append([list(map(float, q)), float(g)])
        if out and last["grip"] is not None and not self._settling(ph):  # Otherwise change on arrival.
            out[-1][1] = float(last["grip"])
        ph["cmds"], ph["late"] = out, int(max(0, late))
        if not dry:
            st["ride"] = None  # the run takes over from a ride
        return True

    def _branch_move(self, k, q0, key, holding, held, prev, steps, why):
        """Plan a joint-space move to the target pose."""
        p, R = np.asarray(key["p"], float), np.asarray(key["R"], float)
        # Self-checks can skip the last sample.
        ends = [q1 for q1 in branches(self.robot, k, p, R, q0) if not _self_ok(self.robot, k, [q1])]
        for n in ([steps] if steps is not None else []) + [None]:  # every branch at the arrival time first
            for q1 in ends:
                cmds, _ = plan_joints(self.robot, k, q0, q1, holding=holding, prev=prev, steps=n, held=held)
                if cmds is not None:
                    return cmds, q1, ""
        return None, None, why

    def _timed(self, plan, steps):
        """Use the requested duration when feasible."""
        if steps is not None:
            got, why = plan(steps)
            if got is not None:
                return got, ""
        return plan(None)

    def _cartesian(self, k, sent, key, v1, holding, steps, held=True, over: int | None = None):
        """Plan a Cartesian approach with terminal velocity v1."""
        p1, R1 = np.asarray(key["p"], float), np.asarray(key["R"], float)
        dist = float(np.linalg.norm(p1 - k.tcp(np.asarray(sent[-1], float))[0]))
        fps = self.robot.fps
        lo = max(3, int(math.ceil(dist / 0.6 * fps)))
        tries = range(steps, steps + CART_MAX, 3) if steps is not None else range(lo, CART_MAX, 2)
        for n in tries:
            # Account for frame motion after the deadline.
            extra = (max(0, n + over) if over is not None else ((n - steps) if steps is not None else 0)) / fps
            got = plan_cartesian(self.robot, k, sent, p1 + v1 * extra, R1, v1, n, holding, held)
            if got is not None:
                return got, (p1 + v1 * extra).tolist()  # late: met further along the moving frame
        return None

    def _step_arm(self, side: str, meas: dict):
        st = self.s["arms"][side]
        st["felt"] = float(meas["opening"])
        had_any = bool(st["phases"])
        cmd = None
        while cmd is None:
            if not st["phases"]:
                if st["ride"] is not None:  # a ride with nothing after it comes to rest
                    st["ride"], brake = None, self._brake(side)
                    if brake is not None:
                        st["phases"] = [brake]
                        continue
                cmd = (st["q"], st["g"])
                break
            ph = st["phases"][0]
            if ph["kind"] == "run":
                if ph["cmds"] is None and not self._plan_run(side, ph, branch=True):
                    st["status"].append("rejected")
                    self.s.setdefault("why", []).append([self.s["t"], side, ph.get("why", "")])
                    st["phases"] = self._stopping(side)
                    st["ride"] = None
                    self.s["event"] = True
                    continue
                if ph["k"] == 0 and ph.get("late"):
                    st["status"].append(f"late {ph['late']}")
                if ph["k"] < len(ph["cmds"]):
                    cmd = ph["cmds"][ph["k"]]
                    ph["k"] += 1
                    break
                if not self._settled(side, ph, meas):  # the hand still on its way: the last command held
                    ph["settle"] = ph.get("settle", 0) + 1
                    cmd = (st["q"], st["g"])
                    break
                before = st["g"]
                self._arrive(side, ph)
                st["phases"].pop(0)
                if self._settling(ph):
                    self._late_arrival(side, ph)
                    if st["g"] != before:  # Send the new opening before another key overrides it.
                        cmd = (st["q"], st["g"])
                        break
            elif ph["kind"] == "dwell":
                if ph["k"] < ph["n"]:
                    ph["k"] += 1
                    cmd = (self._ride(side), st["g"])
                    break
                st["phases"].pop(0)
            elif ph["kind"] == "wait_grip":
                o = float(meas["opening"])
                done = ph["k"] >= GRIP_MAX or (
                    ph["k"] > GRIP_MIN and ph["last"] is not None and abs(o - ph["last"]) < GRIP_STILL
                )
                ph["last"] = o
                if not done:
                    ph["k"] += 1
                    cmd = (self._ride(side), st["g"])
                    break
                st["phases"].pop(0)
                self.s["event"] = True
            elif ph["kind"] == "wait_arm":
                far = float(np.abs(np.asarray(meas["q"], float) - np.asarray(st["q"], float)).max())
                if far >= ARM_TOL and ph["k"] < ARM_MAX:
                    ph["k"] += 1
                    cmd = (self._ride(side), st["g"])
                    break
                if far >= ARM_TOL:
                    k = self.kin[side]
                    off = np.linalg.norm(k.tcp(np.asarray(meas["q"], float))[0] - k.tcp(np.asarray(st["q"]))[0])
                    if off > JAM_M:
                        st["status"].append("blocked")
                st["phases"].pop(0)
                self.s["event"] = True
            else:
                raise ValueError(f"phase {ph['kind']}")
        out = self._emit(side, *cmd)
        # Finish this phase before checking whether a decision is due.
        had = bool(st["phases"])
        while st["phases"]:
            ph = st["phases"][0]
            if ph["kind"] == "run" and ph["cmds"] is not None and ph["k"] >= len(ph["cmds"]):
                g_end = ph["keys"][-1]["grip"] if ph.get("keys") else None
                changes = g_end is not None and float(g_end) != st["g"]
                # A pending grip change needs another step.
                if self._settling(ph) and (changes or not self._settled(side, ph, meas)):
                    st["at_rest"] = list(st["q"])  # the timed path ends at rest; arrival waits for the hand
                    st["contact"] = ph["keys"][-1]["mode"] == "touch"
                    break
                self._arrive(side, ph)
            elif not (ph["kind"] == "dwell" and ph["k"] >= ph["n"]):
                break
            st["phases"].pop(0)
        if (had or had_any) and not st["phases"]:
            self.s["event"] = True  # the plan ran out: a decision at the next row
        return out

    def _settling(self, ph: dict) -> bool:
        """Only untracked, unsynchronized moves can wait for the controller to settle."""
        keys = ph.get("keys") or []
        if getattr(self.robot, "settle", None) is None or not keys or len(self.robot.sides) != 1:
            return False
        return keys[-1].get("track") is None and not keys[-1].get("sync")  # a sync pair arrives together

    def _settled(self, side: str, ph: dict, meas: dict) -> bool:
        """Check measured arrival or the settling timeout."""
        if not self._settling(ph):
            return True
        tol_m, tol_rad, most = self.robot.settle
        if ph.get("settle", 0) >= most:
            return True
        k = self.kin[side]
        pm, rm = k.tcp(np.asarray(meas["q"], float))
        pc, rc = k.tcp(np.asarray(self.s["arms"][side]["q"], float))
        return (
            float(np.linalg.norm(pm - pc)) <= tol_m and float(Rotation.from_matrix(rc @ rm.T).magnitude()) <= tol_rad
        )

    def _arrive(self, side: str, ph: dict) -> None:
        """Apply the final gripper command on arrival."""
        st = self.s["arms"][side]
        last = ph["keys"][-1] if ph["keys"] else None
        if last is None:  # a brake ends at rest; a splice's prefix goes on into the next run
            if ph.get("brake"):
                st["at_rest"] = list(st["q"])
            return
        if last["grip"] is not None:
            st["g"] = float(last["grip"])
        st["contact"] = last["mode"] == "touch"
        if last["track"] is None:
            st["ride"] = None
            st["at_rest"] = list(st["q"])
        else:
            st["ride"] = {"p": ph["end"], "R": ph["endR"], "v": last["track"], "k": 0}

    def _ride(self, side: str):
        """Hold the last command or follow the moving frame."""
        st = self.s["arms"][side]
        ride = st["ride"]
        if ride is None:
            return st["q"]
        ride["k"] += 1
        p = np.asarray(ride["p"], float) + np.asarray(ride["v"], float) * ride["k"] / self.robot.fps
        k, v_free = self.kin[side], getattr(self.robot, "v_free", float("inf"))
        R = np.asarray(ride["R"], float)
        q0 = np.asarray(st["q"], float)
        if not np.isfinite(v_free):
            q, em, _ = k.solve(p, R, q0)
            return q if em <= self.robot.ik_tol[0] else st["q"]
        here = k.tcp(q0)[0]  # Limit tracking speed.
        d = p - here
        most = v_free / self.robot.fps
        for shrink in (1.0, 0.8, 0.5):  # Allow for IK overshoot.
            far = float(np.linalg.norm(d))
            target = here + d * min(1.0, most * shrink / far) if far > 0 else p
            q, em, _ = k.solve(target, R, q0)
            if em <= self.robot.ik_tol[0] and float(np.linalg.norm(k.tcp(q)[0] - here)) <= most * (1 + 1e-6):
                return q
        return st["q"]

    def _emit(self, side: str, q, g):
        st = self.s["arms"][side]
        q = list(map(float, q))
        st["hist"] = [st["hist"][-1], st["q"]]
        st["q"], st["g"] = q, float(g)
        return np.asarray(q, float), float(g)
