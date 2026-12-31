"""X5 collision checks in link-local and world coordinates."""

import json
from functools import cache
from pathlib import Path

import numpy as np


def _load_link_points():
    raw = json.loads((Path(__file__).with_name("x5_link_points.json")).read_text())
    return {i: np.asarray(raw[f"link{i + 1}"], float) for i in (1, 2, 3, 4)}  # link2 .. link5


LINK_POINTS = _load_link_points()


# Finger geometry extends 12.6 mm past the TCP.
HAND = np.array(
    [[x, y, z] for x in (0.0, 0.042, 0.084) for y in (-0.087, 0.0, 0.087) for z in (-0.03, 0.03)]
    + [[x, y, z] for x in (0.12, 0.1576) for y in (-0.045, 0.045) for z in (-0.03, 0.03)]
)


def samples(arm, q):
    links = arm.links(q)
    points = np.concatenate([(links[i][:3, :3] @ pts.T).T + links[i][:3, 3] for i, pts in LINK_POINTS.items()])
    t = links[-1]
    return points, (t[:3, :3] @ HAND.T).T + t[:3, 3]


ARM_MARGIN = 0.03
# Minimum separation between sampled link surfaces.
SELF_M = 0.005


class SelfModel:
    """Load collision vertices in each link’s local frame."""

    LINKS = ("base_link", "link1", "link2", "link3", "link4", "link5", "link6")

    def __init__(self):
        from scipy.spatial import cKDTree

        with np.load(Path(__file__).with_name("x5_self_points.npz")) as raw:
            pts = {n: raw[n].astype(float) for n in self.LINKS}
            pts["link6"] = np.vstack([pts["link6"], raw["camera_base"], raw["camera"]])
        self.pts = [pts[n] for n in self.LINKS]
        self.trees = [cKDTree(x) for x in self.pts]
        self.centre = [x.mean(axis=0) for x in self.pts]
        self.radius = [float(np.linalg.norm(x - c, axis=1).max()) for x, c in zip(self.pts, self.centre)]
        self.pairs = [(i, j) for i in range(len(self.LINKS)) for j in range(i + 2, len(self.LINKS))]

    def distance(self, frames) -> tuple[float, str]:
        """(least distance m, "linkA|linkB") for link frames [base, link1..link6]."""
        best, which = np.inf, ""
        world_c = [f[:3, :3] @ c + f[:3, 3] for f, c in zip(frames, self.centre)]
        for i, j in self.pairs:
            if np.linalg.norm(world_c[i] - world_c[j]) - self.radius[i] - self.radius[j] > best:
                continue
            a, b = (i, j) if len(self.pts[i]) >= len(self.pts[j]) else (j, i)  # query the smaller cloud
            rel = np.linalg.inv(frames[a]) @ frames[b]
            d = float(self.trees[a].query((rel[:3, :3] @ self.pts[b].T).T + rel[:3, 3])[0].min())
            if d < best:
                best, which = d, f"{self.LINKS[i]}|{self.LINKS[j]}"
        return best, which


@cache
def self_model() -> SelfModel:
    return SelfModel()


def self_check(k, qs, every=2):
    idx = sorted({*range(0, len(qs), every), len(qs) - 1})
    floor = min(0.0, k.self_clear(qs[0])[0] - 1e-3)
    for i in idx[1:]:
        d, which = k.self_clear(qs[i])
        if d < floor:
            return False, f"self-collision: {which} ({(d + SELF_M) * 1000:.0f} mm)"
    return True, ""


def arms_clear(k_a, qs_a, k_b, qs_b, every: int = 2) -> bool:
    """Check both arm trajectories, holding the shorter one at its endpoint."""
    n = max(len(qs_a), len(qs_b))
    for i in range(0, n, every):
        qa = qs_a[min(i, len(qs_a) - 1)]
        qb = qs_b[min(i, len(qs_b) - 1)]
        la, ha = k_a.samples(qa)
        lb, hb = k_b.samples(qb)
        a, b = np.vstack([la, ha]), np.vstack([lb, hb])
        if np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)).min() < ARM_MARGIN:
            return False
    return True
