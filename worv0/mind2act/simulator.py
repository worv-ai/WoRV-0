"""Access live Mind2Act camera calibration and arm mounts inside the simulator."""

from types import SimpleNamespace

Live = SimpleNamespace


def capture(live: Live) -> None:
    """Fill ``live`` when the worker starts the episode (idempotent per process)."""
    import sys

    import mind2act_eval.internal  # noqa: F401  (the worker may also run as __main__ via ``-m``)

    for mod in (sys.modules["mind2act_eval.internal"], sys.modules.get("__main__")):
        if mod is None or not hasattr(mod, "run_episode"):
            continue
        original = getattr(mod.run_episode, "__wrapped__", mod.run_episode)

        def run_episode(spec, task, ctx, adapter, *args, _original=original, **kwargs):
            live.spec, live.ctx = spec, ctx
            observe_wrists(getattr(ctx, "sim", None))

            return _original(spec, task, ctx, adapter, *args, **kwargs)

        run_episode.__wrapped__ = original
        mod.run_episode = run_episode


def observe_wrists(sim) -> None:
    """Ensure both wrist cameras exist even when the scene defines only one."""
    names = getattr(sim, "_observation_camera_names", None)
    config = getattr(sim, "_camera_config", None)
    if names is None or not config:
        return
    extra = tuple(c for c in ("left_wrist", "right_wrist") if c in config and c not in names)
    if extra:
        sim._observation_camera_names = tuple(names) + extra


def world_pose(stage, path: str):
    """World translation (m) and rotation matrix of a USD prim."""
    import numpy as np
    from pxr import UsdGeom

    m = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path))
    a = np.array([[m[i][j] for j in range(4)] for i in range(4)]).T  # USD matrices are row-vector
    return a[:3, 3].copy(), a[:3, :3].copy()


class Context:
    """Robot mounts and camera calibration."""

    def __init__(self, live: Live, urdf: str):
        from mind2act_eval.adapters.roboprobe.kinematics import X5Kinematics
        from scipy.spatial.transform import Rotation

        from .kinematics import Arm

        self.live, self.stage = live, live.ctx.sim.stage
        mounts = {}
        for side in ("left", "right"):
            p, r = world_pose(self.stage, f"/World/Robot{side.title()}/Asset/base_link")
            x, y, z, w = Rotation.from_matrix(r).as_quat()
            mounts[side] = [*p, w, x, y, z]
        self.mounts = mounts  # Robot base poses in xyz, qwxyz order.
        kin = X5Kinematics(urdf, mounts, strict=True)
        self.arms = {side: Arm(kin, side, urdf) for side in ("left", "right")}

    def pose(self, path: str):
        return world_pose(self.stage, path)


def camera(ctx, cam: str) -> dict | None:
    """Read the camera pose and intrinsics."""
    from pxr import UsdGeom

    cfg = (ctx.live.spec.config.get("cameras") or {}).get(cam) or {}
    if not cfg.get("path"):  # Wrist cameras are attached at runtime.
        sim = getattr(getattr(ctx.live, "ctx", None), "sim", None)
        cfg = (getattr(sim, "_camera_config", None) or {}).get(cam) or cfg
    path = cfg.get("path") or {"head": "/World/HeadCamera"}.get(cam)
    prim = ctx.stage.GetPrimAtPath(path) if path else None
    if prim is None or not prim.IsValid():
        return None
    c = UsdGeom.Camera(prim)
    p, r = ctx.pose(path)
    g = lambda a: float(a.Get()) if a and a.Get() is not None else None  # noqa: E731
    return {
        "path": path,
        "pos": [float(v) for v in p],
        "rot": [[float(v) for v in row] for row in r],
        "focal_mm": g(c.GetFocalLengthAttr()),
        "h_aperture_mm": g(c.GetHorizontalApertureAttr()),
        "v_aperture_mm": g(c.GetVerticalApertureAttr()),
        "resolution": cfg.get("resolution", [640, 480]),
    }
