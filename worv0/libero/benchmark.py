"""LIBERO control at 20 Hz with decisions on a 100 ms grid."""

import base64
import io
import re
import uuid
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from vla_eval.benchmarks.base import StepResult
from vla_eval.benchmarks.libero import benchmark
from vla_eval.benchmarks.libero_pro.benchmark import LIBEROProBenchmark
from vla_eval.specs import LANGUAGE, RAW, DimSpec

from worv0 import ak4, prompt
from worv0.executor.executor import Executor
from worv0.executor.franka import FrankaRobot
from worv0.rates import Rates

RATES = Rates(control_hz=20, obs_hz=10, decision_s=0.1, row_s=0.1, act_max_s=1.0, obs_at_decision=True)
SYSTEM = Path(__file__).with_name("system.txt").read_text().strip()
VIEWS = {"agentview": "agentview_image", "wrist": "robot0_eye_in_hand_image"}


def camera(center, rotation, fovy):
    f = 500 / np.tan(np.deg2rad(fovy / 2))
    return prompt.Camera(np.asarray(center), rotation * [1, -1, -1], (f, f, 500, 500))


def jpeg(image):
    buf = io.BytesIO()
    Image.fromarray(image[::-1, :, :3]).save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


class Control:
    def __init__(self, task_id=None, **kwargs):
        super().__init__(**kwargs)
        self.task_id = task_id
        self.side = 640 if self.suite.startswith(("libero_object", "libero_10")) else 256

    def get_tasks(self):
        tasks = super().get_tasks()
        if self.task_id is not None:
            tasks = [tasks[self.task_id]]
        for task in tasks:
            task["instruction"] = task["name"]
        return tasks

    def reset(self, task):
        # The harness creates both cameras in reset using a shared resolution setting.
        old = benchmark.LIBERO_ENV_RESOLUTION
        benchmark.LIBERO_ENV_RESOLUTION = [self.side, 256]
        try:
            obs = super().reset(task)
        finally:
            benchmark.LIBERO_ENV_RESOLUTION = old
        self.steps = 0
        self.episode = uuid.uuid4().hex
        self.budget = super().get_metadata()["max_steps"]
        sim = self._env.env.sim
        i = sim.model.body_name2id("robot0_base")
        p, r = sim.data.body_xpos[i].copy(), sim.data.body_xmat[i].reshape(3, 3).copy()
        j = sim.model.camera_name2id("agentview")
        fixed = camera(
            r.T @ (sim.data.cam_xpos[j] - p), r.T @ sim.data.cam_xmat[j].reshape(3, 3), sim.model.cam_fovy[j]
        )
        wrist = camera([0, 0.05, -0.097], np.diag([-1, 1, -1]), 75)
        self.rig = prompt.Rig("agentview", fixed, {"wrist": wrist})
        self.system = SYSTEM.replace("{camera}", "agentview " + fixed.text())
        self.arms = prompt.Arms(((p, r),), 0.08)
        robot = FrankaRobot((p, r))
        self.kin = robot.kin("right")
        self.executor = Executor(robot, (p, r), RATES)
        q, opening, _, _ = self.measure()
        self.executor.reset({"q": {"right": q}, "g": {"right": 1.0}})
        self.gaps = [opening * 8]
        self.targets = []
        return obs

    def measure(self):
        robot = self._env.env.robots[0]
        data = self._env.env.sim.data
        q = data.qpos[robot._ref_joint_pos_indexes].copy()
        fingers = data.qpos[robot._ref_gripper_joint_pos_indexes]
        opening = float(np.clip((fingers[0] - fingers[1]) / 0.08, 0, 1))
        site = robot.eef_site_id
        return q, opening, data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3).copy()

    def make_obs(self, raw_obs, task):
        _, opening, pos, rot = self.measure()
        state = dict(
            hands=[(pos, rot, opening)],
            gap_cm=[self.gaps[-1]],
            gap_prev_cm=[self.gaps[max(0, self.steps - 3)]],
            exec=[self.executor.report()["right"]],
        )
        if self.steps:
            state["targets"] = [self.targets]
        sizes = {"agentview": self.side, "wrist": 256}
        images = {}
        for cam, key in VIEWS.items():
            if raw_obs[key].shape[:2] != (sizes[cam], sizes[cam]):
                raise ValueError(f"Unexpected {cam} resolution: {raw_obs[key].shape}")
            images[cam] = jpeg(raw_obs[key])
        return dict(
            episode=self.episode,
            tick=self.steps // RATES.row_steps,
            instruction=task["instruction"],
            system=self.system,
            cameras=list(VIEWS),
            image_size=sizes,
            frames=[dict(t=self.steps / 20, step=self.steps, images=images)],
            state=prompt.state_block(self.rig, state, RATES, 8, self.arms),
        )

    def step(self, action):
        text = action.get("text", "")
        match = re.search(r"(?m)^act: ak4 .+$", text if isinstance(text, str) else str(text[0]))
        line = match[0] if match else ""
        try:
            act = ak4.parse(line, arms=1)
            if act:
                ak4.check_next(act.next, RATES)
        except ValueError:
            line = ""
        self.executor.begin(line)
        self.targets = []
        while True:
            q, opening, pos, rot = self.measure()
            cmd = self.executor.step({"right": {"q": q, "opening": opening}}).command
            p, r = self.kin.tcp(cmd[:7])
            self.targets.append((p, r, cmd[7]))
            dp = (p - pos) / 0.05
            dr = Rotation.from_matrix(r @ rot.T).as_rotvec() / 0.5
            control = np.clip(np.r_[dp, dr, -1 if cmd[7] >= 0.5 else 1], -1, 1)
            obs, reward, done, info = self._env.step(control.tolist())
            self.steps += 1
            self.gaps.append(self.measure()[1] * 8)
            self._recorder.record_video(self._extract_frame(obs))
            success = bool(self._env.env._check_success())
            done = bool(done or success or self.steps >= self.budget)
            if done or self.executor.due():
                self._recorder.record_step(reward=float(reward), done=done, success=success)
                return StepResult(obs=obs, reward=reward, done=done, info=info | {"success": success})

    def get_step_result(self, step_result):
        return {"success": step_result.info["success"]}

    def get_metadata(self):
        meta = super().get_metadata()
        meta["max_steps"] = (meta["max_steps"] + RATES.row_steps - 1) // RATES.row_steps
        return meta

    def get_action_spec(self):
        return {"text": DimSpec("text", 1, "worv0_turn_text", description="act: Adaptive Keypose, per arm")}

    def get_observation_spec(self):
        return {
            "frames": DimSpec("frames", 1, "jpeg_base64_per_camera", description="Time-stamped frames"),
            "state": RAW,
            "instruction": LANGUAGE,
        }


class Libero(Control, benchmark.LIBEROBenchmark):
    pass


class LiberoPro(Control, LIBEROProBenchmark):
    def get_tasks(self):
        from libero.libero import get_libero_path

        tasks = super().get_tasks()
        for task in tasks:
            obj = task["task_obj"]
            path = Path(get_libero_path("bddl_files")) / obj.problem_folder / obj.bddl_file
            # PRO task names can retain the original goal after a perturbation.
            match = re.search(r"\(:language\s+([^)]*)\)", path.read_text())
            if not match:
                raise ValueError(f"Missing instruction in {path}")
            task["instruction"] = " ".join(match[1].split())
        return tasks
