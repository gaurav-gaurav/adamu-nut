"""Fixed-base nut pick-and-place with fixed-pinch or independent finger control.

Action modes are `ee_delta` (XYZ, yaw, grasp closure) and `ee_delta_fingers`
(XYZ, yaw, and 12 finger targets), normalized to [-1, 1].
"""

import json
from typing import ClassVar

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .scene import (
    BODY_JOINTS,
    PINCH_JOINTS,
    RIGHT_ARM,
    SETUPS,
    TABLE_CENTER,
    TABLE_HALF,
    TABLE_TOP_Z,
    build_model,
    sample_task,
)

CONTROL_HZ = 25
MAX_DPOS = 0.012  # m per step
MAX_DYAW = 0.08  # rad per step
ACTION_DIM = {"ee_delta": 5, "ee_delta_fingers": 16}


SQUEEZE = 1.6  # closed fingers target SQUEEZE * s_close, slightly past contact, for grip force
CURL = 1.5  # middle, ring and pinky stay curled
SUCCESS_HOLD_STEPS = 10
EPISODE_STEPS = 250
LIFT_HEIGHT = 0.020  # nut counts as lifted above this height while the hand holds it
DROP_HEIGHT = (
    0.010  # losing the hand above this height is a drop (a normal release is at 0-3 mm)
)
WORKSPACE_LO = np.array([0.20, -0.44, TABLE_TOP_Z + 0.006])
WORKSPACE_HI = np.array([0.44, 0.10, TABLE_TOP_Z + 0.22])


IK_SEEDS = [
    (sp, -0.2, 0.0, el, 0.0, 0.0, 0.0) for sp in (-0.3, -0.8) for el in (-0.8, -1.5)
]


class AdamUNutPickPlace(gym.Env):
    metadata: ClassVar[dict] = {"render_modes": []}

    def __init__(
        self,
        scene_xml,
        nut_stl,
        grasp,
        variant="pads",
        action_mode="ee_delta",
        setup="precise_wide",
        observation_mode="current",
    ):
        if action_mode not in ACTION_DIM:
            raise ValueError(f"action_mode must be one of {tuple(ACTION_DIM)}")
        if isinstance(grasp, str):
            with open(grasp) as stream:
                self.grasp = json.load(stream)
        else:
            self.grasp = grasp
        self.variant, self.action_mode, self.setup = variant, action_mode, setup
        if observation_mode not in ("current", "tracking"):
            raise ValueError("Unsupported observation mode")
        self.observation_mode = observation_mode
        cfg = SETUPS[setup]
        self.success_tol, self.flat_tilt_deg = cfg["success_tol"], cfg["flat_tilt_deg"]
        self.start_lo = np.array(cfg["start_lo"]) + [0.0, 0.0, TABLE_TOP_Z]
        self.start_hi = np.array(cfg["start_hi"]) + [0.0, 0.0, TABLE_TOP_Z]
        self.start_yaw_range = cfg["start_yaw_range"]
        self.m = m = build_model(scene_xml, nut_stl, self.grasp, variant)
        self.d = mujoco.MjData(m)
        self._ik_data = mujoco.MjData(m)
        self.substeps = round(1.0 / (CONTROL_HZ * m.opt.timestep))

        self.body_qadr = np.array([m.joint(j).qposadr[0] for j in BODY_JOINTS])
        self.body_act = np.array([m.actuator(j).id for j in BODY_JOINTS])
        self.arm_qadr = self.body_qadr[RIGHT_ARM]
        self.arm_dadr = np.array([m.joint(j).dofadr[0] for j in BODY_JOINTS[RIGHT_ARM]])
        self.arm_lo, self.arm_hi = np.array(
            [m.joint(j).range for j in BODY_JOINTS[RIGHT_ARM]]
        ).T
        fingers = PINCH_JOINTS + [
            f"R_{f}_{j}_joint"
            for f in ("middle", "ring", "pinky")
            for j in ("MCP", "DIP")
        ]
        self.finger_qadr = np.array([m.joint(j).qposadr[0] for j in fingers])
        self.finger_act = np.array([m.actuator(j).id for j in fingers])
        self.finger_dadr = np.array([m.joint(j).dofadr[0] for j in fingers])
        pinch_hi = np.array([m.joint(j).range[1] for j in PINCH_JOINTS])
        self.finger_lo, self.finger_hi = np.array([m.joint(j).range for j in fingers]).T
        pose, direction = np.array(self.grasp["P"]), np.array(self.grasp["D"])

        def shape(s):
            return np.r_[np.clip(pose + s * direction, 0.0, pinch_hi), np.full(6, CURL)]

        self.fingers_preshaped = shape(
            self.grasp["s_open"]
        )  # thumb and index open around the nut
        self.fingers_closed = shape(SQUEEZE * self.grasp["s_close"])

        self.site = m.site("r_pinch").id
        self.nut = m.body("nut").id
        self.nut_geom = m.geom("nut_geom").id
        self.nut_qadr = m.joint("nut_free").qposadr[0]
        self.nut_dadr = m.joint("nut_free").dofadr[0]
        self.hand_geoms = {
            g
            for g in range(m.ngeom)
            if m.body(m.geom_bodyid[g]).name.startswith(("R_", "wristRollRight"))
        }
        self.down_local = np.array(self.grasp["down_local"])
        self.axis_local = np.array(self.grasp["axis_local"])

        mujoco.mj_forward(m, self.d)
        self.q_home = self.d.qpos[self.body_qadr].copy()
        self.nut_rest_z = float(self.d.xpos[self.nut][2])
        self.q_start, self.yaw_start = self._start_configuration()
        self.reset(seed=0)
        self.nut_rest_z = float(self.nut_pos()[2])  # measured once the nut has settled

        obs_dim = self._obs()["observation"].size

        def box(n):
            return spaces.Box(-np.inf, np.inf, (n,), np.float32)

        self.observation_space = spaces.Dict(
            observation=box(obs_dim), achieved_goal=box(5), desired_goal=box(5)
        )
        lo, hi = -np.ones(ACTION_DIM[action_mode]), np.ones(ACTION_DIM[action_mode])
        self.action_space = spaces.Box(lo.astype(np.float32), hi.astype(np.float32))

    def pinch_pos(self):
        return self.d.site_xpos[self.site].copy()

    def _yaw(self, data):
        axis = data.site_xmat[self.site].reshape(3, 3) @ self.axis_local
        return float(np.arctan2(axis[1], axis[0]))

    def hand_yaw(self):
        """Heading of the thumb-to-index line seen from above."""
        return self._yaw(self.d)

    def nut_pos(self):
        return self.d.xpos[self.nut].copy()

    def nut_yaw(self):
        rot = self.d.xmat[self.nut].reshape(3, 3)
        return float(np.arctan2(rot[1, 0], rot[0, 0]))

    def nut_tilt_deg(self):
        return float(np.degrees(np.arccos(min(1.0, abs(self.d.xmat[self.nut][8])))))

    def hand_touches_nut(self):
        for c in self.d.contact:
            if (c.geom1 == self.nut_geom and c.geom2 in self.hand_geoms) or (
                c.geom2 == self.nut_geom and c.geom1 in self.hand_geoms
            ):
                return True
        return False

    def _finger_targets(self, grip):
        """12 right-hand joint targets: straight at -1, pre-shaped at 0, closed on the nut at +1."""
        if grip < 0.0:
            return (1.0 + grip) * self.fingers_preshaped
        return self.fingers_preshaped + grip * (
            self.fingers_closed - self.fingers_preshaped
        )

    def _ik(self, q, pos, yaw=None, iters=4, damping=1e-3, max_step=0.1, tol=None):
        """Damped least squares on the right arm: pinch point to `pos`, grasp `down_local` to the table,
        and (if given) hand heading to `yaw`. Returns the joint vector and the position error."""
        m, d = self.m, self._ik_data
        q = q.copy()
        jac_p, jac_r = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[self.body_qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            err_p = pos - d.site_xpos[self.site]
            err_r = np.cross(
                d.site_xmat[self.site].reshape(3, 3) @ self.down_local,
                [0.0, 0.0, -1.0],
            )
            if yaw is not None:
                err_r[2] += (yaw - self._yaw(d) + np.pi) % (2 * np.pi) - np.pi
            if (
                tol is not None
                and np.linalg.norm(err_p) < tol
                and np.linalg.norm(err_r) < 5e-3
            ):
                break
            mujoco.mj_jacSite(m, d, jac_p, jac_r, self.site)
            jac = np.vstack([jac_p[:, self.arm_dadr], 0.3 * jac_r[:, self.arm_dadr]])
            err = np.r_[err_p, 0.3 * err_r]
            dq = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(6), err)
            q[RIGHT_ARM] = np.clip(
                q[RIGHT_ARM] + np.clip(dq, -max_step, max_step),
                self.arm_lo,
                self.arm_hi,
            )
        d.qpos[self.body_qadr] = q
        mujoco.mj_kinematics(m, d)
        return q, float(np.linalg.norm(pos - d.site_xpos[self.site]))

    def _start_configuration(self):
        """One arm configuration for the nominal start point, used as the IK seed of every reset.
        Among the seeds that reach the point, take the one furthest from its joint limits."""
        start = 0.5 * (self.start_lo + self.start_hi)
        best, best_margin = None, -np.inf
        for arm in IK_SEEDS:
            q = self.q_home.copy()
            q[RIGHT_ARM] = arm
            q, err = self._ik(
                q, start, iters=300, damping=1e-2, max_step=0.15, tol=2e-4
            )
            margin = np.minimum(
                q[RIGHT_ARM] - self.arm_lo, self.arm_hi - q[RIGHT_ARM]
            ).min()
            if err < 1e-3 and margin > best_margin:
                best, best_margin = q, margin
        return best, self._yaw(self._ik_data)

    def hand_rot(self):
        return self.d.site_xmat[self.site].reshape(3, 3).copy()

    def _obs(self):
        d = self.d
        pinch, nut, yaw = self.pinch_pos(), self.nut_pos(), self.hand_yaw()
        state = np.r_[
            pinch,
            np.sin(yaw),
            np.cos(yaw),
            d.qpos[self.finger_qadr],
            nut - pinch,
            self.goal - nut,
        ]
        if self.observation_mode == "tracking":
            error = (self.yaw_cmd - yaw + np.pi) % (2 * np.pi) - np.pi
            state = np.r_[state, self.pos_cmd - pinch, error]
        achieved = np.r_[
            nut, self.nut_tilt_deg() > self.flat_tilt_deg, self.hand_touches_nut()
        ]
        return {
            "observation": state.astype(np.float32),
            "achieved_goal": achieved.astype(np.float32),
            "desired_goal": np.r_[self.goal, 0.0, 0.0].astype(np.float32),
        }

    def fingers_to_action(self, targets):
        """12 finger joint targets [rad] -> action values -1..1."""
        return (
            2.0
            * (np.asarray(targets) - self.finger_lo)
            / (self.finger_hi - self.finger_lo)
            - 1.0
        )

    def resolve(self, action, mode=None):
        """Convert an XYZ/yaw/closure command into an IK joint target."""
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        pos = np.clip(self.pos_cmd + MAX_DPOS * a[:3], WORKSPACE_LO, WORKSPACE_HI)
        yaw = self.yaw_cmd + MAX_DYAW * a[3]
        q, _ = self._ik(self.q_cmd, pos, yaw)
        return pos, float(yaw), q, float(a[-1])

    def action_labels(self, action, mode=None):
        """Store the demonstrated Cartesian action after workspace limits."""
        pos, yaw, _, grip = self.resolve(action, mode)
        return {
            "ee_delta": np.r_[
                (pos - self.pos_cmd) / MAX_DPOS, (yaw - self.yaw_cmd) / MAX_DYAW, grip
            ].astype(np.float32)
        }

    def _apply_commands(self):
        self.d.ctrl[self.body_act] = self.q_cmd
        self.d.ctrl[self.finger_act] = self.finger_cmd

    def compute_reward(self, achieved_goal, desired_goal, info=None):
        diff = np.abs(np.asarray(achieved_goal) - np.asarray(desired_goal))
        placed = np.linalg.norm(diff[..., :3], axis=-1) <= self.success_tol
        return (placed & (diff[..., 3:] < 0.5).all(axis=-1)).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        """Use an explicit task from options or sample a new task."""
        super().reset(seed=seed)
        m, d, rng = self.m, self.d, self.np_random
        nut_xy, nut_yaw, target_xy = (options or {}).get("task") or sample_task(
            rng, self.setup
        )

        error = np.inf
        self.reset_ik_attempts = 0
        while error > 2e-3:  # resample the rare start the arm cannot reach
            self.reset_ik_attempts += 1
            if self.reset_ik_attempts > 100:
                raise RuntimeError("No reachable reset after 100 attempts")
            start = rng.uniform(self.start_lo, self.start_hi)
            yaw = self.yaw_start + rng.uniform(
                -self.start_yaw_range, self.start_yaw_range
            )
            self.q_cmd, error = self._ik(self.q_start, start, yaw, iters=200, tol=2e-4)
        self.requested_start = start.copy()
        self.requested_yaw = float(yaw)
        self.reset_ik_error = float(error)
        self.grip = -1.0
        self.finger_cmd = self._finger_targets(self.grip)  # all fingers straight

        mujoco.mj_resetData(m, d)
        d.qpos[self.body_qadr] = self.q_cmd
        d.qpos[self.finger_qadr] = self.finger_cmd
        d.qpos[self.nut_qadr : self.nut_qadr + 2] = nut_xy
        d.qpos[self.nut_qadr + 3 : self.nut_qadr + 7] = [
            np.cos(nut_yaw / 2),
            0,
            0,
            np.sin(nut_yaw / 2),
        ]
        m.site("target").pos[:2] = target_xy
        self.goal = np.array([*target_xy, self.nut_rest_z])
        self._apply_commands()
        mujoco.mj_step(m, d, 50)  # let the nut and fingers settle

        self.pos_cmd, self.yaw_cmd, self.rot_cmd = (
            self.pinch_pos(),
            self.hand_yaw(),
            self.hand_rot(),
        )
        self.previous_action = (
            np.r_[np.zeros(4), self.fingers_to_action(self.finger_cmd)]
            if self.action_mode == "ee_delta_fingers"
            else np.array([0.0, 0.0, 0.0, 0.0, -1.0])
        )
        self.steps = self.hold = 0
        self.lifted = self.dropped = False
        return self._obs(), {"is_success": False, "her_ok": True}

    def step(self, action):
        if self.action_mode == "ee_delta_fingers":
            action = np.asarray(action, dtype=float)
            if action.shape != (16,) or not np.isfinite(action).all():
                raise ValueError("Expected 16 finite arm and finger action values")
            action = np.clip(action, -1.0, 1.0)
            self.pos_cmd, self.yaw_cmd, self.q_cmd, _ = self.resolve(
                np.r_[action[:4], 0.0], mode="ee_delta"
            )
            self.finger_cmd = self.finger_lo + 0.5 * (action[4:] + 1.0) * (
                self.finger_hi - self.finger_lo
            )
        else:
            self.pos_cmd, self.yaw_cmd, self.q_cmd, self.grip = self.resolve(action)
            self.finger_cmd = self._finger_targets(self.grip)
        self._apply_commands()
        mujoco.mj_step(self.m, self.d, self.substeps)
        self.steps += 1

        sim_error = bool(
            self.d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
            or not np.isfinite(self.d.qpos).all()
            or np.abs(self.d.qvel).max() > 200.0
        )
        self.previous_action = np.clip(action, -1, 1)
        obs = self._obs()
        nut = self.nut_pos()
        height = nut[2] - self.nut_rest_z
        touching = bool(obs["achieved_goal"][4])
        if touching and height >= LIFT_HEIGHT:
            self.lifted = True
        if self.lifted and not touching and height > DROP_HEIGHT:
            self.dropped = True
        off_table = bool(
            height < -0.02 or np.any(np.abs(nut[:2] - TABLE_CENTER) > TABLE_HALF[:2])
        )

        reward = (
            0.0
            if sim_error
            else float(self.compute_reward(obs["achieved_goal"], obs["desired_goal"]))
        )
        velocity = self.d.qvel[self.nut_dadr : self.nut_dadr + 6]
        stable = (
            np.linalg.norm(velocity[:3]) < 0.010 and np.linalg.norm(velocity[3:]) < 0.2
        )
        self.hold = self.hold + 1 if reward and self.lifted and stable else 0
        success = self.hold >= SUCCESS_HOLD_STEPS
        reason = (
            "sim_error"
            if sim_error
            else "dropped"
            if self.dropped
            else "off_table"
            if off_table
            else "success"
            if success
            else None
        )
        terminated = reason is not None
        truncated = not terminated and self.steps >= EPISODE_STEPS
        info = {
            "is_success": success,
            "distance": float(np.linalg.norm(nut - self.goal)),
            "nut_tilt_deg": self.nut_tilt_deg(),
            "dropped": self.dropped,
            "off_table": off_table,
            "sim_error": sim_error,
            "her_ok": not (sim_error or self.dropped or off_table),
            "termination_reason": reason,
        }
        return obs, float(success), terminated, truncated, info
