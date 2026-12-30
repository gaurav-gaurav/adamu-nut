"""Scripted pinch expert and demonstration rollout collection.

Task positions are sampled across the table workspace. Arm exploration noise is
applied away from precise arrivals while BC labels store clean expert commands.
"""

import numpy as np

from . import nut_env
from .scene import SETUPS, TABLE_TOP_Z

APPROACH, DESCEND, CLOSE, LIFT, CARRY, LOWER, OPEN, RETREAT = range(8)
NOISE_STD = {APPROACH: 0.3, DESCEND: 0.1, LIFT: 0.1, CARRY: 0.25}
NOISE_FREE_RADIUS = 0.02
CLEARANCE = 0.06
CARRY_HEIGHT = 0.08
GRIP_STEP_SHAPE = 1.0 / 15
GRIP_STEP_OPEN = 1.0 / 20
FINGERS_STILL = 0.05
REACH_TOL = 0.003
PLACE_TOL = 0.0015
RELEASE_SHIFT = {"pads": (-0.001, 0.0037)}
REPLACE_TOL = 0.005


def flat_heading(env):
    """Heading, in the nut frame, of the line through two opposite flats (narrowest width of the mesh)."""
    m, d = (env.m, env.d)
    mesh = m.mesh("nut")
    verts = (
        m.mesh_vert[mesh.vertadr[0] : mesh.vertadr[0] + mesh.vertnum[0]]
        @ d.geom_xmat[env.nut_geom].reshape(3, 3).T
    )
    angles = np.radians(np.arange(60.0))
    widths = [np.ptp(verts[:, :2] @ [np.cos(a), np.sin(a)]) for a in angles]
    return float(angles[np.argmin(widths)]) - env.nut_yaw()


class Expert:
    def __init__(self, env):
        self.env = env
        self.grasp_z = TABLE_TOP_Z + env.grasp["hc"]
        self.flats = flat_heading(env)
        self.release_shift = np.array(RELEASE_SHIFT[env.variant])
        self.nominal_nut_yaw = float(np.mean(SETUPS[env.setup]["nut_yaw_range"]))
        self.reset()

    def reset(self):
        """Call after env.reset()."""
        self.phase, self.yaw_goal, self.far, self.grip = (
            APPROACH,
            self.env.hand_yaw(),
            True,
            -1.0,
        )
        self.rot_start, self.yaw_start = (self.env.hand_rot(), self.env.hand_yaw())

    def act(self):
        """Returns (ee_delta action, phase it belongs to, True once the nut is placed and the hand has retreated)."""
        env, phase, z = (self.env, self.phase, self.grasp_z)
        self.grip = env.grip
        pinch, nut, goal = (env.pinch_pos(), env.nut_pos(), env.goal)
        yaw = env.hand_yaw()
        shift = self.release_shift[0] * np.array(
            [np.cos(yaw), np.sin(yaw)]
        ) + self.release_shift[1] * np.array([-np.sin(yaw), np.cos(yaw)])
        over_goal = pinch[:2] + goal[:2] - shift - nut[:2]
        fingers_still = np.abs(env.d.qvel[env.finger_dadr]).max() < FINGERS_STILL
        yaw_err = yaw_cmd_err = 0.0
        if phase <= DESCEND:
            nut_yaw = env.nut_yaw()
            options = nut_yaw + self.flats + np.arange(-6, 7) * np.pi / 3
            self.yaw_goal = options[np.argmin(np.abs(options - env.hand_yaw()))]
            yaw_err, yaw_cmd_err = (
                self.yaw_goal - env.hand_yaw(),
                self.yaw_goal - env.yaw_cmd,
            )
        grip, tol = (1.0 if CLOSE <= phase <= LOWER else 0.0, REACH_TOL)
        if phase == APPROACH:
            target, grip = (
                np.r_[nut[:2], z + CLEARANCE],
                min(0.0, self.grip + GRIP_STEP_SHAPE),
            )
        elif phase == DESCEND:
            target = np.r_[nut[:2], z]
        elif phase == CLOSE:
            target = env.pos_cmd.copy()
        elif phase == CARRY:
            target, tol = (np.r_[over_goal, z + CARRY_HEIGHT], PLACE_TOL)
        elif phase == LOWER:
            target, tol = (np.r_[over_goal, z], PLACE_TOL)
        elif phase == OPEN:
            target, grip = (env.pos_cmd.copy(), max(0.0, self.grip - GRIP_STEP_OPEN))
        else:
            target = np.r_[pinch[:2], z + CARRY_HEIGHT]
        move = np.clip((target - env.pos_cmd) / nut_env.MAX_DPOS, -1.0, 1.0)
        if phase in (CARRY, LOWER):
            move = np.clip(move, -0.5, 0.5)
        action = np.r_[
            move, np.clip(yaw_cmd_err / nut_env.MAX_DYAW, -1.0, 1.0), grip
        ].astype(np.float32)
        distance = np.linalg.norm(target - pinch)
        self.far = distance > NOISE_FREE_RADIUS
        if phase == CLOSE:
            arrived = self.grip == 1.0 and fingers_still
        elif phase == OPEN:
            arrived = self.grip == 0.0 and fingers_still
        else:
            arrived = distance < tol and abs(yaw_err) < 0.03 and (grip >= 0.0)
        finished = False
        self.grip = grip
        if arrived and phase < RETREAT:
            self.phase = phase + 1
        elif arrived:
            finished = (
                np.linalg.norm(nut[:2] - goal[:2]) < REPLACE_TOL
                and env.nut_tilt_deg() < env.flat_tilt_deg
            )
            if not finished:
                self.phase = APPROACH
        return (action, phase, bool(finished))


def rollout(env, expert, task, seed, rng=None):
    """One episode. rng=None runs the expert without noise. Returns per-step arrays and the last info."""
    obs, info = env.reset(seed=seed, options={"task": task})
    expert.reset()
    steps = []
    while True:
        action, phase, _ = expert.act()
        labels = env.action_labels(action, "ee_delta")
        record = dict(
            obs=obs["observation"],
            desired_goal=obs["desired_goal"],
            **{f"action_{k}": v for k, v in labels.items()},
        )
        executed = labels["ee_delta"].copy()
        n = 4
        if rng is not None and phase in NOISE_STD and expert.far:
            executed[:n] = np.clip(
                executed[:n] + rng.normal(0.0, NOISE_STD[phase], n), -1.0, 1.0
            )
        obs, reward, terminated, truncated, info = env.step(executed)
        record.update(
            executed_action=executed,
            next_obs=obs["observation"],
            reward=reward,
            terminated=terminated,
        )
        steps.append(record)
        if terminated or truncated:
            break
    return ({k: np.array([s[k] for s in steps]) for k in steps[0]}, info)
