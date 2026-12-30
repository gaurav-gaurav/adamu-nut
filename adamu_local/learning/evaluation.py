"""Deterministic policy evaluation with optional dynamics and sensing perturbations."""

import copy
import json
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
import torch

from .config import TrainConfig
from .models import ActorRunner, TanhGaussianActor
from .runtime import file_digest, resolve_device, write_json
from .simulation.nut_env import AdamUNutPickPlace


def make_environment(
    config: TrainConfig,
    friction_scale: float = 1.0,
    mass_scale: float = 1.0,
) -> AdamUNutPickPlace:
    """Create the nut pick-and-place environment with optional contact/mass scaling."""
    env = AdamUNutPickPlace(
        config.scene,
        config.nut_stl,
        config.grasp,
        variant=config.variant,
        setup=config.setup,
        action_mode=config.action_mode,
        observation_mode=config.observation_mode,
    )
    if friction_scale != 1.0:
        env.m.geom_friction[env.nut_geom] *= friction_scale
        for g in range(env.m.ngeom):
            name = env.m.geom(g).name
            if name and name.endswith("_grip_pad"):
                env.m.geom_friction[g] *= friction_scale
    if mass_scale != 1.0:
        env.m.body_mass[env.nut] *= mass_scale
        env.m.body_inertia[env.nut] *= mass_scale
        mujoco.mj_setConst(env.m, env.d)
    return env


@torch.inference_mode()
def evaluate_actor(
    env: AdamUNutPickPlace,
    actor: TanhGaussianActor,
    episodes: int,
    first_seed: int,
    device: str,
    output: Path | None = None,
    obs_noise: float = 0.0,
    latency: int = 0,
) -> tuple[float, dict]:
    """Evaluate a deterministic copy of the actor across consecutive task seeds."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if obs_noise < 0 or latency < 0:
        raise ValueError("obs_noise and latency must be nonnegative")
    policy = ActorRunner(
        copy.deepcopy(actor).to(resolve_device(device)).eval(),
        act_dim=env.action_space.shape[0],
        state_dim=env.observation_space["observation"].shape[0],
    )
    outcomes = {}
    stream = output.open("x") if output else None
    try:
        for seed in range(first_seed, first_seed + episodes):
            obs, _ = env.reset(seed=seed)
            policy.reset()
            noise_rng = np.random.default_rng(seed + 10_000_000) if obs_noise else None
            queue = (
                deque([env.previous_action.astype(np.float32)] * latency)
                if latency > 0
                else None
            )
            done = False
            while not done:
                step_obs = obs
                if noise_rng is not None:
                    step_obs = dict(obs)
                    step_obs["observation"] = (
                        obs["observation"]
                        + noise_rng.normal(0.0, obs_noise, obs["observation"].shape)
                    ).astype(np.float32)
                action = policy(step_obs)
                if queue is not None:
                    queue.append(action)
                    action = queue.popleft()
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            reason = info["termination_reason"] or "time_limit"
            outcomes[reason] = outcomes.get(reason, 0) + 1
            if stream:
                row = {
                    "seed": seed,
                    "success": bool(info["is_success"]),
                    "outcome": reason,
                    "length": env.steps,
                    "distance": float(info["distance"]),
                }
                stream.write(json.dumps(row) + "\n")
                stream.flush()
    finally:
        if stream:
            stream.close()
    return outcomes.get("success", 0) / episodes, outcomes


def load_actor(checkpoint_path: Path, config: TrainConfig) -> tuple[TanhGaussianActor, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("variant", config.variant) != config.variant:
        raise ValueError("Checkpoint hand variant differs from the evaluation task")
    if checkpoint.get("action_mode", "ee_delta") != config.action_mode:
        raise ValueError("Checkpoint action mode differs from the evaluation task")
    actor = TanhGaussianActor(checkpoint["in_dim"], checkpoint["act_dim"])
    actor.load_state_dict(checkpoint["actor"])
    return actor, checkpoint


def evaluate_checkpoint(
    checkpoint_path: Path,
    output: Path,
    config: TrainConfig,
    device: str,
    episodes: int,
    seed: int,
    obs_noise: float = 0.0,
    latency: int = 0,
    friction_scale: float = 1.0,
    mass_scale: float = 1.0,
) -> dict:
    """Evaluate a saved checkpoint and write per-episode outcomes to a new directory."""
    config.validate(require_bc=False)
    if episodes <= 0 or seed < 0:
        raise ValueError("episodes must be positive and seed nonnegative")
    resolved = resolve_device(device)
    torch.set_num_threads(1)
    actor, checkpoint = load_actor(checkpoint_path, config)
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": file_digest(checkpoint_path),
        "checkpoint_step": checkpoint.get("step", 0),
        "device_requested": device,
        "device_resolved": str(resolved),
        "episodes": episodes,
        "first_seed": seed,
        "perturbations": {
            "obs_noise": obs_noise,
            "latency": latency,
            "friction_scale": friction_scale,
            "mass_scale": mass_scale,
        },
        "task": config.as_dict(),
    }
    write_json(output / "metadata.json", metadata)
    env = make_environment(
        config, friction_scale=friction_scale, mass_scale=mass_scale
    )
    try:
        rate, outcomes = evaluate_actor(
            env,
            actor,
            episodes,
            seed,
            device,
            output / "outcomes.jsonl",
            obs_noise=obs_noise,
            latency=latency,
        )
    finally:
        env.close()
    metadata.update(
        success_rate=rate, outcomes=outcomes, completed_episodes=sum(outcomes.values())
    )
    write_json(output / "metadata.json", metadata)
    return metadata
