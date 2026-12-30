"""Regenerate the selected demonstration episodes using their recorded task seeds."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .config import ROOT, TrainConfig
from .evaluation import make_environment
from .runtime import write_json
from .simulation.expert import Expert, rollout


def collect_demonstrations(dataset: str, output: Path) -> None:
    """Replay the original task list and retain the labels consumed by training."""
    count = 100 if dataset == "fixed100" else 300
    cfg = TrainConfig.from_json(ROOT / "configs/fixed_delta002.json")
    cfg = replace(cfg, observation_mode="current" if count == 100 else "tracking")
    tasks = json.loads((ROOT / "data/tasks.json").read_text())[:count]
    env = make_environment(cfg)
    expert = Expert(env)
    trajectories, distances = [], []
    try:
        for index, item in enumerate(tasks):
            task = item["task"]
            trajectory, info = rollout(
                env,
                expert,
                (np.array(task[0]), task[1], np.array(task[2])),
                item["reset_seed"],
                np.random.default_rng(item["noise_seed"]),
            )
            if not info["is_success"] or info["distance"] > 0.005:
                raise RuntimeError(
                    f"Recorded demonstration {index} failed qualification"
                )
            a = trajectory["action_ee_delta"]
            if count == 300:
                targets = np.stack([env._finger_targets(v[4]) for v in a])
                trajectory["action_ee_delta_fingers"] = np.c_[
                    a[:, :4], np.stack([env.fingers_to_action(q) for q in targets])
                ].astype(np.float32)
            trajectories.append(trajectory)
            distances.append(info["distance"])
            if (index + 1) % 10 == 0:
                print(f"Collected {index + 1}/{count} demonstrations", flush=True)
    finally:
        env.close()
    keys = (
        [
            "obs",
            "next_obs",
            "desired_goal",
            "action_ee_delta",
            "executed_action",
            "terminated",
        ]
        if count == 100
        else ["obs", "desired_goal", "action_ee_delta_fingers"]
    )
    arrays = {k: np.concatenate([t[k] for t in trajectories]) for k in keys}
    arrays.update(
        episode_id=np.repeat(np.arange(count), [len(t["obs"]) for t in trajectories]),
        success=np.ones(count, bool),
        final_distance=np.array(distances),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    with np.load(ROOT / "data" / f"{dataset}.npz") as reference:
        matches = {k: bool(np.array_equal(reference[k], v)) for k, v in arrays.items()}
    write_json(
        output.with_suffix(".json"),
        {
            "episodes": count,
            "transitions": len(arrays["obs"]),
            "reference_array_matches": matches,
        },
    )
    if not all(matches.values()):
        raise RuntimeError(
            "Regenerated data differ from the supplied reference. See the comparison JSON."
        )
