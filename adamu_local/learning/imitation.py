"""Single-action behavioral cloning with episode-safe observation history."""

import logging
from pathlib import Path

import numpy as np
import torch

from .config import TrainConfig
from .evaluation import evaluate_actor, make_environment
from .models import TanhGaussianActor, history_frames, policy_input
from .runtime import CsvLog, file_digest, resolve_device, save_checkpoint, write_json

LOGGER = logging.getLogger(__name__)


def load_demonstrations(
    path: Path,
    count: int | None = None,
    max_distance: float = 0.005,
    frames: int = 2,
    action_mode: str = "ee_delta",
    state_dim: int = 23,
) -> tuple:
    """Select qualified episodes in dataset order and reset history at boundaries."""
    if count is not None and count <= 0:
        raise ValueError("Demonstration count must be positive")
    with np.load(path) as data:
        qualified = np.flatnonzero(
            data["success"] & (data["final_distance"] <= max_distance)
        )
        if count is not None and count > len(qualified):
            raise ValueError(
                "Requested more qualifying demonstrations than are available"
            )
        keep = qualified[:count]
        mask = np.isin(data["episode_id"], keep)
        state, episode = data["obs"][mask, :state_dim], data["episode_id"][mask]
        if not len(state):
            raise ValueError("No qualifying demonstration transitions")
        previous = np.roll(state, 1, axis=0)
        first = np.r_[True, episode[1:] != episode[:-1]]
        previous[first] = state[first]
        inputs = policy_input(previous, state, data["desired_goal"][mask], frames)
        actions = data[f"action_{action_mode}"][mask]
    expected_actions = 16 if action_mode == "ee_delta_fingers" else 5
    if inputs.shape[1] != frames * state_dim or actions.shape[1] != expected_actions:
        raise ValueError(
            f"Expected {frames * state_dim}-input, {expected_actions}-action demonstrations"
        )
    return inputs, actions, len(keep)


def train_bc(
    config: TrainConfig,
    dataset: Path,
    output: Path,
    demos: int = 100,
    steps: int = 20000,
    batch: int = 256,
    lr: float = 0.0003,
    frames: int = 2,
    save_every: int = 0,
) -> None:
    """Train BC with MSE loss and a cosine learning-rate schedule."""
    config.validate(require_bc=False)
    history_frames(frames * config.state_dim, config.state_dim)
    if save_every < 0:
        raise ValueError("Checkpoint interval must be nonnegative")
    if min(steps, batch, demos) <= 0 or lr <= 0:
        raise ValueError(
            "BC update count, batch, demo count, and learning rate must be positive"
        )
    device = resolve_device(config.device)
    evaluation_device = resolve_device(config.eval_device)
    torch.set_num_threads(1)
    torch.manual_seed(config.seed)
    inputs, actions, count = load_demonstrations(
        dataset,
        demos,
        frames=frames,
        action_mode=config.action_mode,
        state_dim=config.state_dim,
    )
    actor = TanhGaussianActor(inputs.shape[1], actions.shape[1])
    actor.set_normalizer(inputs)
    actor.to(device)
    x, y = (
        torch.as_tensor(inputs, device=device),
        torch.as_tensor(actions, device=device),
    )
    optimizer = torch.optim.Adam(actor.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "config": config.as_dict(),
        "dataset": str(dataset.resolve()),
        "dataset_sha256": file_digest(dataset),
        "demos": count,
        "transitions": len(inputs),
        "updates": steps,
        "batch": batch,
        "learning_rate": lr,
        "history_frames": frames,
        "bc_loss": "action MSE"
        if config.action_mode == "ee_delta"
        else "0.5 * arm_mse + 0.5 * hand_mse",
        "checkpoint_every": save_every,
        "device_resolved": str(device),
        "eval_device_resolved": str(evaluation_device),
    }
    write_json(output / "config.json", metadata)

    def save_actor(path: Path, update: int) -> None:
        save_checkpoint(
            path,
            {
                "actor": actor.state_dict(),
                "bc_update": update,
                "in_dim": inputs.shape[1],
                "act_dim": actions.shape[1],
                "variant": config.variant,
                "demos": count,
                "chunk": 1,
                "action_mode": config.action_mode,
                "history_frames": frames,
                "observation_mode": config.observation_mode,
            },
        )

    loss_log = CsvLog(
        output / "train.csv",
        ["update", "bc_loss", "arm_mse", "hand_mse", "learning_rate"],
    )
    try:
        for step in range(1, steps + 1):
            indices = torch.randint(len(x), (batch,), device=device)
            squared_error = (actor.mean_action(x[indices]) - y[indices]).pow(2)
            loss = (
                squared_error.mean()
                if config.action_mode == "ee_delta"
                else 0.5 * (squared_error[:, :4].mean() + squared_error[:, 4:].mean())
            )
            optimizer.zero_grad()
            loss.backward()
            learning_rate = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            loss_log.write(
                update=step,
                bc_loss=loss.item(),
                arm_mse=squared_error[:, :4].mean().item(),
                hand_mse=squared_error[:, 4:].mean().item(),
                learning_rate=learning_rate,
            )
            if save_every and step % save_every == 0:
                save_actor(output / f"bc_update_{step:06d}.pt", step)
            if step % max(1, steps // 4) == 0:
                LOGGER.info("BC update %d loss %.5f", step, loss.item())
    finally:
        loss_log.close()
    save_actor(output / "bc.pt", steps)
    env = make_environment(config)
    try:
        rate, outcomes = evaluate_actor(
            env,
            actor,
            config.eval_episodes,
            config.eval_seed,
            config.eval_device,
            output / "evaluation.jsonl",
        )
    finally:
        env.close()
    write_json(output / "evaluation.json", {"success_rate": rate, "outcomes": outcomes})
