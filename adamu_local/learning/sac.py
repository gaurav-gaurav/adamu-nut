"""Ensemble SAC / RLPD baseline with 50/50 demonstration replay and auto-entropy."""

import copy

import numpy as np
import torch

from .agent import AnchoredAgent, transition_reward
from .models import EnsembleCritic, TanhGaussianActor
from .replay import EpisodeBuffer
from .runtime import resolve_device


def load_demo_replay(config, frames: int, extra_capacity: int = 0) -> EpisodeBuffer:
    """Load executed actions from qualified demonstration episodes into a replay buffer."""
    with np.load(config.demo_dataset) as data:
        ids = np.flatnonzero(data["success"] & (data["final_distance"] <= 0.005))
        if config.demo_count > len(ids):
            raise ValueError("Insufficient qualified demonstration episodes")
        ids = ids[: config.demo_count]
        size = sum(np.sum(data["episode_id"] == i) for i in ids)
        actions = data["executed_action"]
        if (
            actions.shape != (len(data["obs"]), 5)
            or not np.isfinite(actions).all()
            or np.max(np.abs(actions)) > 1
        ):
            raise ValueError("Invalid executed demonstration actions")
        replay = EpisodeBuffer(
            int(size) + extra_capacity, data["obs"].shape[1], 5, frames
        )
        for episode_id in ids:
            mask = data["episode_id"] == episode_id
            state = data["obs"][mask]
            next_state = data["next_obs"][mask]
            done = np.zeros(len(state), np.float32)
            done[-1] = 1
            if not data["terminated"][mask][-1]:
                raise ValueError("Qualified demonstration must end in termination")
            rewards = np.array(
                [transition_reward(bool(last), bool(last), config) for last in done],
                np.float32,
            )
            replay.add_episode(
                state,
                next_state,
                actions[mask],
                data["desired_goal"][mask],
                rewards,
                done,
            )
    return replay


class SACDemoAgent(AnchoredAgent):
    """Auto-entropy ensemble SAC with 50/50 demo/online replay (BC-init or random-init RLPD)."""

    def __init__(self, checkpoint: dict, config) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        self.actor = TanhGaussianActor(checkpoint["in_dim"], checkpoint["act_dim"]).to(
            self.device
        )
        if config.policy_initialization == "bc":
            self.actor.load_state_dict(checkpoint["actor"])
            # BC only fits the action mean; initialize the log-std head explicitly.
            with torch.no_grad():
                self.actor.head.weight[5:].zero_()
                self.actor.head.bias[5:].fill_(float(np.log(config.noise)))
        else:
            for layer in self.actor.modules():
                if isinstance(layer, torch.nn.Linear):
                    torch.nn.init.xavier_uniform_(layer.weight)
                    torch.nn.init.zeros_(layer.bias)
            with torch.no_grad():
                for name in ("in_mean", "in_std"):
                    getattr(self.actor, name).copy_(checkpoint["actor"][name])
            self.actor.log_std_min = -20.0

        self.base = copy.deepcopy(self.actor).requires_grad_(False).eval()
        self.critic = EnsembleCritic(checkpoint["in_dim"], 5, config.n_critics).to(
            self.device
        )
        if config.policy_initialization == "random":
            with torch.no_grad():
                for weight, bias in zip(self.critic.weights, self.critic.biases):
                    for member in weight:
                        torch.nn.init.xavier_uniform_(member)
                    bias.zero_()
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_opt = torch.optim.Adam(
            self.critic.parameters(), lr=config.critic_lr
        )
        self.log_alpha = torch.tensor(
            float(np.log(config.alpha_init)), device=self.device, requires_grad=True
        )
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=config.alpha_lr)
        self.log_beta = 0.0

    def critic_update(self, batch: dict, rng: np.random.Generator) -> tuple[dict, dict]:
        batch = {key: value.to(self.device) for key, value in batch.items()}
        with torch.no_grad():
            action, logp = self.actor.sample(batch["boot_x"])
            values = self.target(self.normalise(batch["boot_x"]), action)
            members = rng.choice(
                self.config.n_critics, self.config.target_subset, replace=False
            )
            bootstrap = values[members].min(0).values - self.log_alpha.exp() * logp
            target = batch["ret"] + batch["boot_discount"] * bootstrap
        return self._fit_critic(batch, target)

    def actor_update(self, batch: dict) -> dict:
        self.critic.requires_grad_(False)
        try:
            action, log_prob = self.actor.sample(batch["x"])
            value = self.critic(self.normalise(batch["x"]), action).mean(0)
            loss = (self.log_alpha.detach().exp() * log_prob - value).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite SAC actor loss")
            self.actor_opt.zero_grad()
            loss.backward()
            self.actor_opt.step()
        finally:
            self.critic.requires_grad_(True)
        alpha_loss = -(
            self.log_alpha * (log_prob.detach() + self.config.target_entropy)
        ).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()
        with torch.no_grad():
            std = self.actor(batch["x"])[1].exp().mean()
            mean = self.actor.mean_action(batch["x"])
            gap = (mean - self.base.mean_action(batch["x"])).square().mean()
        return {
            "actor_loss": loss.item(),
            "actor_q_loss": -value.mean().item(),
            "q_policy": value.mean().item(),
            "deviation": gap.sqrt().item(),
            "action_saturation": (mean.abs() >= 0.99).float().mean().item(),
            "alpha": self.log_alpha.exp().item(),
            "alpha_loss": alpha_loss.item(),
            "entropy": -log_prob.mean().item(),
            "policy_std": std.item(),
            "log_prob": log_prob.mean().item(),
        }

    def extra_state(self) -> dict:
        return {
            "log_alpha": self.log_alpha.detach().cpu(),
            "alpha_opt": self.alpha_opt.state_dict(),
        }

    def restore(self, checkpoint: dict) -> None:
        super().restore(checkpoint)
        extra = checkpoint.get("method_state") or {}
        if "log_alpha" in extra:
            self.log_alpha.data.copy_(extra["log_alpha"].to(self.device))
            self.alpha_opt.load_state_dict(extra["alpha_opt"])
        elif "log_alpha" in checkpoint:
            self.log_alpha.data.copy_(checkpoint["log_alpha"].to(self.device))
            self.alpha_opt.load_state_dict(checkpoint["alpha_opt"])
