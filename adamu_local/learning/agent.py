"""BC-anchored actor and ensemble critic updates."""

import copy

import numpy as np
import torch

from .config import TrainConfig
from .models import INPUT_CLIP, EnsembleCritic, TanhGaussianActor
from .runtime import resolve_device


def transition_reward(success: bool, terminated: bool, config: TrainConfig) -> float:
    """Sparse terminal reward with optional per-step cost; timeouts incur no penalty."""
    return -config.step_cost + (
        (1.0 if success else config.fail_value) if terminated else 0.0
    )


class AnchoredAgent:
    """BC-anchored off-policy RL with an adaptive RMS action-deviation dual."""

    def __init__(self, checkpoint: dict, config: TrainConfig) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        self.actor = TanhGaussianActor(checkpoint["in_dim"], checkpoint["act_dim"]).to(
            self.device
        )
        self.actor.load_state_dict(checkpoint["actor"])
        self.actor.log_std_min = self.actor.log_std_max = float(np.log(config.noise))
        if config.action_mode == "ee_delta_fingers" and config.finger_noise:
            log_noise = torch.full(
                (checkpoint["act_dim"],),
                float(np.log(config.noise)),
                device=self.device,
            )
            log_noise[4:] = float(np.log(config.finger_noise))
            self.actor.fixed_log_std = log_noise
        self.base = copy.deepcopy(self.actor).requires_grad_(False).eval()
        self.critic, self.target = (
            EnsembleCritic(
                checkpoint["in_dim"], checkpoint["act_dim"], config.n_critics
            ).to(self.device)
            for _ in range(2)
        )
        self.target.load_state_dict(self.critic.state_dict())
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_opt = torch.optim.Adam(
            self.critic.parameters(), lr=config.critic_lr
        )
        self.log_beta = float(np.log(config.beta_init))

    def normalise(self, inputs: torch.Tensor) -> torch.Tensor:
        return ((inputs - self.base.in_mean) / self.base.in_std).clamp(
            -INPUT_CLIP, INPUT_CLIP
        )

    def critic_update(self, batch: dict, rng: np.random.Generator) -> tuple[dict, dict]:
        cfg = self.config
        batch = {key: value.to(self.device) for key, value in batch.items()}
        with torch.no_grad():
            action, _ = self.actor.sample(batch["boot_x"])
            members = torch.from_numpy(
                rng.choice(cfg.n_critics, cfg.target_subset, replace=False)
            )
            bootstrap = (
                self.target(self.normalise(batch["boot_x"]), action)[members]
                .min(0)
                .values
            )
            lower = min(0.0, cfg.fail_value)
            if cfg.step_cost:
                lower = (
                    lower - cfg.step_cost / (1.0 - cfg.gamma)
                    if cfg.gamma < 1
                    else -float("inf")
                )
            target = (batch["ret"] + batch["boot_discount"] * bootstrap).clamp(
                lower, 1.0
            )
        return self._fit_critic(batch, target)

    def _fit_critic(self, batch: dict, target: torch.Tensor) -> tuple[dict, dict]:
        cfg = self.config
        predicted = self.critic(self.normalise(batch["x"]), batch["action"])
        loss = (predicted - target).pow(2).mean(1).sum()
        self.critic_opt.zero_grad()
        loss.backward()
        self.critic_opt.step()
        with torch.no_grad():
            for parameter, target_parameter in zip(
                self.critic.parameters(), self.target.parameters()
            ):
                target_parameter.lerp_(parameter, cfg.tau)
        return batch, {
            "critic_loss": loss.item(),
            "td_abs_error": (predicted.detach() - target).abs().mean().item(),
            "critic_mse": loss.item() / cfg.n_critics,
            "q_mean": predicted.mean().item(),
            "target_mean": target.mean().item(),
            "q_spread": predicted.std(0).mean().item(),
        }

    def anchor_gap(self, squared_error: torch.Tensor) -> torch.Tensor:
        if self.config.action_mode == "ee_delta_fingers":
            weights = torch.ones_like(squared_error)
            weights[..., 4:] = self.config.finger_anchor_weight
            return (squared_error * weights).mean(-1)
        return squared_error.mean(-1)

    def actor_update(self, batch: dict) -> dict:
        beta = float(np.exp(self.log_beta))
        action = self.actor.mean_action(batch["x"])
        value = self.critic(self.normalise(batch["x"]), action).mean(0)
        squared_error = (action - self.base.mean_action(batch["x"])).pow(2)
        gap = self.anchor_gap(squared_error)
        loss = -beta * value.mean() + gap.mean()
        self.actor_opt.zero_grad()
        loss.backward()
        self.actor_opt.step()
        deviation = gap.mean().sqrt().item()
        self.log_beta = float(
            np.clip(
                self.log_beta
                + self.config.beta_lr * (1.0 - deviation / self.config.delta),
                -5.0,
                10.0,
            )
        )
        return {
            **(
                {
                    "arm_deviation": squared_error[:, :4].mean().sqrt().item(),
                    "finger_deviation": squared_error[:, 4:].mean().sqrt().item(),
                }
                if action.shape[-1] == 16
                else {}
            ),
            "actor_loss": loss.item(),
            "actor_q_loss": (-beta * value.mean()).item(),
            "bc_regularization_loss": gap.mean().item(),
            "q_policy": value.mean().item(),
            "deviation": deviation,
            "deviation_ratio": deviation / self.config.delta,
            "action_saturation": (action.detach().abs() >= 0.99).float().mean().item(),
            "beta": beta,
        }

    def restore(self, checkpoint: dict) -> None:
        for name in ("actor", "critic", "target", "actor_opt", "critic_opt"):
            getattr(self, name).load_state_dict(checkpoint[name])
        self.log_beta = checkpoint["state"]["log_beta"]
