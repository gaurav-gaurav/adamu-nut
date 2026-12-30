"""Actor and ensemble critic networks."""

from itertools import pairwise

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0
INPUT_CLIP = 5.0
STATE_DIM = 23


class TanhGaussianActor(nn.Module):
    """Normalized MLP outputting tanh-bounded Gaussian actions."""

    def __init__(
        self, in_dim: int, act_dim: int, hidden: tuple[int, ...] = (256, 256, 256)
    ) -> None:
        super().__init__()
        layers, width = [], in_dim
        for size in hidden:
            layers += [nn.Linear(width, size), nn.ReLU()]
            width = size
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, 2 * act_dim)
        self.log_std_min, self.log_std_max = LOG_STD_MIN, LOG_STD_MAX
        self.register_buffer("fixed_log_std", None, persistent=False)
        self.register_buffer("in_mean", torch.zeros(in_dim))
        self.register_buffer("in_std", torch.ones(in_dim))

    def set_normalizer(self, inputs: np.ndarray) -> None:
        self.in_mean.copy_(torch.as_tensor(inputs.mean(0), dtype=torch.float32))
        self.in_std.copy_(
            torch.as_tensor(np.maximum(inputs.std(0), 1e-6), dtype=torch.float32)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = ((x - self.in_mean) / self.in_std).clamp(-INPUT_CLIP, INPUT_CLIP)
        mean, log_std = self.head(self.body(x)).chunk(2, dim=-1)
        if self.fixed_log_std is not None:
            return mean, self.fixed_log_std.expand_as(log_std)
        return mean, log_std.clamp(self.log_std_min, self.log_std_max)

    def mean_action(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self(x)[0])

    def sample(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self(x)
        dist = torch.distributions.Normal(mean, log_std.exp())
        raw = dist.rsample()
        action = torch.tanh(raw)
        log_prob = (
            dist.log_prob(raw) - 2.0 * (np.log(2.0) - raw - F.softplus(-2.0 * raw))
        ).sum(-1)
        return action, log_prob


def policy_input(
    prev_state: np.ndarray, state: np.ndarray, goal: np.ndarray, frames: int = 2
) -> np.ndarray:
    """Assemble single-frame or two-frame policy input."""
    del goal
    if frames == 1:
        return np.asarray(state, np.float32)
    return np.concatenate([prev_state, state], axis=-1).astype(np.float32)


def history_frames(in_dim: int, state_dim: int = STATE_DIM) -> int:
    if state_dim <= 0 or in_dim not in (state_dim, 2 * state_dim):
        raise ValueError(
            f"Expected {state_dim} or {2 * state_dim} input features, got {in_dim}"
        )
    return in_dim // state_dim


class ActorRunner:
    """Deterministic rollout wrapper maintaining one previous observation frame."""

    def __init__(
        self, actor: TanhGaussianActor, act_dim: int = 5, state_dim: int = STATE_DIM
    ) -> None:
        self.actor, self.act_dim = actor.eval(), act_dim
        self.frames = history_frames(actor.in_mean.numel(), state_dim)
        self.reset()

    def reset(self) -> None:
        self.prev = None

    @torch.no_grad()
    def __call__(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        state = obs["observation"]
        previous = state if self.prev is None else self.prev
        x = torch.from_numpy(
            policy_input(previous, state, obs["desired_goal"], self.frames)
        )
        self.prev = state
        return self.actor.mean_action(x.to(self.actor.in_mean.device)).cpu().numpy()


class EnsembleCritic(nn.Module):
    """Batched ensemble of LayerNorm Q-networks."""

    def __init__(
        self,
        in_dim: int,
        act_dim: int,
        n_critics: int,
        hidden: tuple[int, ...] = (256, 256),
    ) -> None:
        super().__init__()
        dims = [in_dim + act_dim, *hidden, 1]
        self.weights, self.biases = nn.ParameterList(), nn.ParameterList()
        self.ln_gain, self.ln_bias = nn.ParameterList(), nn.ParameterList()
        for i, (d_in, d_out) in enumerate(pairwise(dims)):
            bound = 1.0 / np.sqrt(d_in)
            self.weights.append(
                nn.Parameter(
                    torch.empty(n_critics, d_in, d_out).uniform_(-bound, bound)
                )
            )
            self.biases.append(
                nn.Parameter(torch.empty(n_critics, 1, d_out).uniform_(-bound, bound))
            )
            if i < len(hidden):
                self.ln_gain.append(nn.Parameter(torch.ones(n_critics, 1, d_out)))
                self.ln_bias.append(nn.Parameter(torch.zeros(n_critics, 1, d_out)))
        self.n_critics = n_critics

    def forward(self, x: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        h = torch.cat([x, action], dim=-1).unsqueeze(0).expand(self.n_critics, -1, -1)
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = torch.baddbmm(b, h, w)
            if i < len(self.ln_gain):
                h = F.layer_norm(h, h.shape[-1:]) * self.ln_gain[i] + self.ln_bias[i]
                h = F.relu(h)
        return h.squeeze(-1)
