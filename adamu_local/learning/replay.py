"""Episode-contiguous replay buffer with terminal-aware bootstrapping."""

import numpy as np
import torch

from .models import policy_input


class EpisodeBuffer:
    """Store episodes contiguously to support episode-boundary-safe sampling."""

    def __init__(
        self, capacity: int, state_dim: int, act_dim: int, frames: int = 2
    ) -> None:
        self.frames = frames
        self.state = np.zeros((capacity, state_dim), np.float32)
        self.prev_state = np.zeros((capacity, state_dim), np.float32)
        self.next_state = np.zeros((capacity, state_dim), np.float32)
        self.action = np.zeros((capacity, act_dim), np.float32)
        self.goal = np.zeros((capacity, 5), np.float32)
        self.reward = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.episode_end = np.zeros(capacity, np.float32)
        self.size = 0

    def add_episode(
        self,
        state: np.ndarray,
        next_state: np.ndarray,
        action: np.ndarray,
        goal: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        episode_end: np.ndarray | None = None,
    ) -> None:
        n = len(state)
        if n == 0:
            raise ValueError("Episode cannot be empty")
        if episode_end is None:
            episode_end = np.zeros(n, np.float32)
            episode_end[-1] = 1
        if len(done) != n or len(episode_end) != n:
            raise ValueError("Mask lengths must match episode length")
        if not episode_end[-1] or np.any(episode_end[:-1]):
            raise ValueError("add_episode requires one complete episode")
        if np.any(np.asarray(done) > np.asarray(episode_end)):
            raise ValueError("Termination must also end the episode")
        if self.size + n > len(self.reward):
            raise RuntimeError("Replay buffer capacity exceeded")
        rows = slice(self.size, self.size + n)
        self.state[rows], self.next_state[rows], self.action[rows] = (
            state,
            next_state,
            action,
        )
        self.prev_state[rows] = np.vstack([state[:1], state[:-1]])
        self.goal[rows], self.reward[rows], self.done[rows] = goal, reward, done
        self.episode_end[rows] = episode_end
        self.size += n

    def sample(
        self, n: int, n_step: int, gamma: float, rng: np.random.Generator
    ) -> dict[str, torch.Tensor]:
        idx = rng.integers(0, self.size, n)
        ret = np.zeros(n, np.float32)
        steps = np.zeros(n, np.int64)
        alive = np.ones(n, bool)
        for k in range(n_step):
            j = np.minimum(idx + k, self.size - 1)
            ret += alive * gamma**k * self.reward[j]
            steps += alive
            alive &= self.episode_end[j] == 0.0
        last = idx + steps - 1
        batch = {
            "x": policy_input(
                self.prev_state[idx], self.state[idx], self.goal[idx], self.frames
            ),
            "action": self.action[idx],
            "ret": ret,
            "boot_x": policy_input(
                self.state[last], self.next_state[last], self.goal[last], self.frames
            ),
            "boot_discount": (gamma**steps * (1.0 - self.done[last])).astype(
                np.float32
            ),
        }
        return {k: torch.from_numpy(v) for k, v in batch.items()}

    def state_dict(self) -> dict:
        n = self.size
        return {
            "size": n,
            "state": self.state[:n],
            "prev_state": self.prev_state[:n],
            "next_state": self.next_state[:n],
            "action": self.action[:n],
            "goal": self.goal[:n],
            "reward": self.reward[:n],
            "done": self.done[:n],
            "episode_end": self.episode_end[:n],
            "termination_schema": 2,
        }

    def load_state_dict(self, s: dict) -> None:
        if s.get("termination_schema") != 2:
            raise ValueError("Incompatible replay buffer format")
        self.size = n = s["size"]
        for k in (
            "state",
            "prev_state",
            "next_state",
            "action",
            "goal",
            "reward",
            "done",
            "episode_end",
        ):
            getattr(self, k)[:n] = s[k]
