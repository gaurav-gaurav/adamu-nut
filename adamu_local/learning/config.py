"""Configuration schema and validation for BC and RL training."""

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"


@dataclass
class TrainConfig:
    """Task, optimization, and evaluation settings."""

    scene: str = str(ASSETS / "adam_u/scene.xml")
    nut_stl: str = str(ASSETS / "nut.stl")
    grasp: str = str(ASSETS / "grasp_pose.json")
    bc: str = str(ROOT / "checkpoints/bc/fixed100.pt")
    setup: str = "precise_wide"
    observation_mode: str = "current"
    variant: str = "pads"
    action_mode: str = "ee_delta"
    device: str = "cpu"
    eval_device: str = "cpu"
    seed: int = 0
    total_steps: int = 100000
    gamma: float = 0.995
    n_step: int = 1
    step_cost: float = 0.005
    reward_mode: str = "terminal_unit"
    fail_value: float = -1.0
    tau: float = 0.005
    critic_lr: float = 0.0003
    actor_lr: float = 0.0001
    batch: int = 256
    utd: int = 8
    n_critics: int = 10
    target_subset: int = 2
    actor_every: int = 4
    random_steps: int = 0
    warmup_episodes: int = 20
    actor_start: int = 10000
    noise: float = 0.05
    finger_noise: float = 0.0  # 0 inherits arm noise
    finger_anchor_weight: float = 1.0
    delta: float = 0.02
    beta_init: float = 1.0
    beta_lr: float = 0.005
    log_every: int = 1000
    save_every: int = 2000
    eval_every: int = 5000
    eval_episodes: int = 100
    eval_seed: int = 500000
    target_entropy: float = -2.5
    alpha_init: float = 0.001
    alpha_lr: float = 0.0003
    policy_initialization: str = "bc"
    method: str = "anchored"
    demo_dataset: str = str(ROOT / "data/fixed100.npz")
    demo_count: int = 100

    @property
    def state_dim(self) -> int:
        return 27 if self.observation_mode == "tracking" else 23

    def validate(self, require_bc: bool = True) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ValueError(f"{item.name} must be finite")
        positive = (
            "total_steps",
            "n_step",
            "batch",
            "utd",
            "n_critics",
            "target_subset",
            "actor_every",
            "log_every",
            "save_every",
            "eval_every",
            "eval_episodes",
        )
        for name in positive:
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "seed",
            "eval_seed",
            "actor_start",
            "warmup_episodes",
            "random_steps",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in (
            "critic_lr",
            "actor_lr",
            "noise",
            "delta",
            "beta_init",
            "beta_lr",
            "alpha_init",
            "alpha_lr",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0 < self.gamma <= 1 or not 0 < self.tau <= 1:
            raise ValueError("gamma and tau must lie in (0, 1]")
        if self.reward_mode != "terminal_unit":
            raise ValueError("Unsupported reward_mode")
        if self.step_cost < 0 or self.fail_value > 0:
            raise ValueError("step_cost must be >= 0 and fail_value <= 0")
        if self.target_subset > self.n_critics:
            raise ValueError("target_subset cannot exceed n_critics")
        if self.setup != "precise_wide" or self.variant != "pads":
            raise ValueError("Unsupported setup or hand variant")
        if self.finger_noise < 0 or self.finger_anchor_weight <= 0:
            raise ValueError("finger_noise must be >= 0 and finger_anchor_weight > 0")
        if (self.finger_noise != 0 or self.finger_anchor_weight != 1) and (
            self.action_mode != "ee_delta_fingers" or self.method != "anchored"
        ):
            raise ValueError(
                "Finger-specific noise/anchor settings require ee_delta_fingers with anchored RL"
            )
        if self.action_mode not in ("ee_delta", "ee_delta_fingers"):
            raise ValueError("Unsupported action_mode")
        if self.action_mode == "ee_delta_fingers" and self.method != "anchored":
            raise ValueError("ee_delta_fingers requires method='anchored'")
        if self.observation_mode not in ("current", "tracking"):
            raise ValueError("observation_mode must be 'current' or 'tracking'")
        if self.policy_initialization not in ("bc", "random"):
            raise ValueError("policy_initialization must be 'bc' or 'random'")
        if self.policy_initialization == "random" and self.method != "balanced_sac":
            raise ValueError("policy_initialization='random' requires balanced_sac")
        if self.method not in ("anchored", "balanced_sac"):
            raise ValueError("method must be 'anchored' or 'balanced_sac'")
        if self.n_step != 1:
            raise ValueError("Only n_step=1 is supported")
        if self.method == "balanced_sac":
            if self.batch % 2 != 0:
                raise ValueError("balanced_sac requires an even batch size")
            if self.action_mode != "ee_delta" or self.demo_count <= 0:
                raise ValueError("balanced_sac requires ee_delta demonstrations")
            if not Path(self.demo_dataset).is_file():
                raise FileNotFoundError(self.demo_dataset)
        for name in ("scene", "nut_stl", "grasp") + (("bc",) if require_bc else ()):
            if not Path(getattr(self, name)).is_file():
                raise FileNotFoundError(getattr(self, name))

    @classmethod
    def from_json(
        cls,
        path: str | Path | None,
        overrides: dict | None = None,
        require_bc: bool = True,
    ) -> "TrainConfig":
        values = json.loads(Path(path).read_text()) if path else {}
        values.update(overrides or {})
        unknown = set(values) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        for name in ("scene", "nut_stl", "grasp", "bc", "demo_dataset"):
            if name in values and not Path(values[name]).is_absolute():
                values[name] = str(ROOT / values[name])
        config = cls(**values)
        config.validate(require_bc=require_bc)
        return config

    def as_dict(self) -> dict:
        data = asdict(self)
        for name in ("scene", "nut_stl", "grasp", "bc", "demo_dataset"):
            value = data.get(name)
            if not value:
                continue
            try:
                data[name] = Path(value).resolve().relative_to(ROOT).as_posix()
            except ValueError:
                pass
        return data
