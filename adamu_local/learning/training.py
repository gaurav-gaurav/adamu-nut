"""Training loop for BC-anchored RL and balanced-replay SAC/RLPD."""

import logging
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from .agent import AnchoredAgent, transition_reward
from .config import TrainConfig
from .evaluation import evaluate_actor, make_environment
from .models import history_frames, policy_input
from .replay import EpisodeBuffer
from .runtime import (
    CsvLog,
    file_digest,
    resolve_device,
    restore_rng,
    rng_state,
    save_checkpoint,
    write_json,
)

LOGGER = logging.getLogger(__name__)
TRAIN_FIELDS = [
    "step",
    "episodes",
    "success_100",
    "time_limit_100",
    "dropped_100",
    "critic_loss",
    "actor_loss",
    "actor_q_loss",
    "bc_regularization_loss",
    "deviation_ratio",
    "arm_deviation",
    "finger_deviation",
    "action_saturation",
    "td_abs_error",
    "critic_mse",
    "q_mean",
    "target_mean",
    "q_policy",
    "q_spread",
    "deviation",
    "beta",
    "alpha",
    "alpha_loss",
    "entropy",
    "policy_std",
    "log_prob",
    "delta",
    "critic_updates",
    "actor_updates",
    "steps_per_s",
]
OUTCOMES = ("success", "dropped", "time_limit", "off_table", "sim_error")


def checkpoint_payload(
    agent: AnchoredAgent,
    replay: EpisodeBuffer,
    state: dict,
    rng: np.random.Generator,
    metadata: dict,
    full: bool = True,
) -> dict:
    state = dict(state, log_beta=agent.log_beta)
    payload = {
        "actor": agent.actor.state_dict(),
        "in_dim": agent.actor.in_mean.numel(),
        "act_dim": agent.actor.head.out_features // 2,
        "variant": agent.config.variant,
        "action_mode": agent.config.action_mode,
        "step": state["step"],
        "state": state,
        "config": agent.config.as_dict(),
        "metadata": metadata,
    }
    if hasattr(agent, "extra_state"):
        payload["method_state"] = agent.extra_state()
    if full:
        payload.update(
            critic=agent.critic.state_dict(),
            target=agent.target.state_dict(),
            actor_opt=agent.actor_opt.state_dict(),
            critic_opt=agent.critic_opt.state_dict(),
            buffer=replay.state_dict(),
            rng=rng.bit_generator.state,
            **rng_state(agent.device),
        )
    return payload


def check_resume(checkpoint: dict, config: TrainConfig, bc_digest: str) -> None:
    required = {"critic", "target", "actor_opt", "critic_opt", "buffer", "rng", "state"}
    if not required.issubset(checkpoint):
        raise ValueError("Resume requires a full checkpoint such as last.pt")
    if checkpoint["state"]["delta"] != config.delta:
        raise ValueError("Resume delta differs from the saved run")
    old = checkpoint.get("config")
    if old:
        mutable = {"device", "eval_device", "total_steps", "log_every", "save_every"}
        changed = [
            key
            for key, value in old.items()
            if key not in mutable and config.as_dict().get(key) != value
        ]
        if changed:
            raise ValueError(f"Resume changes training settings: {changed}")
    identity = checkpoint.get("metadata", {}).get("bc_sha256")
    if identity and identity != bc_digest:
        raise ValueError("Resume BC checkpoint identity differs")
    if config.total_steps <= checkpoint["step"]:
        raise ValueError("total_steps must exceed the resumed step")


def train(config: TrainConfig, run_dir: Path, resume: Path | None = None) -> None:
    """Run one training seed in a fresh output directory."""
    config.validate()
    device = resolve_device(config.device)
    eval_device = resolve_device(config.eval_device)
    torch.set_num_threads(1)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    bc = torch.load(config.bc, map_location="cpu", weights_only=False)
    state_dim = config.state_dim
    act_dim = 16 if config.action_mode == "ee_delta_fingers" else 5
    frames = history_frames(bc["in_dim"], state_dim)
    if (
        bc["act_dim"] != act_dim
        or bc.get("action_mode", "ee_delta") != config.action_mode
    ):
        raise ValueError(
            "BC checkpoint dimensions or action mode differ from the configured task"
        )
    if bc.get("variant", config.variant) != config.variant:
        raise ValueError("BC hand variant differs from the configured task")

    if config.method == "balanced_sac":
        from .sac import SACDemoAgent, load_demo_replay

        agent = SACDemoAgent(bc, config)
        demonstration_replay = load_demo_replay(config, frames)
    else:
        agent = AnchoredAgent(bc, config)
        demonstration_replay = None

    replay = EpisodeBuffer(config.total_steps + 1000, state_dim, act_dim, frames)
    state = {
        "step": 0,
        "episodes": 0,
        "updates": 0,
        "log_beta": agent.log_beta,
        "delta": config.delta,
        "base_eval": None,
        "best_eval": -1.0,
        "last_eval_step": -1,
    }
    metadata = {
        "device_requested": config.device,
        "device_resolved": str(device),
        "eval_device_requested": config.eval_device,
        "eval_device_resolved": str(eval_device),
        "bc_sha256": file_digest(config.bc),
        "history_frames": frames,
        "state_dim": state_dim,
        "act_dim": act_dim,
        "torch_version": torch.__version__,
        "resume_from": resume.name if resume else None,
    }
    if demonstration_replay is not None:
        metadata["demo_dataset_sha256"] = file_digest(config.demo_dataset)
        metadata["demo_transitions"] = demonstration_replay.size
        metadata["demo_sampling"] = "50% offline, 50% online"

    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        check_resume(saved, config, metadata["bc_sha256"])
        agent.restore(saved)
        replay.load_state_dict(saved["buffer"])
        rng.bit_generator.state = saved["rng"]
        state.update(saved["state"])
        restore_rng(saved, device)
        metadata["resume_sha256"] = file_digest(resume)

    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "config.json", config.as_dict())
    write_json(run_dir / "metadata.json", metadata)

    with ExitStack() as cleanup:
        env, evaluation_env = make_environment(config), make_environment(config)
        cleanup.callback(env.close)
        cleanup.callback(evaluation_env.close)
        train_log = CsvLog(run_dir / "train.csv", TRAIN_FIELDS)
        episode_log = CsvLog(
            run_dir / "episodes.csv",
            [
                "step",
                "episode",
                "outcome",
                "length",
                "final_distance_mm",
                "episode_return",
            ],
        )
        eval_log = CsvLog(
            run_dir / "eval.csv", ["step", "success_rate", *OUTCOMES, "delta", "beta"]
        )
        for log in (train_log, episode_log, eval_log):
            cleanup.callback(log.close)

        def save(name: str, full: bool = True) -> None:
            save_checkpoint(
                run_dir / name,
                checkpoint_payload(agent, replay, state, rng, metadata, full),
            )

        def evaluate() -> float:
            rate, outcomes = evaluate_actor(
                evaluation_env,
                agent.actor,
                config.eval_episodes,
                config.eval_seed,
                config.eval_device,
            )
            state["last_eval_step"] = state["step"]
            eval_log.write(
                step=state["step"],
                success_rate=rate,
                delta=config.delta,
                beta=float(np.exp(agent.log_beta)),
                **{key: outcomes.get(key, 0) for key in OUTCOMES},
            )
            LOGGER.info("Step %d evaluation %.1f%%", state["step"], 100 * rate)
            return rate

        if not resume:
            state["base_eval"] = state["best_eval"] = evaluate()
            save("best.pt", full=False)
        else:
            save("resume_start.pt", full=False)
            state["best_eval"] = evaluate()
            save("best.pt", full=False)

        started, initial_step = time.monotonic(), state["step"]
        next_eval = (state["step"] // config.eval_every + 1) * config.eval_every
        next_log = state["step"] + config.log_every
        next_save = state["step"] + config.save_every
        recent, sums, counts = [], {}, {}

        def track(stats: dict) -> None:
            for key, value in stats.items():
                sums[key] = sums.get(key, 0.0) + value
                counts[key] = counts.get(key, 0) + 1

        while state["step"] < config.total_steps:
            obs, _ = env.reset(seed=config.seed * 1000000 + state["episodes"])
            previous, done = obs["observation"], False
            episode_start = state["step"]
            episode = {
                key: []
                for key in (
                    "state",
                    "next_state",
                    "action",
                    "goal",
                    "reward",
                    "done",
                    "episode_end",
                )
            }
            while not done:
                inputs = torch.from_numpy(
                    policy_input(
                        previous, obs["observation"], obs["desired_goal"], frames
                    )
                )
                if state["step"] < config.random_steps:
                    action = rng.uniform(-1.0, 1.0, act_dim).astype(np.float32)
                else:
                    with torch.no_grad():
                        action = agent.actor.sample(inputs.to(device))[0].cpu().numpy()
                next_obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                values = (
                    obs["observation"],
                    next_obs["observation"],
                    action,
                    obs["desired_goal"],
                    transition_reward(info["is_success"], terminated, config),
                    float(terminated),
                    float(done),
                )
                for key, value in zip(episode, values):
                    episode[key].append(value)
                previous, obs = obs["observation"], next_obs
                state["step"] += 1

            replay.add_episode(*(np.array(value) for value in episode.values()))
            outcome = info["termination_reason"] or "time_limit"
            recent.append(outcome)
            episode_log.write(
                step=state["step"],
                episode=state["episodes"],
                outcome=outcome,
                length=len(episode["state"]),
                final_distance_mm=1000 * info["distance"],
                episode_return=float(np.sum(episode["reward"])),
            )
            state["episodes"] += 1

            eligible_steps = max(
                0, state["step"] - max(episode_start, config.random_steps)
            )
            if state["episodes"] >= config.warmup_episodes and eligible_steps > 0:
                for _ in range(config.utd * eligible_steps):
                    state["updates"] += 1
                    if demonstration_replay is not None:
                        online = replay.sample(
                            config.batch // 2, config.n_step, config.gamma, rng
                        )
                        offline = demonstration_replay.sample(
                            config.batch // 2, config.n_step, config.gamma, rng
                        )
                        batch = {
                            k: torch.cat((offline[k], online[k])) for k in online
                        }
                    else:
                        batch = replay.sample(
                            config.batch, config.n_step, config.gamma, rng
                        )
                    batch, stats = agent.critic_update(batch, rng)
                    track(stats)
                    if (
                        state["step"] >= config.actor_start
                        and state["updates"] % config.actor_every == 0
                    ):
                        track(agent.actor_update(batch))

            if state["step"] >= next_log or state["step"] >= config.total_steps:
                next_log += config.log_every
                recent = recent[-100:]
                train_log.write(
                    step=state["step"],
                    episodes=state["episodes"],
                    delta=config.delta,
                    success_100=float(np.mean([o == "success" for o in recent])),
                    time_limit_100=float(np.mean([o == "time_limit" for o in recent])),
                    dropped_100=float(np.mean([o == "dropped" for o in recent])),
                    critic_updates=counts.get("critic_loss", 0),
                    actor_updates=counts.get("actor_loss", 0),
                    steps_per_s=(state["step"] - initial_step)
                    / max(time.monotonic() - started, 1e-6),
                    **{
                        key: sums[key] / counts[key] if counts.get(key, 0) else None
                        for key in (
                            "critic_loss",
                            "actor_loss",
                            "actor_q_loss",
                            "bc_regularization_loss",
                            "deviation_ratio",
                            "arm_deviation",
                            "finger_deviation",
                            "action_saturation",
                            "td_abs_error",
                            "critic_mse",
                            "q_mean",
                            "target_mean",
                            "q_policy",
                            "q_spread",
                            "deviation",
                            "beta",
                            "alpha",
                            "alpha_loss",
                            "entropy",
                            "policy_std",
                            "log_prob",
                        )
                    },
                )
                sums.clear()
                counts.clear()

            if state["step"] >= next_eval or state["step"] >= config.total_steps:
                next_eval += config.eval_every
                rate = evaluate()
                save(f"step_{state['step']}.pt", full=False)
                if rate > state["best_eval"]:
                    state["best_eval"] = rate
                    save("best.pt", full=False)

            if state["step"] >= next_save:
                next_save += config.save_every
                save("last.pt")

        save("last.pt")
        write_json(
            run_dir / "completed.json",
            {"step": state["step"], "best_validation": state["best_eval"]},
        )
