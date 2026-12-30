"""CLI for demonstration collection, BC/RL training, evaluation, video recording, and smoke tests."""

import argparse
import logging
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parent
BC_RECIPES = {
    "fixed100": ("fixed_delta002", 1),
    "fixed25": ("fixed_demo25", 1),
    "fixed50": ("fixed_demo50", 1),
    "fingers_tracking": ("fingers_tracking_delta002", 1),
    "fingers_two_states": ("fingers_two_states_delta002", 2),
}


def run_smoke(device: str) -> None:
    """Verify environment, datasets, checkpoints, and short BC/RL training paths."""
    import numpy as np
    import torch

    from adamu_local.learning.config import TrainConfig
    from adamu_local.learning.evaluation import (
        evaluate_actor,
        load_actor,
        make_environment,
    )
    from adamu_local.learning.imitation import load_demonstrations, train_bc
    from adamu_local.learning.training import train

    # 1. Verify demonstration datasets load cleanly.
    x_fixed, a_fixed, n_fixed = load_demonstrations(
        ROOT / "data/fixed100.npz", count=100, frames=1, action_mode="ee_delta", state_dim=23
    )
    assert n_fixed == 100 and x_fixed.shape[1] == 23 and a_fixed.shape[1] == 5
    x_fing, a_fing, n_fing = load_demonstrations(
        ROOT / "data/fingers300.npz",
        count=300,
        frames=1,
        action_mode="ee_delta_fingers",
        state_dim=27,
    )
    assert n_fing == 300 and x_fing.shape[1] == 27 and a_fing.shape[1] == 16
    print(f"[ok] datasets: fixed100 ({len(x_fixed)} steps), fingers300 ({len(x_fing)} steps)")

    # 2. Verify BC and RL checkpoint loading + deterministic rollout across all interfaces.
    checks = [
        ("fixed_delta002", ROOT / "checkpoints/bc/fixed100.pt"),
        ("fixed_delta002", ROOT / "checkpoints/rl/fixed_delta002/seed2.pt"),
        ("fingers_tracking_delta002", ROOT / "checkpoints/bc/fingers_tracking.pt"),
        ("fingers_tracking_delta002", ROOT / "checkpoints/rl/fingers_tracking_delta002/seed2.pt"),
        ("fingers_two_states_delta002", ROOT / "checkpoints/bc/fingers_two_states.pt"),
        ("fingers_two_states_delta002", ROOT / "checkpoints/rl/fingers_two_states_delta002/seed2.pt"),
        ("balanced_sac_utd8", ROOT / "checkpoints/rl/balanced_sac_utd8/seed2.pt"),
        ("rlpd_bc_utd20", ROOT / "checkpoints/rl/rlpd_bc_utd20/seed2.pt"),
    ]
    for recipe, ckpt in checks:
        cfg = TrainConfig.from_json(ROOT / "configs" / f"{recipe}.json")
        actor, _ = load_actor(ckpt, cfg)
        env = make_environment(cfg)
        try:
            rate, outcomes = evaluate_actor(env, actor, episodes=2, first_seed=950000, device="cpu")
        finally:
            env.close()
        assert sum(outcomes.values()) == 2 and np.isfinite(rate)
        print(f"[ok] rollout {ckpt.relative_to(ROOT)}: {outcomes}")

    # 3. Short end-to-end training smoke runs (BC, Anchored RL, Balanced SAC, Random-init RLPD).
    with tempfile.TemporaryDirectory(prefix="adamu_smoke_") as tmp:
        tmp_path = Path(tmp)
        cfg_fixed = TrainConfig.from_json(ROOT / "configs/fixed_delta002.json")
        cfg_bc = replace(cfg_fixed, device=device, eval_device="cpu", seed=0, eval_episodes=2)
        train_bc(
            cfg_bc,
            ROOT / "data/fixed100.npz",
            tmp_path / "bc",
            demos=5,
            steps=20,
            batch=32,
            frames=1,
            save_every=0,
        )
        assert (tmp_path / "bc/bc.pt").is_file()
        print("[ok] short BC training")

        for name, cfg_file in (
            ("anchored", "fixed_delta002.json"),
            ("balanced_sac", "balanced_sac_utd8.json"),
            ("rlpd_scratch", "rlpd_scratch_utd20.json"),
        ):
            cfg = TrainConfig.from_json(ROOT / "configs" / cfg_file)
            cfg = replace(
                cfg,
                device=device,
                eval_device="cpu",
                seed=2,
                total_steps=60,
                batch=32,
                utd=1,
                actor_every=1,
                warmup_episodes=1 if name != "rlpd_scratch" else 0,
                random_steps=20 if name == "rlpd_scratch" else 0,
                actor_start=0,
                log_every=30,
                save_every=30,
                eval_every=60,
                eval_episodes=2,
            )
            run_dir = tmp_path / name
            train(cfg, run_dir)
            saved = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
            assert saved["step"] >= 60 and (run_dir / "best.pt").is_file()
            print(f"[ok] short RL training ({name}): step={saved['step']}")

    print("All smoke checks passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List available experiment configs")

    smoke = commands.add_parser("smoke", help="Run fast end-to-end verification")
    smoke.add_argument("--device", default="cpu")

    collect = commands.add_parser("collect", help="Regenerate demonstration dataset")
    collect.add_argument("dataset", choices=("fixed100", "fingers300"))
    collect.add_argument("--output", type=Path, required=True)

    bc = commands.add_parser("bc", help="Train behavioral cloning policy")
    bc.add_argument("variant", choices=BC_RECIPES)
    bc.add_argument("--dataset", type=Path)
    bc.add_argument("--updates", type=int, default=20000)
    bc.add_argument("--device", default="auto")
    bc.add_argument("--output", type=Path, required=True)

    recipes = sorted(p.stem for p in (ROOT / "configs").glob("*.json"))

    train_cmd = commands.add_parser("train", help="Train RL policy and run held-out test")
    train_cmd.add_argument("recipe", choices=recipes)
    train_cmd.add_argument("--seed", type=int, default=2)
    train_cmd.add_argument("--bc-checkpoint", type=Path)
    train_cmd.add_argument("--steps", type=int, default=100000)
    train_cmd.add_argument("--resume", type=Path)
    train_cmd.add_argument("--device", default="auto")
    train_cmd.add_argument("--output", type=Path, required=True)

    eval_cmd = commands.add_parser("evaluate", help="Evaluate a BC or RL checkpoint")
    eval_cmd.add_argument("recipe", choices=recipes)
    eval_cmd.add_argument("--seed", type=int, default=2)
    eval_cmd.add_argument("--checkpoint", type=Path)
    eval_cmd.add_argument("--bc", action="store_true")
    eval_cmd.add_argument("--episodes", type=int, default=300)
    eval_cmd.add_argument("--first-seed", type=int, default=950000)
    eval_cmd.add_argument("--noise", type=float, default=0.0, help="Observation Gaussian noise std")
    eval_cmd.add_argument("--latency", type=int, default=0, help="Action delay in control steps")
    eval_cmd.add_argument("--friction", type=float, default=1.0, help="Nut and fingertip pad friction scale")
    eval_cmd.add_argument("--mass", type=float, default=1.0, help="Nut mass scale")
    eval_cmd.add_argument("--device", default="cpu")
    eval_cmd.add_argument("--output", type=Path, required=True)

    rec_cmd = commands.add_parser("record", help="Record MP4 rollout video for a policy")
    rec_cmd.add_argument("recipe", choices=recipes)
    rec_cmd.add_argument("--seed", type=int, default=2)
    rec_cmd.add_argument("--checkpoint", type=Path)
    rec_cmd.add_argument("--bc", action="store_true")
    rec_cmd.add_argument("--seeds", type=int, nargs="+", default=[950000, 950001])
    rec_cmd.add_argument("--camera", choices=("front", "side", "dual"), default="dual")
    rec_cmd.add_argument("--width", type=int, default=640)
    rec_cmd.add_argument("--height", type=int, default=480)
    rec_cmd.add_argument("--title", type=str, default=None)
    rec_cmd.add_argument("--device", default="cpu")
    rec_cmd.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.command == "list":
        print("\n".join(recipes))
        return
    if args.command == "smoke":
        run_smoke(args.device)
        return

    from adamu_local.learning.config import TrainConfig
    from adamu_local.learning.evaluation import evaluate_checkpoint

    if args.command == "collect":
        if args.output.exists():
            parser.error("Output path already exists")
        from adamu_local.learning.demonstrations import collect_demonstrations

        collect_demonstrations(args.dataset, args.output)
        return

    name = BC_RECIPES[args.variant][0] if args.command == "bc" else args.recipe
    cfg = TrainConfig.from_json(ROOT / "configs" / f"{name}.json")
    cfg = replace(cfg, device=args.device, eval_device="cpu")

    if args.command == "bc":
        if args.output.exists():
            parser.error("Output path already exists")
        from adamu_local.learning.imitation import train_bc

        cfg = replace(cfg, seed=0)
        train_bc(
            cfg,
            args.dataset or Path(cfg.demo_dataset),
            args.output,
            demos=cfg.demo_count,
            steps=args.updates,
            frames=BC_RECIPES[args.variant][1],
            save_every=2000,
        )
    elif args.command == "train":
        if args.output.exists():
            parser.error("Output path already exists")
        from adamu_local.learning.training import train

        cfg = replace(
            cfg,
            seed=args.seed,
            total_steps=args.steps,
            bc=str(args.bc_checkpoint.resolve()) if args.bc_checkpoint else cfg.bc,
        )
        train(cfg, args.output / "training", args.resume)
        evaluate_checkpoint(
            args.output / "training/best.pt",
            args.output / "test_best",
            cfg,
            "cpu",
            300,
            950000,
        )
    elif args.command == "evaluate":
        if args.output.exists():
            parser.error("Output path already exists")
        if args.bc and args.checkpoint:
            parser.error("Specify either --bc or --checkpoint, not both")
        checkpoint = args.checkpoint or (
            Path(cfg.bc)
            if args.bc
            else ROOT / "checkpoints/rl" / args.recipe / f"seed{args.seed}.pt"
        )
        if not checkpoint.is_file():
            parser.error(f"Checkpoint not found: {checkpoint}")
        result = evaluate_checkpoint(
            checkpoint,
            args.output,
            cfg,
            args.device,
            args.episodes,
            args.first_seed,
            obs_noise=args.noise,
            latency=args.latency,
            friction_scale=args.friction,
            mass_scale=args.mass,
        )
        print(
            f"Success {result['outcomes'].get('success', 0)}/{result['completed_episodes']} "
            f"({100 * result['success_rate']:.1f}%)"
        )
    elif args.command == "record":
        if args.bc and args.checkpoint:
            parser.error("Specify either --bc or --checkpoint, not both")
        checkpoint = args.checkpoint or (
            Path(cfg.bc)
            if args.bc
            else ROOT / "checkpoints/rl" / args.recipe / f"seed{args.seed}.pt"
        )
        if not checkpoint.is_file():
            parser.error(f"Checkpoint not found: {checkpoint}")
        from adamu_local.learning.video import record_checkpoint

        results = record_checkpoint(
            checkpoint,
            args.output,
            cfg,
            seeds=args.seeds,
            device=args.device,
            camera=args.camera,
            width=args.width,
            height=args.height,
            title=args.title,
        )
        for r in results:
            print(
                f"seed={r['seed']} outcome={r['outcome']} "
                f"steps={r['length']} dist={r['distance_mm']:.1f}mm"
            )
        print(f"Saved video: {args.output}")


if __name__ == "__main__":
    main()
