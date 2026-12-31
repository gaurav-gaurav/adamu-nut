# ADAM-U Nut Pick-and-Place: BC-Anchored Off-Policy RL

Code, demonstration datasets, configs, checkpoints, and rollout videos for reproducing BC-anchored off-policy RL on the fixed-base ADAM-U MuJoCo nut pick-and-place task (25 Hz, 10 mm placement tolerance, 15 deg tilt limit, 10-step hold after lifting).

## Summary of Results

All RL runs use 100k environment steps, 3 seeds (`2`, `3`, `4`), validation checkpoint selection every 5k steps (100 resets, seeds `500000..500099`), and final held-out evaluation on 300 unseen resets (seeds `950000..950299`).

### Main Policies (BC vs BC-Anchored RL, UTD 8, `delta = 0.02`, `step_cost = 0.005`)

| Policy interface | Action dim | Obs dim | Demos | BC test | RL test (mean ± std) | Config |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| Fixed pinch (`ee_delta`, current) | 5 | 23 | 100 | 24.3% | **90.3 ± 0.9%** | `fixed_delta002` |
| Fingers + tracking (`ee_delta_fingers`, tracking) | 16 | 27 | 300 | 21.3% | **73.3 ± 5.8%** | `fingers_tracking_delta002` |
| Fingers + history (`ee_delta_fingers`, 2-frame) | 16 | 46 | 300 | 5.0% | **28.2 ± 2.8%** | `fingers_two_states_delta002` |

### Ablations & Baselines (300 Held-Out Test Resets, Seeds 2–4)

| Experiment | Config | Held-out test (mean ± std) |
| --- | --- | :---: |
| Fixed pinch, `delta = 0.01`, `step_cost = 0.005` | `fixed_delta001` | 77.1 ± 1.3% |
| Fixed pinch, `delta = 0.02`, `step_cost = 0` | `fixed_sparse` | 87.2 ± 4.6% |
| Fixed pinch, `delta = 0.01`, `step_cost = 0` | `fixed_delta001_no_step_cost` | 74.9 ± 1.2% |
| Fixed pinch, 50 demos (`fixed50.pt`, BC 16.7%) | `fixed_demo50` | 66.9 ± 2.1% |
| Fixed pinch, 25 demos (`fixed25.pt`, BC 7.7%) | `fixed_demo25` | 34.6 ± 9.0% |
| Fixed pinch, UTD 4 (`delta = 0.02`) | `fixed_delta002_utd4` | 91.0 ± 2.2% |
| Fingers + tracking, `delta = 0.01`, `step_cost = 0.005` | `fingers_tracking_delta001` | 63.8 ± 2.4% |
| Fingers + tracking, `delta = 0.02`, `step_cost = 0` | `fingers_tracking_delta002_no_step_cost` | 70.1 ± 5.2% |
| Fingers + tracking, `delta = 0.01`, `step_cost = 0` | `fingers_tracking_delta001_no_step_cost` | 63.3 ± 4.2% |
| Fingers + tracking, UTD 4 (`delta = 0.02`) | `fingers_tracking_delta002_utd4` | 73.2 ± 6.3% |
| Fingers + history, `delta = 0.01`, `step_cost = 0.005` | `fingers_two_states_delta001` | 39.0 ± 12.5% |
| Fingers + history, `delta = 0.02`, `step_cost = 0` | `fingers_two_states_delta002_no_step_cost` | 31.3 ± 4.4% |
| Fingers + history, `delta = 0.01`, `step_cost = 0` | `fingers_two_states_delta001_no_step_cost` | 44.1 ± 18.1% |
| Fingers + history, UTD 4 (`delta = 0.02`) | `fingers_two_states_delta002_utd4` | 34.2 ± 25.4% |
| BC-init Balanced SAC (UTD 8, 50/50 demos, auto-entropy) | `balanced_sac_utd8` | 37.2 ± 22.3% |
| BC-init RLPD-ratio SAC (UTD 20, 50/50 demos, auto-entropy) | `rlpd_bc_utd20` | 24.3 ± 0.0% |
| Matched RLPD from scratch (UTD 20, random init, 50/50 demos) | `rlpd_scratch_utd20` | 0.0 ± 0.0% |

## Setup

Python 3.12 with PyTorch (CPU or CUDA), MuJoCo, Gymnasium, NumPy, and Pillow. Video recording additionally requires `ffmpeg` on `PATH` and headless EGL (`MUJOCO_GL=egl`, set by default) or OSMesa (`MUJOCO_GL=osmesa`).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.11.0
pip install -r requirements.txt
```

Run the fast smoke test to verify datasets, checkpoints, rollouts, and short BC/RL training:

```bash
python -B reproduce.py smoke
```

## Evaluating Included Checkpoints

List all available configs:

```bash
python -B reproduce.py list
```

Evaluate any included BC or RL checkpoint on the 300 held-out test resets (`950000..950299`):

```bash
# BC evaluation
python -B reproduce.py evaluate fixed_delta002 --bc --output runs/eval_fixed_bc
python -B reproduce.py evaluate fingers_tracking_delta002 --bc --output runs/eval_tracking_bc
python -B reproduce.py evaluate fingers_two_states_delta002 --bc --output runs/eval_history_bc

# RL evaluation (seeds 2, 3, 4)
for s in 2 3 4; do
  python -B reproduce.py evaluate fixed_delta002 --seed "$s" --output "runs/eval_fixed_s${s}"
done

# SAC / RLPD baseline evaluation
python -B reproduce.py evaluate balanced_sac_utd8 --seed 2 --output runs/eval_balanced_sac_s2
```

### Robustness Perturbations

`evaluate` supports observation noise (`--noise`), action delay (`--latency`), contact friction scaling (`--friction`), and nut mass scaling (`--mass`):

```bash
python -B reproduce.py evaluate fixed_delta002 --seed 2 --noise 0.002 --output runs/eval_noise_2mm
python -B reproduce.py evaluate fixed_delta002 --seed 2 --latency 1 --output runs/eval_latency_1
python -B reproduce.py evaluate fixed_delta002 --seed 2 --friction 0.7 --output runs/eval_friction_07
python -B reproduce.py evaluate fixed_delta002 --seed 2 --mass 2.0 --output runs/eval_mass_2x
```

## Recording Rollout Videos

Pre-recorded dual-camera (`front` + `side`) videos for each policy interface (BC and RL) are in `videos/`. To record new rollouts for any checkpoint:

```bash
python -B reproduce.py record fixed_delta002 --seed 2 --seeds 950000 950001 \
  --camera dual --title "Fixed Pinch - Anchored RL (Seed 2)" \
  --output runs/fixed_rl.mp4

python -B reproduce.py record fixed_delta002 --bc --seeds 950000 950001 \
  --camera dual --title "Fixed Pinch - BC (100 demos)" \
  --output runs/fixed_bc.mp4
```

## Reproducing From Scratch

### 1. Demonstration Data

The BC training datasets are included under `data/` (`fixed100.npz`, `fingers300.npz`, and task seeds `tasks.json`). To regenerate them deterministically from the scripted expert and verify exact array equality:

```bash
python -B reproduce.py collect fixed100 --output runs/data/fixed100.npz
python -B reproduce.py collect fingers300 --output runs/data/fingers300.npz
```

### 2. Behavioral Cloning

```bash
python -B reproduce.py bc fixed100 --device cpu --output runs/bc/fixed100
python -B reproduce.py bc fixed50 --device cpu --output runs/bc/fixed50
python -B reproduce.py bc fixed25 --device cpu --output runs/bc/fixed25
python -B reproduce.py bc fingers_tracking --device cpu --output runs/bc/fingers_tracking
python -B reproduce.py bc fingers_two_states --device cpu --output runs/bc/fingers_two_states
```

### 3. RL Fine-Tuning & Baselines

Each `train` call runs 100k environment steps, logs `train.csv`, `episodes.csv`, and `eval.csv` under `<output>/training/`, saves `best.pt` and `last.pt`, and evaluates `best.pt` on the 300 held-out test resets under `<output>/test_best/`.

```bash
# Main BC-anchored RL policies (3 seeds each)
for recipe in fixed_delta002 fingers_tracking_delta002 fingers_two_states_delta002; do
  for s in 2 3 4; do
    python -B reproduce.py train "$recipe" --seed "$s" --device cpu \
      --output "runs/rl/${recipe}/seed${s}"
  done
done

# Auto-entropy SAC / RLPD baselines
for recipe in balanced_sac_utd8 rlpd_bc_utd20 rlpd_scratch_utd20; do
  for s in 2 3 4; do
    python -B reproduce.py train "$recipe" --seed "$s" --device cpu \
      --output "runs/rl/${recipe}/seed${s}"
  done
done
```

Pass `--device cuda` (or omit `--device` to use `auto`) on a GPU machine for faster training. Pass `--bc-checkpoint <path>` to train from a freshly trained BC checkpoint, or `--resume <run>/training/last.pt` to resume an interrupted run.

## Repository Layout

```text
.
├── reproduce.py                  # Main CLI (list, smoke, collect, bc, train, evaluate, record)
├── adamu_local/learning/
│   ├── config.py                 # Experiment config dataclass and validation
│   ├── models.py                 # TanhGaussianActor, ActorRunner, EnsembleCritic
│   ├── agent.py                  # BC-anchored actor/critic updates (AnchoredAgent)
│   ├── sac.py                    # Balanced-replay auto-entropy SAC / RLPD baseline
│   ├── replay.py                 # Episode-contiguous replay buffer
│   ├── imitation.py              # Behavioral cloning trainer
│   ├── training.py               # RL training loop, logging, checkpointing
│   ├── evaluation.py             # Deterministic & perturbed policy evaluation
│   ├── demonstrations.py         # Expert demonstration collection
│   ├── video.py                  # Offscreen MuJoCo MP4 video recorder
│   ├── runtime.py                # Device, atomic save, CSV/JSON utilities
│   └── simulation/               # MuJoCo scene builder, gym env, scripted expert
├── assets/                       # Unmodified PNDbotics ADAM-U MJCF/meshes, nut.stl, grasp_pose.json
├── configs/                      # 20 JSON configs covering all reported experiments
├── data/                         # BC demonstration datasets (fixed100.npz, fingers300.npz, tasks.json)
├── checkpoints/
│   ├── bc/                       # 5 BC checkpoints
│   └── rl/                       # 57 best checkpoints (19 configs × seeds 2–4; rlpd_scratch_utd20 is 0% and trainable via CLI)
├── docs/                         # Technical report (PDF) and interactive HTML codebase guide
└── videos/                       # Dual-view MP4 rollouts for each policy interface (BC and RL)
```

See `NOTICE.md` and `assets/PNDbotics-LICENSE` for asset attribution. The code is released under the MIT license in `LICENSE`.
