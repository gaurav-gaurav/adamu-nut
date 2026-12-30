"""Offscreen MuJoCo rollout video recorder (H.264 MP4 via ffmpeg)."""

import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .config import TrainConfig
from .evaluation import load_actor, make_environment
from .models import ActorRunner
from .runtime import resolve_device
from .simulation.nut_env import CONTROL_HZ


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _annotate(
    frame: np.ndarray,
    title: str,
    subtitle: str,
    status: str | None = None,
) -> np.ndarray:
    """Add a compact dark status bar at the top of the rendered frame."""
    bar_h = 38
    h, w, _ = frame.shape
    canvas = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    canvas[:bar_h] = (20, 24, 30)
    canvas[bar_h:] = frame
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    font = _load_font(16)
    draw.text((12, 10), f"{title}   |   {subtitle}", fill=(240, 244, 248), font=font)
    if status:
        color = (72, 209, 128) if status == "SUCCESS" else (240, 108, 92)
        bbox = draw.textbbox((0, 0), status, font=font)
        tw = bbox[2] - bbox[0]
        draw.text((w - tw - 14, 10), status, fill=color, font=font)
    return np.asarray(image, dtype=np.uint8)


@torch.inference_mode()
def record_checkpoint(
    checkpoint_path: Path,
    output: Path,
    config: TrainConfig,
    seeds: list[int],
    device: str = "cpu",
    camera: str = "dual",
    width: int = 640,
    height: int = 480,
    title: str | None = None,
    hold_end_frames: int = 18,
) -> list[dict]:
    """Render deterministic rollouts for one or more task seeds into an MP4 video."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required on PATH to encode MP4 videos")
    if camera not in ("front", "side", "dual"):
        raise ValueError("camera must be 'front', 'side', or 'dual'")

    config.validate(require_bc=False)
    actor, _ = load_actor(checkpoint_path, config)
    env = make_environment(config)
    policy = ActorRunner(
        actor.to(resolve_device(device)).eval(),
        act_dim=env.action_space.shape[0],
        state_dim=env.observation_space["observation"].shape[0],
    )
    label = title or checkpoint_path.stem
    out_w = width * 2 if camera == "dual" else width
    out_h = height + 38
    output.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        str(CONTROL_HZ),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    renderer = mujoco.Renderer(env.m, height=height, width=width)
    results = []

    def render_frame() -> np.ndarray:
        if camera == "dual":
            renderer.update_scene(env.d, camera="front")
            left = renderer.render().copy()
            renderer.update_scene(env.d, camera="side")
            right = renderer.render().copy()
            return np.concatenate([left, right], axis=1)
        renderer.update_scene(env.d, camera=camera)
        return renderer.render().copy()

    try:
        for idx, seed in enumerate(seeds, start=1):
            obs, _ = env.reset(seed=seed)
            policy.reset()
            done = False
            info = {"is_success": False, "termination_reason": None, "distance": 0.0}
            sub = f"Ep {idx}/{len(seeds)} (seed {seed})  step 0"
            proc.stdin.write(_annotate(render_frame(), label, sub).tobytes())
            while not done:
                obs, _, terminated, truncated, info = env.step(policy(obs))
                done = terminated or truncated
                reason = info["termination_reason"] or "time_limit"
                status = (
                    "SUCCESS"
                    if done and info["is_success"]
                    else reason.upper().replace("_", " ")
                    if done
                    else None
                )
                sub = (
                    f"Ep {idx}/{len(seeds)} (seed {seed})  "
                    f"step {env.steps:03d}  dist {1000.0 * info['distance']:4.1f} mm"
                )
                frame = _annotate(render_frame(), label, sub, status=status)
                proc.stdin.write(frame.tobytes())
            for _ in range(hold_end_frames):
                proc.stdin.write(frame.tobytes())
            results.append(
                {
                    "seed": seed,
                    "success": bool(info["is_success"]),
                    "outcome": info["termination_reason"] or "time_limit",
                    "length": env.steps,
                    "distance_mm": round(1000.0 * float(info["distance"]), 2),
                }
            )
    finally:
        renderer.close()
        env.close()
        if proc.stdin:
            proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        code = proc.wait()
        if code != 0:
            raise RuntimeError(f"ffmpeg exited with status {code}: {stderr[-400:]}")
    return results
