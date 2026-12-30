"""Device selection, durable output, and checkpoint runtime utilities."""

import csv
import hashlib
import json
import os
from pathlib import Path

import torch


def resolve_device(requested: str) -> torch.device:
    """Resolve auto explicitly and reject unavailable requested CUDA devices."""
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Supported devices are cpu, cuda, cuda:N, and auto")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable. Select --device cpu explicitly."
            )
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index is unavailable: {device.index}")
    return device


def file_digest(path: str | Path) -> str:
    """Identify local assets without loading the whole file into memory."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: dict) -> None:
    """Atomically replace one metadata file."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def save_checkpoint(path: Path, value: dict) -> None:
    """Atomically save a checkpoint, keeping the previous complete file intact."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def rng_state(device: torch.device) -> dict:
    """Capture the CPU RNG and CUDA generators used by a CUDA training run."""
    return {
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
    }


def restore_rng(checkpoint: dict, device: torch.device) -> None:
    """Restore available RNG state when loading trusted local checkpoints."""
    if "torch_rng" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
    states = checkpoint.get("cuda_rng", [])
    if device.type == "cuda" and states:
        for index, state in enumerate(states[: torch.cuda.device_count()]):
            torch.cuda.set_rng_state(state.cpu(), index)


class CsvLog:
    """Flush one row at a time and validate schemas when resuming."""

    def __init__(self, path: Path, fields: list[str]) -> None:
        exists = path.exists()
        if exists:
            with path.open(newline="") as stream:
                if next(csv.reader(stream), None) != fields:
                    raise ValueError(f"Existing CSV schema differs: {path}")
        self.file = path.open("a", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=fields)
        if not exists:
            self.writer.writeheader()
            self.file.flush()

    def write(self, **row: object) -> None:
        self.writer.writerow(
            {k: f"{v:.5g}" if isinstance(v, float) else v for k, v in row.items()}
        )
        self.file.flush()

    def close(self) -> None:
        """Release the file descriptor."""
        self.file.close()
