"""Runtime helpers shared by training, evaluation and plotting."""

from __future__ import annotations

import json
import platform
import random
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import gymnasium
import numpy as np
import torch

from dqn.config import Config, config_sha256


def set_global_seeds(seed: int) -> np.random.Generator:
    """Seed Python, NumPy and torch; return an independent Generator for the agent."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return np.random.default_rng(seed)


def resolve_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False")
    return device


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    Path(path).write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def _git(*args: str) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip()


def git_metadata() -> dict[str, str | bool]:
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "git_commit": commit,
        "git_dirty": bool(status) if status != "unknown" else "unknown",
    }


def collect_metadata(
    cfg: Config,
    *,
    command: str,
    started_at: datetime,
    finished_at: datetime | None = None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "gymnasium": gymnasium.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "device": cfg.run.device,
        "torch_threads": torch.get_num_threads(),
        "started_at": started_at.isoformat(),
        "command": command,
        "config_sha256": config_sha256(cfg),
    }
    metadata.update(git_metadata())
    if finished_at is not None:
        metadata["finished_at"] = finished_at.isoformat()
        metadata["duration_s"] = (finished_at - started_at).total_seconds()
    return metadata


def utc_now() -> datetime:
    return datetime.now(UTC)


def command_line() -> str:
    return " ".join([sys.executable, *sys.argv])
