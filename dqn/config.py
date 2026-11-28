"""Configuration loading, validation and snapshotting.

The configuration is intentionally split into sections that mirror the
mathematical objects: environment, agent, exploration, training and evaluation.
Unknown keys are rejected so that a typo cannot silently change an experiment.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunConfig:
    name: str = "base"
    seed: int = 0
    device: str = "cpu"


@dataclass(frozen=True)
class EnvConfig:
    id: str = "CartPole-v1"


@dataclass(frozen=True)
class AgentConfig:
    gamma: float = 0.99
    lr: float = 1.0e-3
    batch_size: int = 64
    buffer_size: int = 50_000
    warmup_steps: int = 1_000
    target_update_interval: int = 500
    double_dqn: bool = True
    huber_delta: float = 1.0
    grad_clip_norm: float = 10.0
    hidden_dim: int = 128


@dataclass(frozen=True)
class ExplorationConfig:
    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_decay_steps: int = 10_000


@dataclass(frozen=True)
class TrainConfig:
    total_steps: int = 200_000
    eval_interval: int = 10_000
    eval_episodes: int = 20
    success_threshold: float = 475.0
    early_stop_patience: int = 3
    early_stop_min_steps: int = 20_000


@dataclass(frozen=True)
class EvalConfig:
    episodes: int = 100
    validation_seed_base: int = 10_000
    test_seed_base: int = 20_000


@dataclass(frozen=True)
class Config:
    run: RunConfig = field(default_factory=RunConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    exploration: ExplorationConfig = field(default_factory=ExplorationConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


_SECTION_TYPES: dict[str, type] = {
    "run": RunConfig,
    "env": EnvConfig,
    "agent": AgentConfig,
    "exploration": ExplorationConfig,
    "train": TrainConfig,
    "eval": EvalConfig,
}


def _build_section(name: str, data: dict[str, Any]) -> Any:
    cls = _SECTION_TYPES[name]
    allowed = {f.name for f in fields(cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"unknown key(s) in [{name}]: {sorted(unknown)}")
    return cls(**data)


def config_from_dict(data: dict[str, Any]) -> Config:
    """Build a Config from a TOML-like dictionary and validate it."""
    unknown = set(data) - set(_SECTION_TYPES)
    if unknown:
        raise ValueError(f"unknown section(s): {sorted(unknown)}")
    sections = {name: _build_section(name, data.get(name, {})) for name in _SECTION_TYPES}
    cfg = Config(**sections)
    validate_config(cfg)
    return cfg


def load_config(path: str | Path) -> Config:
    with Path(path).open("rb") as fh:
        return config_from_dict(tomllib.load(fh))


def validate_config(cfg: Config) -> None:
    """Reject values that would make the formulas meaningless."""
    if not (0.0 < cfg.agent.gamma < 1.0):
        raise ValueError("agent.gamma must be in (0, 1)")
    if cfg.agent.lr <= 0.0:
        raise ValueError("agent.lr must be positive")
    if cfg.agent.batch_size <= 0:
        raise ValueError("agent.batch_size must be positive")
    if cfg.agent.buffer_size < cfg.agent.batch_size:
        raise ValueError("agent.buffer_size must be >= agent.batch_size")
    if cfg.agent.warmup_steps < 0:
        raise ValueError("agent.warmup_steps must be non-negative")
    if cfg.agent.warmup_steps > cfg.train.total_steps:
        raise ValueError("agent.warmup_steps must be <= train.total_steps")
    if cfg.agent.target_update_interval <= 0:
        raise ValueError("agent.target_update_interval must be positive")
    if cfg.agent.huber_delta <= 0.0:
        raise ValueError("agent.huber_delta must be positive")
    if cfg.agent.grad_clip_norm <= 0.0:
        raise ValueError("agent.grad_clip_norm must be positive")
    if cfg.agent.hidden_dim <= 0:
        raise ValueError("agent.hidden_dim must be positive")
    if not (0.0 <= cfg.exploration.eps_end <= cfg.exploration.eps_start <= 1.0):
        raise ValueError("exploration must satisfy 0 <= eps_end <= eps_start <= 1")
    if cfg.exploration.eps_decay_steps <= 0:
        raise ValueError("exploration.eps_decay_steps must be positive")
    if cfg.train.total_steps <= 0:
        raise ValueError("train.total_steps must be positive")
    if cfg.train.eval_interval <= 0:
        raise ValueError("train.eval_interval must be positive")
    if cfg.train.eval_episodes <= 0:
        raise ValueError("train.eval_episodes must be positive")
    if not 0.0 <= cfg.train.success_threshold <= 500.0:
        raise ValueError("train.success_threshold must be in [0, 500]")
    if cfg.train.early_stop_patience < 0:
        raise ValueError("train.early_stop_patience must be non-negative")
    if cfg.train.early_stop_min_steps < 0:
        raise ValueError("train.early_stop_min_steps must be non-negative")
    if cfg.train.early_stop_min_steps > cfg.train.total_steps:
        raise ValueError("train.early_stop_min_steps must be <= train.total_steps")
    if cfg.eval.episodes <= 0:
        raise ValueError("eval.episodes must be positive")
    if cfg.eval.validation_seed_base < 0 or cfg.eval.test_seed_base < 0:
        raise ValueError("eval seed bases must be non-negative")
    if cfg.eval.test_seed_base <= cfg.eval.validation_seed_base:
        raise ValueError("eval.test_seed_base must be greater than validation_seed_base")
    if not (cfg.run.device == "cpu" or cfg.run.device.startswith("cuda")):
        raise ValueError("run.device must be 'cpu' or start with 'cuda'")
    if cfg.env.id != "CartPole-v1":
        raise ValueError("only CartPole-v1 is supported by CartPoleAdapter")


def with_overrides(cfg: Config, **overrides: Any) -> Config:
    """Return a validated copy with selected top-level fields replaced."""
    run_updates = {k: v for k, v in overrides.items() if k in {"name", "seed", "device"}}
    train_updates = {k: v for k, v in overrides.items() if k in {"total_steps", "eval_interval"}}
    unknown = set(overrides) - set(run_updates) - set(train_updates)
    if unknown:
        raise ValueError(f"unknown override(s): {sorted(unknown)}")
    new_cfg = replace(
        cfg,
        run=replace(cfg.run, **run_updates) if run_updates else cfg.run,
        train=replace(cfg.train, **train_updates) if train_updates else cfg.train,
    )
    validate_config(new_cfg)
    return new_cfg


def config_to_dict(cfg: Config) -> dict[str, Any]:
    return asdict(cfg)


def config_sha256(cfg: Config) -> str:
    payload = json.dumps(config_to_dict(cfg), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, int):
        return str(value)
    raise TypeError(f"unsupported TOML value: {value!r}")


def save_config(path: str | Path, cfg: Config) -> None:
    """Write a minimal TOML snapshot with stable section order."""
    lines: list[str] = []
    data = config_to_dict(cfg)
    for section, values in data.items():
        lines.append(f"[{section}]")
        for key, value in values.items():
            lines.append(f"{key} = {_toml_value(value)}")
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")
