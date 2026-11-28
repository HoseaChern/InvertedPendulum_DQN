"""配置加载、校验与快照.

配置按数学对象分组: 环境、智能体、探索、训练与评估. 未知键直接报错, 避免
拼写错误静默改变实验. 配置文件使用 YAML, 便于阅读与手写.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import yaml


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
    checkpoint_interval: int = 0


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
        raise ValueError(f"{name} 节存在未知键: {sorted(unknown)}")
    return cls(**data)


def config_from_dict(data: dict[str, Any]) -> Config:
    """由 YAML 字典构造并校验 Config."""
    unknown = set(data) - set(_SECTION_TYPES)
    if unknown:
        raise ValueError(f"存在未知配置节: {sorted(unknown)}")
    sections = {name: _build_section(name, data.get(name, {})) for name in _SECTION_TYPES}
    cfg = Config(**sections)
    validate_config(cfg)
    return cfg


def load_config(path: str | Path) -> Config:
    with Path(path).open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path} 的根节点必须是映射")
    return config_from_dict(data)


def validate_config(cfg: Config) -> None:
    """拒绝会让公式失去意义的取值."""
    if not (0.0 < cfg.agent.gamma < 1.0):
        raise ValueError("agent.gamma 必须在 (0, 1) 内")
    if cfg.agent.lr <= 0.0:
        raise ValueError("agent.lr 必须为正")
    if cfg.agent.batch_size <= 0:
        raise ValueError("agent.batch_size 必须为正")
    if cfg.agent.buffer_size < cfg.agent.batch_size:
        raise ValueError("agent.buffer_size 必须不小于 agent.batch_size")
    if cfg.agent.warmup_steps < 0:
        raise ValueError("agent.warmup_steps 必须非负")
    if cfg.agent.warmup_steps > cfg.train.total_steps:
        raise ValueError("agent.warmup_steps 必须不大于 train.total_steps")
    if cfg.agent.target_update_interval <= 0:
        raise ValueError("agent.target_update_interval 必须为正")
    if cfg.agent.huber_delta <= 0.0:
        raise ValueError("agent.huber_delta 必须为正")
    if cfg.agent.grad_clip_norm <= 0.0:
        raise ValueError("agent.grad_clip_norm 必须为正")
    if cfg.agent.hidden_dim <= 0:
        raise ValueError("agent.hidden_dim 必须为正")
    if not (0.0 <= cfg.exploration.eps_end <= cfg.exploration.eps_start <= 1.0):
        raise ValueError("探索参数必须满足 0 <= eps_end <= eps_start <= 1")
    if cfg.exploration.eps_decay_steps <= 0:
        raise ValueError("exploration.eps_decay_steps 必须为正")
    if cfg.train.total_steps <= 0:
        raise ValueError("train.total_steps 必须为正")
    if cfg.train.eval_interval <= 0:
        raise ValueError("train.eval_interval 必须为正")
    if cfg.train.eval_episodes <= 0:
        raise ValueError("train.eval_episodes 必须为正")
    if not 0.0 <= cfg.train.success_threshold <= 500.0:
        raise ValueError("train.success_threshold 必须在 [0, 500] 内")
    if cfg.train.early_stop_patience < 0:
        raise ValueError("train.early_stop_patience 必须非负")
    if cfg.train.early_stop_min_steps < 0:
        raise ValueError("train.early_stop_min_steps 必须非负")
    if cfg.train.early_stop_min_steps > cfg.train.total_steps:
        raise ValueError("train.early_stop_min_steps 必须不大于 train.total_steps")
    if cfg.train.checkpoint_interval < 0:
        raise ValueError("train.checkpoint_interval 必须非负")
    if cfg.eval.episodes <= 0:
        raise ValueError("eval.episodes 必须为正")
    if cfg.eval.validation_seed_base < 0 or cfg.eval.test_seed_base < 0:
        raise ValueError("评估种子基址必须非负")
    if cfg.eval.test_seed_base <= cfg.eval.validation_seed_base:
        raise ValueError("eval.test_seed_base 必须大于 validation_seed_base")
    if not (cfg.run.device == "cpu" or cfg.run.device.startswith("cuda")):
        raise ValueError("run.device 必须是 cpu 或以 cuda 开头")
    if cfg.env.id != "CartPole-v1":
        raise ValueError("当前 CartPoleAdapter 只支持 CartPole-v1")


def with_overrides(cfg: Config, **overrides: Any) -> Config:
    """返回替换指定字段后的已校验副本."""
    run_updates = {k: v for k, v in overrides.items() if k in {"name", "seed", "device"}}
    train_updates = {k: v for k, v in overrides.items() if k in {"total_steps", "eval_interval"}}
    unknown = set(overrides) - set(run_updates) - set(train_updates)
    if unknown:
        raise ValueError(f"存在未知覆盖项: {sorted(unknown)}")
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


def save_config(path: str | Path, cfg: Config) -> None:
    """写入 YAML 快照, 保持配置节顺序."""
    text = yaml.safe_dump(
        config_to_dict(cfg),
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )
    Path(path).write_text(text, encoding="utf-8")
