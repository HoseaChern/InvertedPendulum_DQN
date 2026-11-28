from pathlib import Path

import pytest

from dqn.config import (
    config_from_dict,
    config_sha256,
    load_config,
    save_config,
    with_overrides,
)


def test_base_config_loads() -> None:
    cfg = load_config(Path("configs/base.toml"))
    assert cfg.run.name == "base"
    assert cfg.agent.double_dqn is True
    assert cfg.env.id == "CartPole-v1"


def test_unknown_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown key"):
        config_from_dict({"agent": {"lr": 1e-3, "typo": 1}})


def test_buffer_smaller_than_batch_is_rejected() -> None:
    with pytest.raises(ValueError, match="buffer_size"):
        config_from_dict({"agent": {"buffer_size": 8, "batch_size": 64}})


def test_negative_learning_rate_is_rejected() -> None:
    with pytest.raises(ValueError, match="lr"):
        config_from_dict({"agent": {"lr": -1.0}})


def test_exploration_order_is_rejected() -> None:
    with pytest.raises(ValueError, match="eps_end"):
        config_from_dict({"exploration": {"eps_start": 0.1, "eps_end": 0.5}})


def test_test_seed_base_must_be_greater_than_validation() -> None:
    with pytest.raises(ValueError, match="test_seed_base"):
        config_from_dict({"eval": {"validation_seed_base": 10000, "test_seed_base": 10000}})


def test_save_reload_roundtrip(tmp_path: Path) -> None:
    cfg = load_config(Path("configs/base.toml"))
    path = tmp_path / "config.toml"
    save_config(path, cfg)
    reloaded = load_config(path)
    assert reloaded == cfg
    assert config_sha256(reloaded) == config_sha256(cfg)


def test_overrides_are_validated() -> None:
    cfg = load_config(Path("configs/base.toml"))
    updated = with_overrides(cfg, seed=3, total_steps=30000)
    assert updated.run.seed == 3
    assert updated.train.total_steps == 30000
    with pytest.raises(ValueError, match="warmup_steps"):
        with_overrides(cfg, total_steps=10)
