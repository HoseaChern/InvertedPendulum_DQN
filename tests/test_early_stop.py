import json
from pathlib import Path

from dqn.config import config_from_dict
from dqn.training.train import train


def test_early_stop_uses_validation_and_writes_best_test(tmp_path: Path) -> None:
    cfg = config_from_dict(
        {
            "run": {"name": "early", "seed": 0, "device": "cpu"},
            "agent": {
                "batch_size": 8,
                "buffer_size": 100,
                "warmup_steps": 5,
                "target_update_interval": 10,
                "hidden_dim": 8,
            },
            "exploration": {"eps_decay_steps": 10},
            "train": {
                "total_steps": 200,
                "eval_interval": 10,
                "eval_episodes": 1,
                "success_threshold": 0.0,
                "early_stop_patience": 1,
                "early_stop_min_steps": 10,
            },
            "eval": {"episodes": 1, "validation_seed_base": 10000, "test_seed_base": 20000},
        }
    )
    run_dir = train(cfg, output_root=tmp_path)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["stopped_early"] is True
    assert summary["total_steps"] == 10
    assert summary["planned_steps"] == 200
    assert "best_test" in summary
    assert (run_dir / "eval_best.json").exists()
