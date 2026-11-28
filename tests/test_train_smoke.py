from pathlib import Path

from dqn.config import config_from_dict
from dqn.evaluation.evaluate import evaluate_run
from dqn.training.train import train


def test_smoke_training_and_checkpoint(tmp_path: Path) -> None:
    cfg = config_from_dict(
        {
            "run": {"name": "smoke", "seed": 0, "device": "cpu"},
            "agent": {
                "batch_size": 8,
                "buffer_size": 200,
                "warmup_steps": 10,
                "target_update_interval": 20,
                "hidden_dim": 16,
            },
            "exploration": {"eps_decay_steps": 50},
            "train": {
                "total_steps": 120,
                "eval_interval": 60,
                "eval_episodes": 2,
                "early_stop_min_steps": 0,
                "early_stop_patience": 0,
            },
            "eval": {"episodes": 3, "validation_seed_base": 10000, "test_seed_base": 20000},
        }
    )
    run_dir = train(cfg, output_root=tmp_path)

    for name in [
        "config.yaml",
        "metadata.json",
        "train.csv",
        "eval.csv",
        "last.pt",
        "best.pt",
        "summary.json",
    ]:
        assert (run_dir / name).exists(), name

    assert (run_dir / "train.csv").read_text(encoding="utf-8").count("\n") > 1

    result, payload = evaluate_run(run_dir, episodes=2)
    assert result.stats.episodes == 2
    assert payload["checkpoint"] == "best.pt"
    assert payload["stats"]["episodes"] == 2
