import json
from pathlib import Path

from dqn.evaluation.report import aggregate, collect


def _stats(mean_value: float) -> dict:
    return {
        "episodes": 100,
        "mean": mean_value,
        "std": 0.0,
        "median": mean_value,
        "minimum": mean_value,
        "maximum": mean_value,
        "full_horizon_rate": 1.0,
        "success_rate": 1.0,
        "termination_counts": {
            "angle": 0,
            "position": 0,
            "angle_and_position": 0,
            "time_limit": 100,
            "none": 0,
        },
        "truncated_count": 100,
    }


def _write_seed(root: Path, seed: int, best: float, last: float) -> None:
    seed_dir = root / f"seed{seed}"
    seed_dir.mkdir(parents=True)
    summary = {
        "best_test": _stats(best),
        "final_eval": _stats(last),
        "total_steps": 80000,
        "planned_steps": 200000,
        "stopped_early": True,
    }
    (seed_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def test_collect_and_aggregate(tmp_path: Path) -> None:
    _write_seed(tmp_path, 0, 500.0, 400.0)
    _write_seed(tmp_path, 1, 500.0, 300.0)

    rows = collect(tmp_path)
    assert len(rows) == 4
    best = aggregate(rows, "best")
    last = aggregate(rows, "last")
    assert best["n"] == 2
    assert best["mean"] == 500.0
    assert last["mean"] == 350.0
    assert best["success_rate"] == 1.0
