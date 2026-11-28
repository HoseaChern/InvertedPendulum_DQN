import csv
from pathlib import Path

from dqn.evaluation.compare import load_curve, plot_curves


def _write_eval(root: Path, seed: int, values: list[tuple[int, str, float]]) -> None:
    path = root / f"seed{seed}" / "eval.csv"
    path.parent.mkdir(parents=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["step", "split", "episode", "seed", "return", "length", "reason"])
        for step, split, value in values:
            writer.writerow([step, split, 0, 10000, value, int(value), "time_limit"])


def test_load_curve_ignores_test_rows(tmp_path: Path) -> None:
    _write_eval(tmp_path, 0, [(10, "validation", 100.0), (20, "validation", 200.0)])
    _write_eval(tmp_path, 1, [(10, "validation", 300.0), (20, "validation", 400.0)])
    _write_eval(tmp_path, 2, [(20, "test", 500.0)])

    steps, means = load_curve(tmp_path)
    assert steps == [10, 20]
    assert means == [200.0, 300.0]


def test_load_curve_carries_forward_stopped_seed(tmp_path: Path) -> None:
    _write_eval(tmp_path, 0, [(10, "validation", 100.0)])
    _write_eval(tmp_path, 1, [(10, "validation", 100.0), (20, "validation", 200.0)])

    steps, means = load_curve(tmp_path)
    assert steps == [10, 20]
    assert means == [100.0, 150.0]


def test_plot_curves_writes_file(tmp_path: Path) -> None:
    _write_eval(tmp_path / "a", 0, [(10, "validation", 100.0)])
    output = tmp_path / "curves.png"
    plot_curves([tmp_path / "a"], ["A"], output)
    assert output.exists()
    assert output.stat().st_size > 0
