"""Aggregate multiple seed runs into a CSV table and a JSON summary.

This is the only place where cross-seed statistics are computed; per-run
numbers stay in each ``summary.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, pstdev

FIELDS = [
    "seed",
    "checkpoint",
    "total_steps",
    "stopped_early",
    "mean",
    "std",
    "median",
    "min",
    "max",
    "full_horizon_rate",
    "success_rate",
    "angle",
    "position",
    "angle_and_position",
    "time_limit",
    "truncated_count",
]


def _row(seed: int, summary: dict, checkpoint: str, stats: dict) -> dict[str, object]:
    counts = stats.get("termination_counts", {})
    return {
        "seed": seed,
        "checkpoint": checkpoint,
        "total_steps": summary.get("total_steps"),
        "stopped_early": summary.get("stopped_early"),
        "mean": stats["mean"],
        "std": stats["std"],
        "median": stats["median"],
        "min": stats["minimum"],
        "max": stats["maximum"],
        "full_horizon_rate": stats["full_horizon_rate"],
        "success_rate": stats["success_rate"],
        "angle": counts.get("angle", 0),
        "position": counts.get("position", 0),
        "angle_and_position": counts.get("angle_and_position", 0),
        "time_limit": counts.get("time_limit", 0),
        "truncated_count": stats.get("truncated_count", 0),
    }


def collect(runs_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for summary_path in sorted(runs_dir.glob("seed*/summary.json")):
        seed = int(summary_path.parent.name.removeprefix("seed"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if "best_test" not in summary:
            raise ValueError(f"{summary_path} lacks best_test; rerun training with the current code")
        rows.append(_row(seed, summary, "best", summary["best_test"]))
        rows.append(_row(seed, summary, "last", summary["final_eval"]))
    if not rows:
        raise FileNotFoundError(f"no seed*/summary.json under {runs_dir}")
    return rows


def aggregate(rows: list[dict[str, object]], checkpoint: str) -> dict[str, float]:
    selected = [row for row in rows if row["checkpoint"] == checkpoint]
    means = [float(row["mean"]) for row in selected]
    full = [float(row["full_horizon_rate"]) for row in selected]
    success = [float(row["success_rate"]) for row in selected]
    return {
        "n": len(selected),
        "mean": mean(means),
        "std": pstdev(means) if len(means) > 1 else 0.0,
        "min": min(means),
        "max": max(means),
        "full_horizon_rate": mean(full),
        "success_rate": mean(success),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Aggregate seed runs.")
    parser.add_argument("--runs", type=Path, required=True, help="directory containing seed*/")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    rows = collect(args.runs)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "best": aggregate(rows, "best"),
        "last": aggregate(rows, "last"),
        "seeds": sorted({int(row["seed"]) for row in rows}),
    }
    (args.output / "aggregate.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
