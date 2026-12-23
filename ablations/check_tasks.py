"""Prove that the reworded tasks in ``tasks/`` select the same patients and labels as MEDS-DEV's originals.

    <curiosity>/.venv/bin/python check_tasks.py --meds MEDS_DIR --tasks MEDS_DEV/tasks --predicates FILE

Prints counts only, and fails if any label differs or ETHOS's check still refuses a task.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

OURS = Path(__file__).parent / "tasks"


def main() -> None:
    from aces.config import TaskExtractorConfig
    from aces_relaxations import extract, normalize

    parser = argparse.ArgumentParser()
    for name in ("--meds", "--tasks", "--predicates"):
        parser.add_argument(name, type=Path, required=True)
    a = parser.parse_args()
    frame = (
        pl.read_parquet(a.meds / "data" / "**/*.parquet", columns=["subject_id", "time", "code", "numeric_value"])
        .with_columns(pl.col("time").cast(pl.Datetime("us")), pl.col("numeric_value").cast(pl.Float32))
        .sort("subject_id", "time", nulls_last=False)
    )
    key = ["subject_id", "prediction_time"]
    for path in sorted(OURS.rglob("*.yaml")):
        name = path.relative_to(OURS)
        original, ours = (TaskExtractorConfig.load(root / name, a.predicates) for root in (a.tasks, OURS))
        normalize(ours)  # what ETHOS's scoring requires; raises otherwise
        before, after = (extract(t, frame).select(*key, "boolean_value").sort(key) for t in (original, ours))
        if not before.equals(after):
            raise SystemExit(f"{name}: labels differ")
        print(f"{name}: {after.height} labels, {int(after['boolean_value'].sum())} positive, identical")


if __name__ == "__main__":
    main()
