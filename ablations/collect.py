"""One table of task scores for the three models, from the predictions that ``plan.py evaluate`` wrote.

    python collect.py --out RUNS --labels LABEL_ROOT [--split tuning] [--resamples 1000] [--csv FILE]

``LABEL_ROOT/<task path without .yaml>/<split>/*.parquet`` holds the labels of each task. Per task, model, arm,
budget and learning rate: the AUROC averaged over seeds, and the difference from that model's own baseline at the
same budget and learning rate. Every run of a task is scored on the rows that all of its runs predicted, so models
and arms are compared on the same patients; ``rows`` and ``left out`` say how many. Intervals (95%) resample
patients. The printed numbers are aggregates: no patient, time or prediction is shown.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

KEYS = ["subject_id", "prediction_time"]
SCORE = "predicted_boolean_probability"


def auroc(score: np.ndarray, label: np.ndarray, weight: np.ndarray) -> float:
    """Weighted AUROC; ties count half (20 trajectories give at most 21 different scores)."""
    _, at = np.unique(score, return_inverse=True)
    positive = np.bincount(at, weights=weight * label)
    negative = np.bincount(at, weights=weight * ~label)
    total = positive.sum() * negative.sum()
    if not total:
        return float("nan")
    return float((positive * (np.cumsum(negative) - negative / 2)).sum() / total)


def read_runs(root: Path, split: str) -> dict[tuple, pl.DataFrame]:
    """(task, model, arm, budget, learning rate, seed) -> predictions. The task is its folder name in ``results``."""
    runs = {}
    for path in sorted(root.glob(f"results/*/{split}/*/*/*/*/predictions/predictions.parquet")):
        task, _, model, arm, budget, run = path.relative_to(root / "results").parts[:6]
        lr, seed = run.split("_")
        runs[task, model, arm, float(budget), float(lr[2:]), int(seed[4:])] = pl.read_parquet(path).select(
            *KEYS, pl.col(SCORE)
        )
    return runs


def score_task(runs: dict[tuple, pl.DataFrame], labels: pl.DataFrame, resamples: int) -> list[dict]:
    """Rows of the table for one task; ``runs`` is keyed by (model, arm, budget, learning rate, seed)."""
    table = labels.select(*KEYS, "boolean_value").drop_nulls()
    if table.select(KEYS).is_duplicated().any():
        raise ValueError("a prediction time has more than one label")
    names = {}
    for i, (key, frame) in enumerate(runs.items()):
        names[key] = f"run_{i}"
        if frame.select(KEYS).is_duplicated().any():
            raise ValueError(f"{key} predicts a prediction time twice")
        table = table.join(frame.rename({SCORE: names[key]}), on=KEYS, how="left")
    n_labels = table.height
    table = table.drop_nulls().drop_nans()
    label = table["boolean_value"].to_numpy().astype(bool)
    _, patient = np.unique(table["subject_id"].to_numpy(), return_inverse=True)
    n_patients = int(patient.max()) + 1 if len(patient) else 0
    rng = np.random.default_rng(0)
    # The first draw is the data itself; the same resampled patients are used for every run.
    draws = [np.ones(n_patients)]
    draws += [np.bincount(rng.integers(n_patients, size=n_patients), minlength=n_patients) for _ in range(resamples)]
    arms: dict[tuple, list] = {}
    for key, name in names.items():
        score = table[name].to_numpy()
        arms.setdefault(key[:4], []).append([auroc(score, label, draw[patient]) for draw in draws])
    means = {arm: np.mean(seeds, axis=0) for arm, seeds in arms.items()}
    out = []
    for (model, arm, budget, lr), values in means.items():
        base = means.get((model, "baseline", budget, lr)) if arm != "baseline" else None
        out.append(
            {
                "model": model,
                "arm": arm,
                "budget": budget,
                "learning_rate": lr,
                "seeds": len(arms[model, arm, budget, lr]),
                "rows": table.height,
                "positives": int(label.sum()),
                "patients": n_patients,
                "left out": n_labels - table.height,
                **_interval("auroc", values),
                **_interval("vs_baseline", values - base if base is not None else np.full(1, np.nan)),
            }
        )
    return out


def _interval(name: str, values: np.ndarray) -> dict:
    drawn = values[1:][np.isfinite(values[1:])]
    low, high = np.quantile(drawn, [0.025, 0.975]) if len(drawn) else (np.nan, np.nan)
    return {name: float(values[0]), f"{name}_low": float(low), f"{name}_high": float(high)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--split", default="tuning")
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--csv", type=Path)
    a = parser.parse_args()
    runs, rows = read_runs(a.out, a.split), []
    if not runs:
        raise SystemExit(f"no predictions for split {a.split} under {a.out / 'results'}")
    for task in sorted({key[0] for key in runs}):
        labels = pl.read_parquet(sorted((a.labels / task.replace("__", "/") / a.split).glob("*.parquet")))
        found = score_task({k[1:]: v for k, v in runs.items() if k[0] == task}, labels, a.resamples)
        rows += [{"task": task.replace("__", "/"), **row} for row in found]
    table = pl.DataFrame(rows)
    if a.csv:
        table.write_csv(a.csv)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=240, float_precision=3, tbl_hide_dataframe_shape=True):
        print(table)


if __name__ == "__main__":
    main()
