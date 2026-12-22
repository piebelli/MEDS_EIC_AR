"""Compare common-ground arms with the base arm, patient by patient.

    python summarize.py results.jsonl [--json table.json]

Per arm and budget: the learning rate that did best at the first seed, averaged over its seeds. Differences are paired
by patient with a bootstrap over patients (95%), so negative means the arm predicts the same events better. The set of
rows: ``shared`` for most arms, ``late`` for downsampling, all rows for merged codes (where codes and values cannot be
told apart). A filtered vocabulary looks better than it is here, because it never has to
consider the dropped codes; the base arm's ``*_among_filtered`` fields give the fair reference. An arm that changes
what is trained per FLOP (vocabulary size, context) is charged for it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RESAMPLES = 10_000


def rate(record: dict) -> float:
    return sum(record["bits_all"]) / sum(record["rows_all"])


def chosen(records: list[dict]) -> list[dict]:
    """Every seed of the learning rate that did best at the first seed."""
    first = min(r["seed"] for r in records)
    best = min((r for r in records if r["seed"] == first), key=rate)["lr"]
    return [r for r in records if r["lr"] == best]


def bits(records: list[dict], rows: str, part: str) -> tuple[np.ndarray, np.ndarray]:
    """Per patient: rows and bits, averaged over seeds."""
    if rows == "all":
        return np.array(records[0]["rows_all"]), np.mean([r["bits_all"] for r in records], 0)
    parts = ("code", "value") if part == "both" else (part,)
    return np.array(records[0][f"rows_{rows}"]), np.mean(
        [np.sum([r[f"{p}_bits_{rows}"] for p in parts], 0) for r in records], 0
    )


def difference(arm: list[dict], base: list[dict], rows: str, part: str) -> tuple[float, float, float]:
    (n, a), (m, b) = bits(arm, rows, part), bits(base, rows, part)
    if not np.array_equal(n, m):
        raise ValueError(f"{arm[0]['arm']} and {base[0]['arm']} were not scored on the same rows")
    pick = np.random.default_rng(0).integers(len(n), size=(RESAMPLES, len(n)))
    samples = (a - b)[pick].sum(1) / n[pick].sum(1)
    return ((a - b).sum() / n.sum(), *np.percentile(samples, [2.5, 97.5]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--json", type=Path)
    a = parser.parse_args()
    runs: dict = {}
    for line in a.results.read_text().splitlines():
        r = json.loads(line)
        runs.setdefault((r["budget"], r["arm"]), []).append(r)
    table = []
    for budget in sorted({b for b, _ in runs}):
        base = chosen(runs[budget, "base"])
        n, total = bits(base, "shared", "both")
        seeds = [sum(np.sum([r["code_bits_shared"], r["value_bits_shared"]], 0)) / sum(r["rows_shared"]) for r in base]
        print(
            f"\nbudget {budget:.1e}: base {total.sum() / n.sum():.3f} bits per shared row, seeds {min(seeds):.3f} to {max(seeds):.3f}, "
            f"{base[0]['steps']} steps, {len(n)} patients"
        )
        for (b, arm), records in runs.items():
            if b != budget:
                continue
            kept = chosen(records)
            rows = (
                "all"
                if "rows_shared" not in kept[0]
                else "late"
                if kept[0]["choices"]["downsample_hours"]
                else "shared"
            )
            row = {
                "budget": budget,
                "arm": arm,
                "rows": rows,
                "vocab": kept[0]["vocab"],
                "steps": kept[0]["steps"],
                "lr": kept[0]["lr"],
                "seeds": len(kept),
            }
            for part in ("both",) if rows == "all" else ("both", "code", "value"):
                row[part] = [round(float(x), 3) for x in difference(kept, base, rows, part)]
            table.append(row)
            text = "  ".join(
                f"{p} {row[p][0]:+.3f} [{row[p][1]:+.3f}, {row[p][2]:+.3f}]"
                for p in ("both", "code", "value")
                if p in row
            )
            print(
                f"{arm:21}{rows:7} V {row['vocab']:5} steps {row['steps']:4} lr {row['lr']:.0e} seeds {row['seeds']}  {text}"
            )
    if a.json:
        a.json.write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
