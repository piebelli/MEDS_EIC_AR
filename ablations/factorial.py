"""A small factorial on common ground: do the five choices change each other's effect?

    python factorial.py commands --meds MEDS_DIR --out DIR     # writes DIR/factorial.sh, one command per cell
    ./run_commands.sh DIR/factorial.sh 4                       # can be restarted: finished runs are skipped
    python factorial.py analyze --out DIR [--json FILE]

Each choice has two levels (``FACTORS``). 16 of the 32 combinations are run: those with an even number of choices
switched on. In this half, every single effect and every pair can be told apart from each other (resolution V); they
are only mixed with effects of three or more choices at once, which are assumed to be small.

Everything else is the same in all cells: size, FLOPs, windows and final weights. The learning rate is tuned per cell
on the tuning patients, then a second seed runs at the best rate. Effects are measured on the held-out patients.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np

# choice -> (off, on). Merged codes (BPE) stand for the vocabulary: unlike dropping codes they keep every event, so all
# cells predict the same events and their bits can be compared.
FACTORS = {
    "demographics": ("none", "window"),
    "context": ("512", "1024"),
    "vocabulary": ("full", "bpe"),
    "numeric": ("fused", "factorized"),
    "time": ("meicar", "ethos"),
}
LEARNING_RATES = ["2.5e-3", "5e-3", "1e-2", "2e-2"]
SEEDS = ["0", "1"]
RESAMPLES = 10_000
# Small steps, so that the demo budget still gives a few hundred of them (59 at the 32,768 of the full-scale protocol).
TOKENS_PER_STEP = "4096"


def cells() -> list[tuple[int, ...]]:
    return [c for c in product((0, 1), repeat=len(FACTORS)) if sum(c) % 2 == 0]


def cell_name(cell: tuple[int, ...]) -> str:
    return "+".join(name for name, on in zip(FACTORS, cell, strict=True) if on) or "base"


def write_commands(meds: Path, out: Path, budget: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for cell in cells():
        choices = [f"{name}={levels[on]}" for (name, levels), on in zip(FACTORS.items(), cell, strict=True)]
        words = [sys.executable, str(Path(__file__).parent / "common_run.py"), "--meds", str(meds)]
        words += ["--out", str(out / f"{cell_name(cell)}.jsonl"), "--arm", "base", "--set", *choices, "--sweep"]
        words += ["--budget", budget, "--lr", *LEARNING_RATES, "--seed", *SEEDS, "--also-score", "held_out"]
        words += ["--tokens-per-step", TOKENS_PER_STEP]
        lines.append(shlex.join(words))
    path = out / "factorial.sh"
    path.write_text("\n".join(lines) + "\n")
    return path


def contrasts() -> dict[str, np.ndarray]:
    """Weights over the cells. A single choice: mean with it minus mean without it. A pair: how much the effect of one
    changes when the other is switched on."""
    signs = 2 * np.array(cells()) - 1
    half = len(signs) / 2
    out = {name: signs[:, i] / half for i, name in enumerate(FACTORS)}
    for (i, a), (j, b) in combinations(enumerate(FACTORS), 2):
        out[f"{a} x {b}"] = 2 * signs[:, i] * signs[:, j] / half
    return out


def read_cell(path: Path) -> list[dict]:
    """The runs at the learning rate that did best on the tuning patients at the first seed."""
    runs = [json.loads(line) for line in path.read_text().splitlines()]
    first = [r for r in runs if r["seed"] == int(SEEDS[0])]
    if len(first) != len(LEARNING_RATES):
        raise ValueError(f"{path.name}: {len(first)} of {len(LEARNING_RATES)} learning rates are done")
    best = min(first, key=lambda r: sum(r["bits_all"]))["lr"]
    kept = [r for r in runs if r["lr"] == best]
    if len(kept) != len(SEEDS):
        raise ValueError(f"{path.name}: {len(kept)} of {len(SEEDS)} seeds are done")
    return kept


def effects(rows: np.ndarray, bits: np.ndarray, seed: int = 0) -> dict[str, dict]:
    """``rows``: events per patient; ``bits``: cells x seeds x patients.

    Ranges combine two sources of noise: which patients were scored (bootstrap) and the training seed (its spread within
    cells, pooled over all of them).
    """
    rng, weights = np.random.default_rng(seed), contrasts()
    per_run = bits.sum(-1) / rows.sum()
    seed_variance = per_run.var(axis=1, ddof=1).mean() / bits.shape[1]
    means = bits.mean(1)
    pick = rng.integers(len(rows), size=(RESAMPLES, len(rows)))
    drawn = means[:, pick].sum(-1) / rows[pick].sum(-1)  # cells x resamples
    out = {}
    for name, w in weights.items():
        noise = rng.normal(0, np.sqrt(seed_variance * (w**2).sum()), RESAMPLES)
        sample = w @ drawn + noise
        low, high = np.percentile(sample, [2.5, 97.5])
        # The same range, widened for looking at all of these effects at once (Bonferroni).
        edge = 2.5 / len(weights)
        strict_low, strict_high = np.percentile(sample, [edge, 100 - edge])
        out[name] = {
            "effect": float(w @ (means.sum(-1) / rows.sum())),
            "low": float(low),
            "high": float(high),
            "clear": bool(low > 0 or high < 0),
            "clear_after_correction": bool(strict_low > 0 or strict_high < 0),
        }
    return out


def analyze(out: Path) -> dict:
    kept = [read_cell(out / f"{cell_name(cell)}.jsonl") for cell in cells()]
    result = {"cells": [], "effects": {}}
    for split, part in (("held_out", "events"), ("held_out", "events and time"), ("tuning", "events")):
        scores = [[r if split == "tuning" else r[split] for r in runs] for runs in kept]
        rows = np.array(scores[0][0]["rows_all"])
        if any(s["rows_all"] != scores[0][0]["rows_all"] for runs in scores for s in runs):
            raise ValueError("the cells were not scored on the same events")
        bits = np.array([[s["bits_all"] for s in runs] for runs in scores])
        if part != "events":
            bits = bits + np.array([[s["time_bits"] for s in runs] for runs in scores])
        result["effects"][f"{split}, {part}"] = effects(rows, bits)
    for cell, runs in zip(cells(), kept, strict=True):
        rate = [sum(r["held_out"]["bits_all"]) / sum(r["held_out"]["rows_all"]) for r in runs]
        result["cells"].append(
            {
                "cell": cell_name(cell),
                "lr": runs[0]["lr"],
                "steps": runs[0]["steps"],
                "bits": float(np.mean(rate)),
                "seeds": [round(x, 3) for x in rate],
            }
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["commands", "analyze"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--meds", type=Path)
    parser.add_argument("--budget", default="1e13")
    parser.add_argument("--json", type=Path)
    a = parser.parse_args()
    if a.action == "commands":
        print(write_commands(a.meds, a.out.resolve(), a.budget))
        return
    result = analyze(a.out)
    for row in sorted(result["cells"], key=lambda r: r["bits"]):
        print(f"{row['cell']:50} {row['bits']:.3f}  seeds {row['seeds']}  lr {row['lr']:.0e}  steps {row['steps']}")
    for name, found in result["effects"].items():
        print(f"\n{name}: change in bits per event [95%]; * clear, ** also clear when looking at all of them")
        for effect, r in found.items():
            mark = "**" if r["clear_after_correction"] else "*" if r["clear"] else ""
            print(f"  {effect:28} {r['effect']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}] {mark}")
    if a.json:
        a.json.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
