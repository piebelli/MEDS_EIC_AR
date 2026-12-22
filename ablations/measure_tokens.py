"""How much patient history the same number of tokens covers in each model, from the clones' own tokenized data.

    python measure_tokens.py --meds MEDS_DIR --out RUNS [--arms ethos/numeric_fused ...]

Prediction times are 24 h after every ICU admission of the train and tuning patients. For each, take the last N tokens
at or before it and report the hours they span and the MEDS rows recorded in that span. Prints medians only.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import polars as pl

DEFAULT = ["meicar/baseline", "ethos/baseline", "ethos/numeric_fused", "ethos/vocab_generic", "curiosity/baseline",
           "curiosity/no_downsampling", "curiosity/numeric_fused"]  # fmt: skip
WINDOWS = (128, 384, 512, 1024, 2048, 8192)
SPLITS = ("train", "tuning")


def safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + size])
    header.pop("__metadata__", None)
    kinds = {"I64": np.int64, "I32": np.int32}
    return {k: np.frombuffer(raw[8 + size + v["data_offsets"][0] : 8 + size + v["data_offsets"][1]], kinds[v["dtype"]])
            for k, v in header.items()}  # fmt: skip


def token_times(out: Path, name: str, split: str) -> pl.DataFrame:
    """One row per token: ``subject_id, us`` and, for Curiosity, when a newer value hides it (``hidden``)."""
    model, arm = name.split("/")
    root = out / "data" / model / arm
    if model == "ethos":
        parts = []
        for path in sorted((root / "ethos" / split).glob("*.safetensors")):
            t = safetensors(path)
            lengths = np.diff(np.r_[t["patient_offsets"], len(t["tokens"])])
            parts.append(pl.DataFrame({"subject_id": t["patient_ids"].repeat(lengths), "us": t["times"]}))
        return pl.concat(parts).with_columns(pl.lit(None, dtype=pl.Int64).alias("hidden"))
    if model == "meicar":
        frame = pl.read_parquet(root / "intermediate" / "data" / split / "**/*.parquet").filter(
            pl.col("time").is_not_null()
        )
        return frame.select(
            "subject_id",
            pl.col("time").dt.epoch("us").alias("us"),
            pl.lit(None, dtype=pl.Int64).alias("hidden"),
        )
    frame = pl.read_parquet(root / "events" / split / "**/*.parquet")
    events = frame.select(
        "subject_id",
        pl.col("time").dt.epoch("us").alias("us"),
        pl.col("superseded").dt.epoch("us").alias("hidden"),
        pl.col("tokens").list.len().alias("n"),
    )
    # One gap token per new timestamp a minute or more after the last (gaps over six months: a few more, ignored).
    gaps = (
        events.select("subject_id", "us")
        .unique()
        .sort("subject_id", "us")
        .filter(pl.col("us").diff().over("subject_id") >= 60_000_000)
        .with_columns(pl.lit(None, dtype=pl.Int64).alias("hidden"))
    )
    tokens = events.select(pl.exclude("n").repeat_by("n")).explode("subject_id", "us", "hidden")
    return pl.concat([tokens, gaps]).sort("subject_id", "us")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="*", default=DEFAULT)
    parser.add_argument("--json", type=Path)
    a = parser.parse_args()
    raw = {
        s: pl.read_parquet(a.meds / "data" / s / "**/*.parquet", columns=["subject_id", "time", "code"])
        .filter(pl.col("time").is_not_null() & (pl.col("code") != "MEDS_BIRTH"))
        .with_columns(pl.col("time").dt.epoch("us").alias("us"))
        for s in SPLITS
    }
    cutoffs = {
        s: raw[s]
        .filter(pl.col("code").str.starts_with("ICU_ADMISSION"))
        .select("subject_id", "us")
        .unique()
        .with_columns(pl.col("us") + 86_400_000_000)
        .rows()
        for s in SPLITS
    }
    times = {s: {k[0]: np.sort(g["us"].to_numpy()) for k, g in raw[s].group_by("subject_id")} for s in SPLITS}
    n_rows = sum(len(raw[s]) for s in SPLITS)
    table = []
    for name in a.arms:
        spans, tokens = {w: [] for w in WINDOWS}, 0
        for split in SPLITS:
            frame = token_times(a.out, name, split)
            births = pl.col("us") > -9e15
            tokens += frame.filter(births & pl.col("hidden").is_null()).height
            by_subject = {
                k[0]: (g["us"].to_numpy(), g["hidden"].fill_null(2**62).to_numpy())
                for k, g in frame.group_by("subject_id", maintain_order=True)
            }
            for subject, cut in cutoffs[split]:
                us, hidden = by_subject[subject]
                first = times[split][subject][0]
                seen = us[(us <= cut) & (hidden > cut) & (us >= first)]
                for w in WINDOWS:
                    start = seen[-w] if len(seen) >= w else first
                    all_rows = times[split][subject]
                    rows = np.searchsorted(all_rows, cut, "right") - np.searchsorted(all_rows, start, "left")
                    spans[w].append(((cut - start) / 3.6e9, rows, len(seen) <= w))
        row = {"arm": name, "tokens_per_meds_row": round(tokens / n_rows, 2)}
        for w in WINDOWS:
            hours, rows, whole = (np.array(x) for x in zip(*spans[w], strict=True))
            row |= {
                f"hours_{w}": round(float(np.median(hours)), 1),
                f"rows_{w}": int(np.median(rows)),
                f"whole_{w}": round(float(whole.mean()), 2),
            }
        table.append(row)
    n = sum(len(c) for c in cutoffs.values())
    print(
        f"{n} prediction times (ICU admission + 24 h), {n_rows} MEDS rows. Median hours | MEDS rows covered by the last N tokens"
    )
    print(f"{'arm':28}{'tok/row':>8}" + "".join(f"{w:>15}" for w in WINDOWS))
    for r in table:
        print(
            f"{r['arm']:28}{r['tokens_per_meds_row']:>8}"
            + "".join(f"{r[f'hours_{w}']:>8} |{r[f'rows_{w}']:>5}" for w in WINDOWS)
        )
    if a.json:
        a.json.write_text(json.dumps({"prediction_times": n, "rows": table}, indent=1))


if __name__ == "__main__":
    main()
