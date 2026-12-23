"""Which tasks can each tokenizer answer at all? Run with the Curiosity clone's interpreter (it has ACES).

    <curiosity>/.venv/bin/python answerable.py --meds MEDS_DIR --out RUNS --tasks MEDS_DEV/tasks --predicates FILE [--all]

A zero-shot task is answerable only if generated futures can contain the events it looks for after the prediction
time. For every such predicate, this checks that some code in the model's fitted vocabulary matches it. It checks
codes, not value thresholds. An either/or predicate needs one of its codes, a both/and predicate all of them.
``no data``: the training codes themselves cannot satisfy it, so no model could. ``refused``: Curiosity's own check,
which wants every code of an either/or predicate and also looks at value thresholds, would stop the run. ``unscored``: ETHOS's scoring accepts only tasks whose windows all follow from the prediction time.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import polars as pl
import yaml

HERE = Path(__file__).parent


def generable(out: Path, model: str, arm: str) -> set[str]:
    """MEDS codes a model can generate."""
    root = out / "data" / model / arm
    if model == "ethos":
        return set(pl.read_parquet(root / "state" / "decode_table.parquet")["code"].unique().to_list())
    if model == "curiosity":
        from curiosity_meds._tokenizer import _Vocabulary

        return _Vocabulary.load(root / "vocabulary.json").codes()
    codes = pl.read_parquet(root / "tensorized" / "metadata" / "codes.parquet")["code"].to_list()
    return {re.sub(r"//value_\[.*$", "", c) for c in codes}


def main() -> None:
    from aces.config import TaskExtractorConfig
    from aces_relaxations import is_future_only, normalize
    from curiosity_meds._tokenizer import _Vocabulary
    from curiosity_meds.curiosity_meds import _check_generable

    parser = argparse.ArgumentParser()
    for name in ("--meds", "--out", "--tasks", "--predicates"):
        parser.add_argument(name, type=Path, required=True)
    parser.add_argument("--all", action="store_true", help="every task, summarized per family")
    a = parser.parse_args()
    train = pl.read_parquet(a.meds / "data" / "train" / "**/*.parquet", columns=["code"])["code"].unique().to_list()
    sets = {"data": set(train)}
    for label, model, arm in (("meicar", "meicar", "baseline"), ("ethos", "ethos", "baseline"),
                              ("ethos generic", "ethos", "vocab_generic"), ("curiosity", "curiosity", "baseline")):  # fmt: skip
        if (a.out / "data" / model / arm).exists():
            sets[label] = generable(a.out, model, arm)
        else:
            print(f"not tokenized, skipped: {model}/{arm}")
    vocabulary = (
        _Vocabulary.load(a.out / "data" / "curiosity" / "baseline" / "vocabulary.json") if "curiosity" in sets else None
    )
    protocol = yaml.safe_load((HERE / "protocol.yaml").read_text())
    picks = list(protocol["tasks"].values())
    names = sorted(str(p.relative_to(a.tasks).with_suffix("")) for p in a.tasks.rglob("*.yaml")) if a.all else picks
    cache: dict = {}

    def matches(predicate, key: str) -> bool:
        code = predicate.code
        spec = json.dumps(code, sort_keys=True, default=str) + key
        if spec not in cache:
            if isinstance(code, dict):
                pattern = code.get("regex")
                cache[spec] = (
                    any(re.search(pattern, c) for c in sets[key])
                    if pattern
                    else any(c in sets[key] for c in code["any"])
                )
            else:
                cache[spec] = code in sets[key]
        return cache[spec]

    def satisfiable(task, name: str, key: str) -> bool:
        if name in task.derived_predicates:
            derived = task.derived_predicates[name]
            return (all if derived.is_and else any)(satisfiable(task, p, key) for p in derived.input_predicates)
        return (
            name not in task.plain_predicates
            or task.plain_predicates[name].static
            or matches(task.plain_predicates[name], key)
        )

    summary: dict[str, Counter] = {}
    for name in names:
        try:
            ours = HERE / "tasks" / f"{name}.yaml"  # reworded for ETHOS
            task = TaskExtractorConfig.load(ours if ours.exists() else a.tasks / f"{name}.yaml", a.predicates)
            # Same choice as Curiosity's: the future windows of a future-only task, else the label window.
            wide = normalize(task) if is_future_only(task) else task
            windows = wide.windows.values() if wide is not task else [task.windows[task.label_window]]
            wanted = sorted({n for w in windows for n in w.referenced_predicates | ({w.label} if w.label else set())})
            result = {k: {n for n in wanted if not satisfiable(wide, n, k)} for k in sets}
        except Exception as error:  # a task this dataset's predicates do not define
            result = dict.fromkeys(sets, f"error {type(error).__name__}")
        else:
            result = {k: "yes" if not v else "no data" if v <= result["data"] else "NO" for k, v in result.items()}
            if wide is task:  # not future-only
                result |= {k: "unscored" for k in result if k.startswith("ethos") and result[k] == "yes"}
            if vocabulary is not None and result["curiosity"] == "yes":
                try:
                    _check_generable(task, vocabulary)
                except ValueError:
                    result["curiosity"] = "refused"
        if a.all:
            summary.setdefault(name.split("/")[0], Counter()).update(
                {"tasks": 1, **{k: v == "yes" for k, v in result.items()}}
            )
        else:
            print(f"{name:75}" + "".join(f"{k}: {v:10}" for k, v in result.items() if k != "data"))
    for family, counts in summary.items():
        print(f"{family:30} tasks {counts['tasks']:4}   answerable: " + ", ".join(f"{k} {counts[k]}" for k in sets))


if __name__ == "__main__":
    main()
