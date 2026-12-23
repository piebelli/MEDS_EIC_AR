"""Checks of the ablation package on synthetic patients (no patient data, CPU, seconds).

Run with an environment that has torch, transformers and polars: ``python -m pytest ablations/tests -c /dev/null``.
"""

import json
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import yaml

HERE = Path(__file__).parents[1]
sys.path.insert(0, str(HERE))

import collect  # noqa: E402
import common_run as run  # noqa: E402
import factorial  # noqa: E402
import plan  # noqa: E402
import prefixes  # noqa: E402
from common_tokens import CODE, TIME, Choices, encode, fit, rank_labs, read_split  # noqa: E402
from flops import BLOCK, flops_per_token  # noqa: E402

VARIANTS = {**run.ARMS, "bpe_factorized": {"vocabulary": "bpe", "numeric": "factorized"}}


@pytest.fixture(scope="module")
def meds(tmp_path_factory):
    root, rng = tmp_path_factory.mktemp("meds"), np.random.default_rng(0)
    for split, n in (("train", 12), ("tuning", 3)):
        rows = []
        for s in range(n):
            subject, now = (0 if split == "train" else 100) + s, datetime(2020, 1, 1)
            rows += [
                (subject, None, "GENDER//F", None),
                (subject, datetime(1950 + s, 1, 1), "MEDS_BIRTH", None),
                (subject, now, "RACE//WHITE", None),
            ]
            for _ in range(60):
                now += timedelta(seconds=float(np.exp(rng.uniform(0, 17))))
                rows += [(subject, now, f"LAB//{k}", float(rng.normal())) for k in range(2)]
                rows += [
                    (subject, now, "DIAGNOSIS//ICD//10//E1165", None),
                    (subject, now, "INFUSION_START//1", 1.0),
                ]
        frame = pl.DataFrame(
            rows,
            orient="row",
            schema={
                "subject_id": pl.Int64,
                "time": pl.Datetime("us"),
                "code": pl.String,
                "numeric_value": pl.Float32,
            },
        )
        (root / "data" / split).mkdir(parents=True)
        frame.write_parquet(root / "data" / split / "0.parquet")
    return root


@pytest.fixture(scope="module")
def rows(meds):
    return {s: read_split(meds, s) for s in ("train", "tuning")}


def streams(rows, choices):
    vocabulary = fit(rows["train"], choices)
    return vocabulary, encode(rows["tuning"], vocabulary, choices, rank_labs(rows["train"]))


@pytest.mark.parametrize("arm", VARIANTS)
def test_every_row_is_written_once(rows, arm):
    choices = replace(Choices(), **VARIANTS[arm])
    _, stream = streams(rows, choices)
    covered = int(stream.n_rows.sum())
    n = len(rows["tuning"].code)
    if choices.vocabulary == "filtered":
        assert covered == n - 3 * 60  # the infusions
    elif choices.downsample_hours:
        assert covered < n
    else:
        assert covered == n


def test_fused_and_factorized_carry_the_same_information(rows):
    (fv, fused), (sv, split) = (streams(rows, Choices(numeric=k)) for k in ("fused", "factorized"))
    back = []
    for token, kind in zip(fused.token, fused.kind, strict=True):
        parent = fv.parent[token]
        back.append(fv.names[parent])
        if kind == CODE and parent != token:
            back.append(fv.names[token].rsplit("//", 1)[1])
    assert back == [sv.names[t] for t in split.token]


@pytest.mark.parametrize("numeric", ["fused", "factorized"])
def test_merges_expand_back(rows, numeric):
    plain, merged = Choices(numeric=numeric), Choices(numeric=numeric, vocabulary="bpe", merges=5)
    (pv, a), (mv, b) = streams(rows, plain), streams(rows, merged)
    first = len(mv.names) - len(mv.merges)

    def expand(t):
        return [t] if t < first else [x for part in mv.merges[t - first] for x in expand(part)]

    assert len(mv.merges) == 5 and len(b.token) < len(a.token)
    assert [mv.names[x] for t in b.token for x in expand(t)] == [pv.names[t] for t in a.token]


def test_gap_tokens_follow_the_models_bins(rows):
    for name in ("meicar", "ethos", "curiosity"):
        vocabulary, stream = streams(rows, Choices(time=name))
        n = int((stream.kind == TIME).sum())
        assert n == 3 * 60 if name == "meicar" else n > 0
        assert all(vocabulary.names[t].startswith("GAP//") for t in stream.token[stream.kind == TIME])


@pytest.mark.parametrize("arm", ["base", "demographics_window", "numeric_factorized", "context_1024"])
def test_scoring_covers_each_token_once_and_splits_exactly(rows, arm):
    choices = replace(Choices(), context=64, **{k: v for k, v in VARIANTS[arm].items() if k != "context"})
    vocabulary, stream = streams(rows, choices)
    torch.manual_seed(0)
    model = run.build(choices, len(vocabulary.names), 64, 1)
    total, code = run.token_bits(model, run.Windows(stream, rows["tuning"], vocabulary, choices, 0), 8)
    assert int(np.isnan(total).sum()) == 3  # each patient's [BOS]
    known = ~np.isnan(total)
    assert (code[known] <= total[known] + 1e-3).all()
    single = (
        known
        & (vocabulary.parent[stream.token] == stream.token)
        & (np.bincount(vocabulary.parent, minlength=len(vocabulary.names))[stream.token] == 1)
    )
    assert np.allclose(code[single], total[single], atol=1e-3)


def test_scores_never_use_the_future(rows):
    choices = Choices(context=64)
    vocabulary, stream = streams(rows, choices)
    torch.manual_seed(0)
    model = run.build(choices, len(vocabulary.names), 64, 1)
    before, _ = run.token_bits(model, run.Windows(stream, rows["tuning"], vocabulary, choices, 0), 8)
    changed = replace(stream, token=stream.token.copy())
    end = np.flatnonzero(np.diff(stream.subject))[0]  # last token of the first patient
    changed.token[end] = 5
    after, _ = run.token_bits(model, run.Windows(changed, rows["tuning"], vocabulary, choices, 0), 8)
    same = np.arange(len(before)) != end
    assert np.allclose(before[same], after[same], atol=1e-4, equal_nan=True)


@pytest.mark.parametrize("backbone", ["llama", "qwen2", "gpt2"])
def test_flops_count_the_real_models_weights(backbone):
    h, layers, vocab, context = 128, 2, 500, 64
    model = run.build(Choices(backbone=backbone, context=context), vocab, h, layers)
    weights = sum(
        p.numel()
        for n, p in model.named_parameters()
        if p.dim() == 2 and "emb" not in n and "wte" not in n and "wpe" not in n and "lm_head" not in n
    )
    assert weights == layers * BLOCK[run.FLOP_MODEL[backbone]] * h**2
    expected = 3 * (2 * (weights + vocab * h) + 4 * layers * context * h)
    assert flops_per_token(run.FLOP_MODEL[backbone], h, layers, context, vocab) == expected


def test_plan_spends_the_budget_for_every_ready_arm():
    arms, protocol = plan.load("arms.yaml"), plan.load("protocol.yaml")
    for model, _, arm in plan.runs(arms, list(plan.MODELS), None):
        for budget, hidden in protocol["budgets"].items():
            config, facts = plan.training_config(
                model, arm, protocol, budget=float(budget), hidden=hidden, vocab=12000, lr=1e-3
            )
            assert abs(facts["spent"] - 1) < 0.02
            assert facts["prompt_tokens"] == 0.75 * facts["context"]
            if model == "curiosity":
                assert config["context_length"] - config["max_new_tokens"] == facts["prompt_tokens"]
                assert config["max_new_tokens"] * config["max_attempts"] == 4096


def test_each_arm_changes_one_thing_and_unknown_overrides_fail():
    for model, arms in plan.load("arms.yaml").items():
        for name, arm in arms.items():
            wanted = {"baseline": 0, "statics_and_age": 2}.get(name, 1)
            assert "todo" in arm or len({**arm.get("config", {}), **arm.get("patch", {})}) == wanted, (
                model,
                name,
            )
    result = subprocess.run(
        [sys.executable, str(HERE / "clone_driver.py"), "meicar", json.dumps({"numeric": "factorized"}), "x"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode and "no override" in result.stderr
    assert yaml.safe_load((HERE / "protocol.yaml").read_text())["checkpoint"] == "final"


def test_shuffled_packing_uses_the_same_windows_in_another_order(rows):
    choices = Choices(context=64)
    vocabulary = fit(rows["train"], choices)
    stream = encode(rows["train"], vocabulary, choices, rank_labs(rows["train"]))
    windows = run.Windows(stream, rows["train"], vocabulary, replace(choices, windows="packed_shuffled"), 0)
    seen = windows.batch(len(stream.token) // 64).numpy().ravel()
    lost = np.bincount(stream.token, minlength=len(vocabulary.names)) - np.bincount(
        seen, minlength=len(vocabulary.names)
    )
    assert (lost >= 0).all() and lost.sum() == len(stream.token) % 64


def test_restricting_the_vocabulary_only_moves_probability_to_allowed_tokens(rows):
    choices = Choices(context=64)
    vocabulary, stream = streams(rows, choices)
    torch.manual_seed(0)
    model = run.build(choices, len(vocabulary.names), 64, 1)
    allowed = np.isin(vocabulary.names, fit(rows["train"], Choices(vocabulary="filtered")).names)
    windows = run.Windows(stream, rows["tuning"], vocabulary, choices, 0)
    (full, _), (limited, _) = run.token_bits(model, windows, 8), run.token_bits(model, windows, 8, allowed)
    known, inside = ~np.isnan(full), allowed[stream.token]
    assert (limited[known & inside] <= full[known & inside] + 1e-3).all()
    assert np.isinf(limited[known & ~inside]).all() and (known & ~inside).any()


def test_curiosity_windows_all_open_with_a_header_and_lose_no_token():
    headers, sizes, length = np.array([3, 3, 2]), np.array([25, 4, 12]), 10
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    covered = np.zeros(offsets[-1], int)
    for record, inside in prefixes.window_starts(offsets, headers, length):
        assert inside == 0 or inside >= headers[record]  # never starts inside a header
        at = offsets[record] + inside
        covered[at : at + length - (headers[record] if inside else 0)] += 1
    assert (covered >= 1).all()
    assert covered.max() <= 2  # only a header that a window end cut is read twice


def test_the_header_gets_the_age_and_year_of_its_window():
    kinds = (frozenset({10, 11}), frozenset({20, 21}))
    assert prefixes.dated([1, 5, 10, 20], 11, 21, kinds).tolist() == [1, 5, 11, 21]
    assert prefixes.dated([1, 5, 20], 11, -1, kinds).tolist() == [1, 5, 20]


def test_a_slid_window_gets_its_prefix_back_and_keeps_its_length():
    window = torch.arange(1, 13).reshape(2, 6)
    out = prefixes.repin(window, start=4, prefix=[[90, 91], [92, 93]], first=[0, 4])
    assert out[0].tolist() == [90, 91, 3, 4, 5, 6]
    assert out[1].tolist() == window[1].tolist()  # still opens with its own prefix
    assert window[0, 0] == 1


def test_auroc_counts_ties_half_and_matches_all_pairs():
    rng = np.random.default_rng(0)
    score, label, weight = rng.integers(0, 6, 60) / 5, rng.random(60) < 0.4, rng.integers(0, 3, 60).astype(float)
    pairs = [
        (weight[i] * weight[j], (score[i] > score[j]) + 0.5 * (score[i] == score[j]))
        for i in np.flatnonzero(label)
        for j in np.flatnonzero(~label)
    ]
    expected = sum(w * s for w, s in pairs) / sum(w for w, _ in pairs)
    assert collect.auroc(score, label, weight) == pytest.approx(expected)


def test_models_are_scored_on_the_rows_they_share():
    times = [datetime(2020, 1, 1) + timedelta(days=i) for i in range(8)]
    keys = pl.DataFrame({"subject_id": list(range(8)), "prediction_time": times})
    labels = keys.with_columns(pl.Series("boolean_value", [True, False] * 4))
    right = keys.with_columns(pl.Series(collect.SCORE, [0.9, 0.1] * 4))
    wrong = keys.with_columns(pl.Series(collect.SCORE, [0.1, 0.9] * 4)).head(6)
    runs = {("ethos", "baseline", 1e14, 1e-3, 0): right, ("ethos", "context_1024", 1e14, 1e-3, 0): wrong}
    base, arm = collect.score_task(runs, labels, resamples=50)
    assert (base["rows"], base["left out"], base["auroc"], arm["auroc"], arm["vs_baseline"]) == (6, 2, 1.0, 0.0, -1.0)
    assert np.isnan(base["vs_baseline"])


def test_the_factorial_separates_every_choice_and_every_pair():
    chosen = factorial.cells()
    assert len(chosen) == 16 and (0,) * 5 in chosen
    names, weights = zip(*factorial.contrasts().items(), strict=True)
    gram = np.array(weights) @ np.array(weights).T
    assert np.allclose(gram, np.diag(np.diag(gram)))  # no effect leaks into another
    # Known truth: choice 0 costs 0.5, choice 2 gains 0.2, and together they cost 0.3 more.
    cells = np.array(chosen)
    truth = 3 + 0.5 * cells[:, 0] - 0.2 * cells[:, 2] + 0.3 * cells[:, 0] * cells[:, 2]
    rows = np.array([100, 50, 10])
    bits = np.repeat((truth[:, None] * rows)[:, None], 2, axis=1)
    found = {k: v["effect"] for k, v in factorial.effects(rows, bits).items()}
    assert found["demographics x vocabulary"] == pytest.approx(0.3)
    assert found["demographics"] == pytest.approx(0.65)  # averaged over the other choices: 0.5 + 0.3 / 2
    assert found["vocabulary"] == pytest.approx(-0.05)
    others = [v for k, v in found.items() if k not in {"demographics", "vocabulary", "demographics x vocabulary"}]
    assert np.allclose(others, 0)


def test_a_restarted_sweep_skips_finished_runs_and_scores_both_splits(meds, tmp_path):
    out = tmp_path / "cell.jsonl"
    shutil.copytree(meds / "data" / "tuning", meds / "data" / "held_out", dirs_exist_ok=True)
    command = [sys.executable, str(HERE / "common_run.py"), "--meds", str(meds), "--out", str(out), "--arm", "base"]
    command += ["--set", "context=64", "numeric=factorized", "--budget", "1e8", "--tokens-per-step", "128"]
    command += ["--sweep", "--lr", "1e-3", "1e-2", "--seed", "0", "1", "--also-score", "held_out"]
    subprocess.run(command, check=True, capture_output=True)
    first = out.read_text()
    records = [json.loads(line) for line in first.splitlines()]
    assert len(records) == 3
    assert all(r["held_out"]["bits_all"] == pytest.approx(r["bits_all"]) for r in records)  # same patients here
    subprocess.run(command, check=True, capture_output=True)
    assert out.read_text() == first
