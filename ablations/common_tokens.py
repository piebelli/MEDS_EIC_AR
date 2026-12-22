"""Common-ground tokenizer: one MEDS table in, one token stream out, with every design choice as a switch.

It is not a copy of any of the three models. It holds everything fixed except the choice being tested, which the clones
cannot do because they differ in many ways at once.

Every token records which row of the MEDS table it encodes and whether it says *what* happened (code), *how much*
(value) or *when* (time). Scores are then sums over the same clinical rows, whatever the tokenization.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import polars as pl

from timebins import BINS, REPEATS

CODE, VALUE, TIME, SPECIAL = 0, 1, 2, 3
MIN_CODE_COUNT = 10  # rarer training codes become [UNK]
MIN_NUMERIC_COUNT = 100  # codes with fewer training values get no value token
DECILES = [i / 10 for i in range(1, 10)]
# What ETHOS's MIMIC-IV spec leaves out: `ethos_drop`, plus labs without a number. The ranking to the 200 most
# frequent labs is applied separately.
ETHOS_DROPS = (
    r"^(INFUSION_|SUBJECT_WEIGHT_AT_INFUSION|Weight|Height|eGFR|PROCEDURE//START|PROCEDURE//END"
    r"|MEDICATION//START//|SUBJECT_FLUID_OUTPUT//)"
)
ETHOS_TOP_LABS = 200
ICD = r"^(DIAGNOSIS//ICD//(?:9|10)(?:CM)?//)(.+)$"


@dataclass(frozen=True)
class Choices:
    """One run's design choices.

    The default is the reference every arm departs from by one field.
    """

    demographics: str = "none"  # none | header (once per patient) | window (at every window start)
    context: int = 512
    vocabulary: str = "full"  # full | filtered (ETHOS's drops) | split (ICD 3/2/2) | bpe
    numeric: str = "fused"  # fused (code+decile in one token) | factorized (code token, shared decile token)
    time: str = "meicar"  # meicar (23 bins) | ethos (19) | curiosity (14)
    windows: str = "patient"  # patient | stream | packed | packed_shuffled
    downsample_hours: float | None = None  # keep the latest value per code and window (Curiosity: 6)
    backbone: str = "llama"  # llama | gpt2 | qwen2
    merges: int = 300  # vocabulary == bpe


@dataclass
class Rows:
    """Timed events of one split, in one canonical order for every arm: patient, time, code, value."""

    subject: np.ndarray
    seconds: np.ndarray
    code: np.ndarray
    value: np.ndarray
    birth: dict[int, float]
    static: dict[int, list[str]]
    race: dict[int, tuple[float, str]]


@dataclass
class Stream:
    """Tokens of one split; ``row`` is the encoded row (-1: none), ``n_rows`` how many rows start in the token."""

    token: np.ndarray
    kind: np.ndarray
    row: np.ndarray
    n_rows: np.ndarray
    seconds: np.ndarray
    subject: np.ndarray


@dataclass
class Vocabulary:
    names: list[str]
    parent: np.ndarray  # token -> its code group: P(code) is the sum over a group (fused values)
    edges: dict[str, np.ndarray] = field(default_factory=dict)
    prefix: dict[str, int] = field(default_factory=dict)
    merges: list[tuple[int, int]] = field(default_factory=list)


def read_split(meds: Path, split: str) -> Rows:
    shards = [pl.read_parquet(p) for p in sorted((Path(meds) / "data" / split).rglob("*.parquet"))]
    columns = ["subject_id", "time", "code", "numeric_value"]
    frame = pl.concat([s.select(columns) for s in shards], how="vertical_relaxed").with_columns(
        pl.col("time").dt.epoch("us").alias("us") / 1e6
    )
    births = frame.filter((pl.col("code") == "MEDS_BIRTH") & pl.col("us").is_not_null())
    static = frame.filter(pl.col("us").is_null()).sort("subject_id", "code")
    # Race is a code in MIMIC-IV-MEDS 0.4.0 and a column of the admission rows in 0.1.x.
    race = frame.filter(pl.col("code").str.starts_with("RACE//") & pl.col("us").is_not_null()).select(
        "subject_id", "us", "code"
    )
    if "race" in shards[0].columns:
        column = pl.concat([s.select("subject_id", "time", "race") for s in shards]).drop_nulls()
        race = pl.concat([race, column.select("subject_id", pl.col("time").dt.epoch("us") / 1e6, "RACE//" + pl.col("race"))
                          .rename({"time": "us", "literal": "code"})])  # fmt: skip
    race = race.sort("us")
    timed = (
        frame.filter(pl.col("us").is_not_null() & (pl.col("code") != "MEDS_BIRTH"))
        .with_columns(pl.col("numeric_value").cast(pl.Float64).fill_nan(None))
        .sort("subject_id", "us", "code", "numeric_value")
    )
    return Rows(
        timed["subject_id"].to_numpy(),
        timed["us"].to_numpy(),
        timed["code"].to_numpy(),
        timed["numeric_value"].fill_null(np.nan).to_numpy(),
        dict(zip(births["subject_id"].to_list(), births["us"].to_list(), strict=True)),
        {k[0]: g["code"].to_list() for k, g in static.group_by("subject_id")},
        {k[0]: (g["us"][0], g["code"][0]) for k, g in race.group_by("subject_id", maintain_order=True)},
    )


def kept_rows(rows: Rows, choices: Choices, top_labs: set[str]) -> np.ndarray:
    """Rows the arm's tokenizer writes at all."""
    keep = np.ones(len(rows.code), bool)
    if choices.vocabulary == "filtered":
        keep &= ethos_keeps(rows, top_labs)
    if choices.downsample_hours:
        window = np.floor(rows.seconds / (choices.downsample_hours * 3600)).astype(np.int64)
        frame = pl.DataFrame(
            {"s": rows.subject, "c": rows.code, "w": window, "v": rows.value, "i": np.arange(len(window))}
        )
        latest = frame.filter(pl.col("v").is_not_nan()).group_by("s", "c", "w").agg(pl.col("i").max())["i"].to_numpy()
        numeric = ~np.isnan(rows.value)
        last = np.zeros(len(numeric), bool)
        last[latest] = True
        keep &= ~numeric | last
    return keep


def ethos_keeps(rows: Rows, top_labs: set[str]) -> np.ndarray:
    """Rows ETHOS's MIMIC-IV spec would keep (an approximation: no rewriting or mapping of codes)."""
    code = pl.Series(rows.code)
    dropped = code.str.contains(ETHOS_DROPS).to_numpy()
    lab = code.str.starts_with("LAB//").to_numpy()
    return ~dropped & (~lab | (~np.isnan(rows.value) & code.is_in(list(top_labs)).to_numpy()))


def rank_labs(rows: Rows) -> set[str]:
    code = pl.Series("code", rows.code)
    labs = code.filter(code.str.starts_with("LAB//") & pl.Series(~np.isnan(rows.value)))
    return set(labs.value_counts(sort=True)["code"].head(ETHOS_TOP_LABS).to_list())


def split_code(code: str) -> tuple[str, ...]:
    """ICD codes into 3/2/2 characters, as Curiosity's MIMIC-IV hierarchy file does; other codes stay whole.

    >>> split_code("DIAGNOSIS//ICD//10CM//E1165")
    ('DIAGNOSIS//ICD//10CM//E11', 'SUB//1//65')
    >>> split_code("LAB//50912")
    ('LAB//50912',)
    """
    match = re.match(ICD, code)
    if not match or len(match[2]) <= 3:
        return (code,)
    head, rest = match[1] + match[2][:3], match[2][3:]
    parts = [p for p in (rest[:2], rest[2:4], rest[4:]) if p]
    return (head, *(f"SUB//{i}//{p}" for i, p in enumerate(parts, 1)))


def age_token(days: float) -> str:
    """Age in five-year steps.

    >>> age_token(67.4 * 365.25), age_token(200 * 365.25)
    ('AGE//65', 'AGE//100')
    """
    return f"AGE//{min(int(max(days, 0) / 365.25 // 5) * 5, 100)}"


def prefix_names(rows: Rows, subject: int, seconds: float) -> list[str]:
    """Demographics known at ``seconds``: recorded statics (sex), race if already recorded, age."""
    race_time, race = rows.race.get(subject, (np.inf, ""))
    birth = rows.birth.get(subject)
    return [
        *rows.static.get(subject, ["GENDER//UNKNOWN"])[:1],
        race if race_time <= seconds else "RACE//UNKNOWN",
        "AGE//UNKNOWN" if birth is None else age_token((seconds - birth) / 86400),
    ]


def fit(rows: Rows, choices: Choices) -> Vocabulary:
    """Vocabulary, value deciles and merges, from the training split only.

    Thresholds do not depend on the arm.
    """
    frame = pl.DataFrame({"code": rows.code, "value": rows.value})
    counts = (
        frame.group_by("code")
        .agg(pl.len().alias("n"), pl.col("value").is_not_nan().sum().alias("numeric"))
        .sort("code")
    )
    edges = {}
    numeric = counts.filter((pl.col("numeric") >= MIN_NUMERIC_COUNT) & (pl.col("n") >= MIN_CODE_COUNT))["code"]
    values = frame.filter(pl.col("value").is_not_nan() & pl.col("code").is_in(numeric.to_list()))
    for (code,), group in values.group_by("code"):
        edges[code] = np.unique(np.quantile(group["value"].to_numpy(), DECILES))

    names = ["[PAD]", "[BOS]", "[END]", "[UNK]", *(f"GAP//{i}" for i in range(len(BINS[choices.time])))]
    races = sorted({race for _, race in rows.race.values()} | {"RACE//UNKNOWN"})
    statics = sorted({s for codes in rows.static.values() for s in codes[:1]} | {"GENDER//UNKNOWN"})
    prefix = [*statics, *races, *(f"AGE//{a}" for a in range(0, 105, 5)), "AGE//UNKNOWN"]
    if choices.demographics != "none":
        names += [f"PREFIX//{p}" for p in prefix]

    if choices.vocabulary == "split":
        parts: dict[str, int] = {}
        for code, n in counts.select("code", "n").iter_rows():
            for part in split_code(code):
                parts[part] = parts.get(part, 0) + n
        codes = sorted(part for part, n in parts.items() if n >= MIN_CODE_COUNT)
    else:
        kept = counts.filter(pl.col("n") >= MIN_CODE_COUNT)["code"].to_list()
        if choices.vocabulary == "filtered":
            present = set(rows.code[ethos_keeps(rows, rank_labs(rows))].tolist())
            kept = [c for c in kept if c in present]
        codes = kept
    names += codes
    index = {name: i for i, name in enumerate(names)}
    parent = list(range(len(names)))
    if choices.numeric == "factorized":
        names += [f"Q{i}" for i in range(10)]
    else:
        for code in codes:
            for q in range(len(edges[code]) + 1 if code in edges else 0):
                names.append(f"{code}//Q{q}")
                parent.append(index[code])
    parent += list(range(len(parent), len(names)))
    where = {name: i for i, name in enumerate(names)}
    vocabulary = Vocabulary(names, np.array(parent), edges, {p: where.get(f"PREFIX//{p}", 3) for p in prefix})
    if choices.vocabulary == "bpe":
        learn_merges(encode(rows, vocabulary, replace(choices, demographics="none")), vocabulary, choices.merges)
    return vocabulary


def encode(rows: Rows, vocabulary: Vocabulary, choices: Choices, top_labs: set[str] | None = None) -> Stream:
    """The token stream of a split, patients one after the other, each between [BOS] and [END]."""
    keep = np.flatnonzero(kept_rows(rows, choices, top_labs or set()))
    subject, seconds = rows.subject[keep], rows.seconds[keep]
    index = {name: i for i, name in enumerate(vocabulary.names)}
    codes, inverse = np.unique(rows.code[keep].astype(str), return_inverse=True)

    # Code tokens (up to 4 with splitting), then the value token.
    parts = [split_code(c) if choices.vocabulary == "split" else (c,) for c in codes]
    ids = np.full((len(codes), 4), -1)
    for i, names in enumerate(parts):
        for j, name in enumerate(names):
            if name not in index:  # a rare code is [UNK]; a rare ending leaves its known ancestor
                break
            ids[i, j] = index[name]
        if ids[i, 0] < 0:
            ids[i, 0] = 3
    code_ids = ids[inverse]
    decile = np.full(len(keep), -1)
    for i, code in enumerate(codes):
        if code in vocabulary.edges and ids[i, 0] != 3:
            here = np.flatnonzero(inverse == i)
            v = rows.value[keep][here]
            decile[here] = np.where(np.isnan(v), -1, np.searchsorted(vocabulary.edges[code], v, side="right"))
    if choices.numeric == "factorized":
        value_ids = np.where(decile >= 0, index.get("Q0", 0) + decile, -1)
    else:
        first = np.array([index.get(f"{c}//Q0", -1) for c in codes])[inverse]
        code_ids[:, 0] = np.where((decile >= 0) & (first >= 0), first + decile, code_ids[:, 0])
        value_ids = np.full(len(keep), -1)

    # Gap tokens before the first row of every new timestamp.
    new_subject = np.r_[True, subject[1:] != subject[:-1]] if len(keep) else np.zeros(0, bool)
    gap = np.where(new_subject, 0.0, np.r_[0.0, np.diff(seconds)] if len(keep) else 0.0)
    lows = np.array(BINS[choices.time], dtype=float)
    bin_index = np.searchsorted(lows, gap, side="right") - 1
    has_gap = (gap > 0) & (bin_index >= 0)
    repeat = np.ones(len(keep), int)
    if REPEATS[choices.time]:
        repeat = np.where(gap >= lows[-1], np.maximum(1, np.round(gap / lows[-1])).astype(int), 1)
    gap_ids = np.where(has_gap, index["GAP//0"] + bin_index, -1)

    # Lay out the columns [gap, code parts, value] row by row and drop the empty slots.
    table = np.column_stack([gap_ids, code_ids, value_ids])
    kinds = np.broadcast_to(np.array([TIME, CODE, CODE, CODE, CODE, VALUE]), table.shape)
    times = np.ones(table.shape, int)
    times[:, 0] = repeat
    used = table >= 0
    times = times[used]
    row = np.broadcast_to(np.arange(len(keep))[:, None], table.shape)[used].repeat(times)
    token, kind = table[used].repeat(times), kinds[used].repeat(times)
    n_rows = np.broadcast_to(np.array([0, 1, 0, 0, 0, 0]), table.shape)[used].repeat(times)

    # [BOS], optional header and [END] around each patient.
    starts = np.flatnonzero(np.r_[True, subject[row][1:] != subject[row][:-1]]) if len(row) else np.zeros(0, int)
    ends = np.r_[starts[1:], len(row)]
    out: list[np.ndarray] = []
    for a, b in zip(starts, ends, strict=True):
        s, t0, t1 = subject[row[a]], seconds[row[a]], seconds[row[b - 1]]
        head = [1]
        if choices.demographics == "header":
            head += [vocabulary.prefix.get(n, 3) for n in prefix_names(rows, int(s), t0)]
        n = len(head)
        out.append(np.vstack([
            np.r_[head, token[a:b], 2], np.r_[[SPECIAL] * n, kind[a:b], SPECIAL], np.r_[[-1] * n, keep[row[a:b]], -1],
            np.r_[[0] * n, n_rows[a:b], 0], np.r_[[t0] * n, seconds[row[a:b]], t1], np.full(b - a + n + 1, s),
        ]))  # fmt: skip
    flat = np.hstack(out) if out else np.zeros((6, 0))
    stream = Stream(*(flat[i].astype(np.int64) for i in range(4)), flat[4], flat[5].astype(np.int64))
    return apply_merges(stream, vocabulary) if vocabulary.merges else stream


# ---- merging codes that occur together ------------------------------------------------------------------------


def _merge_mask(stream: Stream, a: int, b: int) -> np.ndarray:
    """Positions where ``a b`` becomes one token: adjacent, same patient and timestamp, no overlaps (left to right)."""
    left = (stream.token[:-1] == a) & (stream.token[1:] == b) & _joinable(stream)
    if a == b:  # in a run of matches take every other one
        position = np.arange(len(left))
        start = np.maximum.accumulate(np.where(left & ~np.r_[False, left[:-1]], position, 0))
        left &= (position - start) % 2 == 0
    return left


def _joinable(stream: Stream) -> np.ndarray:
    clinical = stream.kind <= VALUE
    return (
        clinical[:-1] & clinical[1:]
        & (stream.subject[:-1] == stream.subject[1:]) & (stream.seconds[:-1] == stream.seconds[1:])
        & (stream.token[:-1] != 3) & (stream.token[1:] != 3)
    )  # fmt: skip


def _merge(stream: Stream, a: int, b: int, new: int) -> Stream:
    at = np.flatnonzero(_merge_mask(stream, a, b))
    token, n_rows = stream.token.copy(), stream.n_rows.copy()
    token[at] = new
    n_rows[at] += stream.n_rows[at + 1]
    keep = np.ones(len(token), bool)
    keep[at + 1] = False
    return Stream(
        token[keep],
        stream.kind[keep],
        stream.row[keep],
        n_rows[keep],
        stream.seconds[keep],
        stream.subject[keep],
    )


def learn_merges(stream: Stream, vocabulary: Vocabulary, n: int) -> None:
    """Byte-pair-encoding on the training stream, only inside one timestamp."""
    for _ in range(n):
        ok = _joinable(stream)
        size = len(vocabulary.names)
        pairs = stream.token[:-1][ok] * size + stream.token[1:][ok]
        if not len(pairs):
            break
        counts = np.bincount(np.unique(pairs, return_inverse=True)[1])
        best = int(counts.argmax())
        if counts[best] < MIN_CODE_COUNT:
            break
        a, b = divmod(int(np.unique(pairs)[best]), size)
        vocabulary.names.append(f"{vocabulary.names[a]} + {vocabulary.names[b]}")
        vocabulary.merges.append((a, b))
        stream = _merge(stream, a, b, size)
    vocabulary.parent = np.r_[vocabulary.parent, np.arange(len(vocabulary.parent), len(vocabulary.names))]


def apply_merges(stream: Stream, vocabulary: Vocabulary) -> Stream:
    first = len(vocabulary.names) - len(vocabulary.merges)
    for i, (a, b) in enumerate(vocabulary.merges):
        stream = _merge(stream, a, b, first + i)
    return stream
