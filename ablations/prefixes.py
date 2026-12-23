"""Demographics that stay in front of every window, for two clones that do not do this themselves.

* MEDS-EIC-AR: static codes (``static_inclusion_mode=PREPEND``) or an age token (``age_token_mode``, from the
  ``feature/age-features`` branch of meds-torch-data) open each training window. While generating, MEDS-EIC-AR
  slides its window and would drop them, so ``pin_meicar_prefix`` keeps them in front.
* Curiosity: the demographics open each record only. ``patch_curiosity_windows`` puts them in front of every
  window that starts inside a record, with the age and year of the first event in that window.

In both, the prefix takes the place of the oldest tokens, so windows and prompts keep their length.
"""

from __future__ import annotations

import numpy as np

# ---- MEDS-EIC-AR -------------------------------------------------------------------------------------------


def repin(window, start: int, prefix, first):
    """``window`` (rows x width, starting at column ``start`` of the full sequence) with each row's prefix in front.

    Row ``r`` of the full sequence holds its prefix ``prefix[r]`` (a list of ids) from column ``first[r]`` on.
    Rows whose window still starts at or before their prefix are returned as they are.
    """
    out = window.clone()
    for r, ids in enumerate(prefix):
        if ids and start > first[r]:
            out[r, : len(ids)] = out.new_tensor(ids)
    return out


def pin_meicar_prefix() -> None:
    """Runs inside the clone's generation process, before ``generate_trajectories``."""
    import torch
    from MEDS_EIC_AR.model.model import Model

    rolling, chunk = Model._rolling_generate, Model._generate_chunk

    def rolling_with_prefix(self, batch, **kwargs):
        mask = torch.zeros_like(batch.code, dtype=torch.bool)
        for name in ("static_mask", "time_derived_mask"):
            if getattr(batch, name, None) is not None:
                mask |= getattr(batch, name).to(mask.device)
        mask &= batch.code != batch.PAD_INDEX
        self._pin = {
            "prefix": [row[m].tolist() for row, m in zip(batch.code, mask, strict=True)],
            "first": (batch.code != batch.PAD_INDEX).long().argmax(1).tolist(),
            "alive": list(range(batch.code.shape[0])),
            "total": batch.code.shape[1],
            # The age token is input only: it is never a training target, so it must not be sampled.
            "never": _age_codes(self, batch),
        }
        try:
            return rolling(self, batch, **kwargs)
        finally:
            self._pin = None

    def chunk_with_prefix(self, input_ids, *, attention_mask, max_new_tokens, pad_id, do_sample, **kwargs):
        pin = getattr(self, "_pin", None)
        if pin is None:
            raise RuntimeError("the pinned prefix needs rolling generation (max_new_tokens)")
        if type(self._backend).__name__ != "HFBackend":
            raise RuntimeError("the pinned prefix is only implemented for the HF backend")
        rows = pin["alive"]
        prefix, first = [pin["prefix"][r] for r in rows], [pin["first"][r] for r in rows]
        input_ids = repin(input_ids, pin["total"] - input_ids.shape[1], prefix, first)
        if pin["never"]:
            kwargs["suppress_tokens"] = pin["never"]
        new = chunk(
            self,
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            pad_id=pad_id,
            do_sample=do_sample,
            **kwargs,
        )
        ended = (new == self.HF_model.config.eos_token_id).any(1).tolist()
        pin["alive"] = [r for r, e in zip(rows, ended, strict=True) if not e]
        pin["total"] += new.shape[1]
        return new

    Model._rolling_generate, Model._generate_chunk = rolling_with_prefix, chunk_with_prefix


AGE_BINS = 10


def _age_codes(model, batch) -> list[int]:
    mask = getattr(batch, "time_derived_mask", None)
    if mask is None:
        return []
    # Time-derived codes sit after the tokenized vocabulary: one per age bin and one for an unknown age.
    return list(range(model.vocab_size - AGE_BINS - 1, model.vocab_size))


# ---- Curiosity ---------------------------------------------------------------------------------------------


def window_starts(offsets, headers, length: int) -> list[tuple[int, int]]:
    """Cut concatenated records into windows of ``length`` tokens that all start with a header.

    ``offsets`` are the record boundaries in the stream and ``headers`` the header length of each record. Returns
    ``(record, position)`` per window. A window that starts at ``position`` 0 of a record holds the next ``length``
    tokens; one that starts inside a record holds that record's header and the next ``length - header`` tokens. A
    window never starts inside a header: it moves back to the start of the record.
    """
    out, cursor, record, total = [], 0, 0, int(offsets[-1])
    while cursor < total:
        while offsets[record + 1] <= cursor:
            record += 1
        inside = cursor - int(offsets[record])
        if inside < headers[record]:
            cursor, inside = int(offsets[record]), 0
        out.append((record, inside))
        cursor += length if inside == 0 else length - int(headers[record])
    return out


def patch_curiosity_windows() -> None:
    import curiosity_meds._model as m
    import curiosity_meds._tokenizer as t
    import curiosity_meds.curiosity_meds as c
    import polars as pl

    sequences = t._Vocabulary.sequences
    prompts: dict = {}

    def described(vocabulary, events, subjects, cutoffs=None):
        """The clone's own sequences, with each sequence's header length and each token's age and year ids."""
        out = sequences(vocabulary, events, subjects, cutoffs)
        # The same call with every event's tokens replaced by that event's row number: it shows which event, and so
        # which time, each position belongs to, without repeating the clone's rules.
        base = len(vocabulary.tokens)
        marked = events.with_row_index("_row").with_columns(
            (pl.col("_row").cast(pl.Int32) + base).repeat_by(pl.col("tokens").list.len()).alias("tokens")
        )
        marks = sequences(vocabulary, marked.drop("_row"), subjects, cutoffs)
        if not (out["tokens"].list.len() == marks["tokens"].list.len()).all():
            raise RuntimeError("the marked sequences do not line up with the clone's")
        times = events["time"].dt.epoch("us").to_numpy()
        births = dict(subjects.select("subject_id", pl.col("birth").dt.epoch("us")).iter_rows())
        ids = vocabulary.ids
        years = sorted(token for token in ids if token.startswith("YEAR//"))
        headers, ages, year_ids = [], [], []
        for subject, row in zip(marks["subject_id"].to_list(), marks["tokens"], strict=True):
            row = row.to_numpy()
            events_at = np.flatnonzero(row >= base)
            header = int(events_at[0]) if len(events_at) else len(row)
            headers.append(header)
            if not len(events_at):
                ages.append(np.full(len(row), -1, np.int32))
                year_ids.append(np.full(len(row), -1, np.int32))
                continue
            # A gap token belongs to the event after it; trailing gap tokens to the last event.
            following = np.searchsorted(events_at, np.arange(len(row))).clip(max=len(events_at) - 1)
            when = times[row[events_at[following]] - base]
            birth = births.get(subject)
            unique, back = np.unique(when, return_inverse=True)
            age = [-1 if birth is None else ids[t.age_token((w - birth) / 86400e6)] for w in unique.tolist()]
            year = []
            for value in unique.astype("datetime64[us]").astype("datetime64[Y]").astype(int) + 1970:
                token = t.year_token(int(value))
                near = (years[0] if token < years[0] else years[-1]) if years else None
                year.append(ids.get(token, ids.get(near, -1)))
            ages.append(np.array(age, np.int32)[back])
            year_ids.append(np.array(year, np.int32)[back])
        return out, headers, ages, year_ids

    def sequences_for_prompts(self, events, subjects, cutoffs=None):
        if cutoffs is None:
            return sequences(self, events, subjects, cutoffs)
        out, headers, ages, year_ids = described(self, events, subjects, cutoffs)
        prompts.update(rows=[], kinds=_kinds(self))
        for tokens, header, age, year in zip(out["tokens"].to_list(), headers, ages, year_ids, strict=True):
            prompts["rows"].append((tokens, header, age, year))
        return out

    def training_sequences(vocabulary, data, split):
        tokens, lengths, headers, ages, year_ids = [], [], [], [], []
        for shard in sorted((data / "events" / split).rglob("*.parquet")):
            subjects = pl.read_parquet(data / "subjects" / split / shard.relative_to(data / "events" / split))
            out, h, a, y = described(vocabulary, pl.read_parquet(shard), subjects)
            tokens += [np.asarray(row, np.int32) for row in out["tokens"].to_list()]
            headers, ages, year_ids = headers + h, ages + a, year_ids + y
        lengths = np.array([len(row) for row in tokens], dtype=np.int64)
        result = m.Sequences.from_parts(tokens, [lengths])
        result.headers, result.kinds = np.array(headers, np.int64), _kinds(vocabulary)
        result.ages = np.concatenate(ages) if ages else np.empty(0, np.int32)
        result.years = np.concatenate(year_ids) if year_ids else np.empty(0, np.int32)
        return result

    def plan(s, length, order=None):
        order = np.arange(len(s)) if order is None else np.asarray(order)
        sizes = np.diff(s.offsets)[order]
        return order, window_starts(np.concatenate([[0], np.cumsum(sizes)]), s.headers[order], length)

    def pack(s, pad_id, length, order=None):
        order, windows = plan(s, length, order)
        stream = np.concatenate([s[i] for i in order]) if len(order) else np.empty(0, np.int32)
        begins = np.concatenate([[0], np.cumsum(np.diff(s.offsets)[order])])
        out = np.full((len(windows), length), pad_id, dtype=s.tokens.dtype)
        for row, (record, inside) in zip(out, windows, strict=True):
            at, used = int(begins[record]) + inside, 0
            if inside:
                first = int(s.offsets[order[record]])
                header = s.tokens[first : first + s.headers[order[record]]]
                row[: len(header)] = dated(header, s.ages[first + inside], s.years[first + inside], s.kinds)
                used = len(header)
            piece = stream[at : at + length - used]
            row[used : used + len(piece)] = piece
        return out

    generate_rows, attempt = m._generate_rows, m._attempt
    current: dict = {}

    def rows_with_header(model, sequences_, seeds, rows, *rest):
        if len(sequences_) != len(prompts["rows"]):
            raise RuntimeError("the prompts are not the ones just built")
        current["rows"] = rows
        return generate_rows(model, sequences_, seeds, rows, *rest)

    def attempt_with_header(model, buffer, starts, part, begin, end, step0, *rest):
        longest, saved = end - step0, []
        for r in part.tolist():
            tokens, header, ages, years = prompts["rows"][current["rows"][r][0]]
            index = len(tokens) - (longest - begin)  # place of the window's first token in the whole history
            if index <= 0 or header == 0:
                continue  # the window still opens with the record's own header
            at = min(index + header, len(tokens) - 1)  # past the history: the age at the prediction time
            ids = dated(np.array(tokens[:header]), ages[at], years[at], prompts["kinds"])
            saved.append((r, buffer[r, begin : begin + header].clone()))
            buffer[r, begin : begin + header] = buffer.new_tensor(ids)
        attempt(model, buffer, starts, part, begin, end, step0, *rest)
        for r, old in saved:
            buffer[r, begin : begin + len(old)] = old

    def no_sglang(*_, **__):
        raise RuntimeError("statics=window is only implemented for the hf generation backend")

    t._Vocabulary.sequences = sequences_for_prompts
    c._training_sequences = training_sequences
    m._windows, m._pack = lambda s, length: len(plan(s, length)[1]), pack
    m._generate_rows, m._attempt = rows_with_header, attempt_with_header
    import curiosity_meds._sglang as sglang

    sglang.generate_many = no_sglang


def _kinds(vocabulary) -> tuple[frozenset, frozenset]:
    ids = vocabulary.ids
    return tuple(frozenset(i for t, i in ids.items() if t.startswith(kind)) for kind in ("AGE//", "YEAR//"))


def dated(header, age: int, year: int, kinds) -> np.ndarray:
    """``header`` with its age and year tokens replaced (a header without one stays without it)."""
    out = np.array(header)
    for ids, new in zip(kinds, (age, year), strict=True):
        if new >= 0:
            out[np.isin(out, list(ids))] = new
    return out
