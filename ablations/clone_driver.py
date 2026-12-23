"""Run one step of an unmodified clone with an arm's runtime overrides.

Usage, with the clone's own interpreter::

    <clone>/.venv/bin/python clone_driver.py ethos '{"time_bins": "curiosity"}' preprocess_data --profile ...

Everything after the JSON goes to the clone's own command line. Overrides replace module attributes in this process,
so the clone's files stay as they are. Pass the same JSON to every step of a run: decoding must know the bins the
tokenizer used. An override a clone does not support is an error, never ignored.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from prefixes import AGE_BINS, patch_curiosity_windows
from timebins import BINS

SIX_MONTHS = 180 * 86400


def _names(bins: list[float]) -> list[str]:
    return [f"{int(low)}s" for low in bins]


# ---- ETHOS -------------------------------------------------------------------------------------------------


def patch_ethos(patch: dict) -> None:
    from ethos_meds import _ops, _tokenizer

    if "time_bins" in patch:
        # The last bin repeats in ETHOS, so MEDS-EIC-AR's bins above six months collapse into it.
        lows = [b for b in BINS[patch["time_bins"]] if 0 < b < SIX_MONTHS] + [SIX_MONTHS]
        if BINS[patch["time_bins"]][0] == 0:  # "<1 min": any positive gap
            lows = [1e-6, *lows]
        spec = {
            f"GAP//{name}": {"microseconds": round(low * 1e6)} for name, low in zip(_names(lows), lows, strict=True)
        }
        # In place: _decoding derives its tables from these dictionaries when it is imported.
        _tokenizer.TIME_INTERVALS_SPEC.clear()
        _tokenizer.TIME_INTERVALS_SPEC.update(spec)
        _tokenizer.INTERVAL_LOWER_US.clear()
        _tokenizer.INTERVAL_LOWER_US.update({k: v["microseconds"] for k, v in spec.items()})
        _tokenizer.NON_EVENT_TOKENS = frozenset(spec) | {"TIMELINE_END"}

    if "prompt_tokens" in patch:
        from ethos_meds import _generation

        build = _generation.PromptBuilder.__init__

        def shorter_prompt(self, split_dir, n_positions):
            """History plus demographics at the start of generation; the window still fills up to ``n_positions``."""
            build(self, split_dir, n_positions)
            self.window = min(self.window, patch["prompt_tokens"] - self.dataset.context_size)

        _generation.PromptBuilder.__init__ = shorter_prompt

    if patch.get("statics") in ("none", "age"):
        keep = {_tokenizer.BIRTH} if patch["statics"] == "age" else set()
        prefixes, codes = _tokenizer.Tokenizer.static_prefixes_of, _tokenizer.Tokenizer.static_codes_of
        _tokenizer.Tokenizer.static_prefixes_of = lambda self, df: prefixes(self, df) & keep
        _tokenizer.Tokenizer.static_codes_of = lambda self, df: codes(self, df) & keep

    if patch.get("numeric") == "fused":
        import polars as pl

        def fuse(df, op, ctx):
            """``[LAB//X, Q3]`` of one source row becomes ``[LAB//X//Q3]``."""
            decile = pl.col("code").str.contains(r"^Q\d+$")
            attached = (decile & (pl.col(_ops.SRC) == pl.col(_ops.SRC).shift(1))).fill_null(False)
            return (
                df.with_columns(attached.alias("_attached"))
                .with_columns((~pl.col("_attached")).cum_sum().alias("_token"))
                # All of a row's deciles: a blood pressure has two.
                .with_columns(pl.col("code").str.join("//").over("_token").alias("code"))
                .filter(~pl.col("_attached"))
                .drop("_attached", "_token")
            )

        _ops.OPS["fuse"] = fuse
        load = _tokenizer.TokenizationSpec.load.__func__

        def load_with_fuse(cls, path):
            spec = load(cls, path)
            return replace(spec, ops=(*spec.ops, {"op": "fuse"}))

        _tokenizer.TokenizationSpec.load = classmethod(load_with_fuse)


# ---- Curiosity ---------------------------------------------------------------------------------------------

FUSED = "FUSED//"


def patch_curiosity(patch: dict) -> None:
    from curiosity_meds import _tokenizer as t

    if "time_bins" in patch:
        lows = [b for b in BINS[patch["time_bins"]] if 0 < b < SIX_MONTHS] + [SIX_MONTHS]
        if BINS[patch["time_bins"]][0] == 0:
            lows = [1e-6, *lows]
        t.TIME_BUCKETS = tuple(
            (f"{name}+", low, high) for name, low, high in zip(_names(lows[:-1]), lows[:-1], lows[1:], strict=True)
        )

    if patch.get("statics") == "none":
        events = t._Vocabulary.events

        def without_statics(self, frame, race, config):
            import polars as pl

            rows, subjects = events(self, frame, race, config)
            blank = {
                "static": pl.lit([], dtype=pl.List(pl.Int32)),
                "race": pl.lit(None, dtype=pl.Int32),
                "race_time": pl.lit(None, dtype=pl.Datetime("us")),
                "birth": pl.lit(None, dtype=pl.Datetime("us")),
            }
            return rows, subjects.with_columns(**blank)

        t._Vocabulary.events = without_statics

    if patch.get("statics") == "window":
        patch_curiosity_windows()

    if patch.get("numeric") == "fused":
        _fuse_curiosity(t)


def _fuse_curiosity(t) -> None:
    """One token per (code, value bucket) seen in training, instead of a code token and a shared bucket token."""
    import polars as pl

    vocabulary = t._Vocabulary
    fit, events, decode = vocabulary.fit.__func__, vocabulary.events, vocabulary.decode

    def pairs(self) -> dict[tuple[int, int], int]:
        ids, out = self.ids, {}
        for token, index in ids.items():
            if token.startswith(FUSED):
                bucket, code = token[len(FUSED) :].split("//", 1)
                out[ids[f"CODE//{code}"], ids[f"LABQ//{bucket}"]] = index
        return out

    def fit_fused(cls, train, config, race, hierarchy=()):
        base = fit(cls, train, config, race, hierarchy)
        q = len(t.LAB_LEVELS)
        cuts = pl.LazyFrame(
            {
                "code": list(base.quantiles),
                **{f"q{i}": [e[i + 1] for e in base.quantiles.values()] for i in range(q)},
            }
        )
        bucket = 1 + pl.sum_horizontal([(pl.col("numeric_value") > pl.col(f"q{i}")).cast(pl.Int32) for i in range(q)])
        seen = (
            t._event_columns(train)
            .filter(t._numeric())
            .join(cuts, on="code")
            .select("code", bucket.alias("bucket"))
            .unique()
            .collect()
            .sort("code", "bucket")
        )
        known = {token for token in base.tokens if token.startswith("CODE//")}
        fused = [f"{FUSED}{b}//{c}" for c, b in seen.iter_rows() if f"CODE//{c}" in known]
        return replace(base, tokens=(*base.tokens, *fused))

    def events_fused(self, frame, race, config):
        rows, subjects = events(self, frame, race, config)
        table = pairs(self)

        def fuse(tokens: list[int]) -> list[int]:
            return (
                [table[tokens[0], tokens[1]], *tokens[2:]]
                if (len(tokens) > 1 and (tokens[0], tokens[1]) in table)
                else tokens
            )

        lists = [fuse(tokens) for tokens in rows["tokens"].to_list()]
        return rows.with_columns(pl.Series("tokens", lists, dtype=pl.List(pl.Int32))), subjects

    def decode_fused(self, tokens, prediction_time, uniforms):
        back = {fused: pair for pair, fused in pairs(self).items()}
        flat, draws = [], []
        for token, u in zip(tokens, uniforms, strict=True):
            for part in back.get(token, (token,)):
                flat.append(part)
                draws.append(u)
        return decode(self, flat, prediction_time, draws)

    vocabulary.fit = classmethod(fit_fused)
    vocabulary.events = events_fused
    vocabulary.decode = decode_fused


# ---- MEDS-EIC-AR -------------------------------------------------------------------------------------------


def patch_meicar(patch: dict) -> None:
    import eic_ar.eic_ar as wrapper

    run = wrapper._run_upstream_hydra

    def run_with_overrides(entry_point, overrides, seed):
        extra = []
        if entry_point == "pretrain":
            steps = int(next(o for o in overrides if o.startswith("trainer.max_steps=")).split("=")[1])
            every = max(1, steps // int(patch.get("evaluations", 1)))
            # A budget run: no early stopping, evaluation counted in steps instead of fifths of an epoch.
            extra += [
                "~trainer.callbacks.early_stopping",
                "trainer.check_val_every_n_epoch=null",
                f"trainer.val_check_interval={every}",
                f"trainer.log_every_n_steps={max(1, steps // 20)}",
            ]
        if patch.get("statics") == "prefix":
            extra.append("datamodule.config.static_inclusion_mode=PREPEND")
        if "age_token" in patch:
            extra += [
                f"datamodule.config.age_token_mode={patch['age_token'].upper()}",
                f"datamodule.config.n_age_bins={AGE_BINS}",
            ]
        if entry_point == "generate_trajectories" and "rolling_context" in patch:
            extra.append(f"rolling_generation.rolling_context_size={patch['rolling_context']}")
        run(entry_point, [*overrides, *extra], seed)

    wrapper._run_upstream_hydra = run_with_overrides
    if patch.get("statics") == "prefix" or "age_token" in patch:
        _pin_while_generating(wrapper)

    if "time_bins" in patch:
        _meicar_time_bins(wrapper, patch["time_bins"])


def _pin_while_generating(wrapper) -> None:
    """The wrapper generates in its own process, ``python -c CODE``: load the override there first."""
    original = wrapper.subprocess.run

    def run(command, *args, **kwargs):
        if len(command) > 2 and command[1] == "-c" and "generate_trajectories" in command[2]:
            load = (
                f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
                "import prefixes; prefixes.pin_meicar_prefix(); "
            )
            command = [*command[:2], load + command[2], *command[3:]]
        return original(command, *args, **kwargs)

    wrapper.subprocess.run = run


def _meicar_time_bins(wrapper, name: str) -> None:
    """MEICAR_process_data reads its pipeline from the installed package; point it at a copy with other bins.

    MEDS-EIC-AR puts a token on every gap and never repeats one, so a coarser set of bins keeps both rules: gaps
    below the first bound share one token, and so do gaps above the last.
    """
    from importlib.resources import files

    import yaml

    source = files("MEDS_EIC_AR") / "preprocessing" / "configs"
    document = yaml.safe_load((source / "_data.yaml").read_text())
    year = 365.25 * 86400
    bins = {f"from_{int(low)}s": low / year for low in BINS[name] if low > 0}
    document["stages"][-1]["bin_numeric_values"]["custom_bins"]["TIMELINE//DELTA//years"] = bins
    directory = Path(tempfile.mkdtemp(prefix="meicar_bins_"))
    for path in source.iterdir():
        if path.name.endswith(".yaml"):
            (directory / path.name).write_text(path.read_text())
    (directory / "_data.yaml").write_text(yaml.safe_dump(document, sort_keys=False))
    code = (
        "import sys; from pathlib import Path; import MEDS_EIC_AR.preprocessing.__main__ as m; "
        f"m.CONFIGS = Path({str(directory)!r}); m.process_data()"
    )
    script = directory / "MEICAR_process_data"
    script.write_text(f"#!{sys.executable}\n{code}\n")
    script.chmod(0o755)
    original = wrapper.subprocess.run

    def run(command, *args, **kwargs):
        if command and str(command[0]).endswith("MEICAR_process_data"):
            command = [str(script), *command[1:]]
        return original(command, *args, **kwargs)

    wrapper.subprocess = type("subprocess", (), {**vars(wrapper.subprocess), "run": staticmethod(run)})


SUPPORTED = {
    "ethos": {"time_bins", "statics", "numeric", "prompt_tokens"},
    "curiosity": {"time_bins", "statics", "numeric"},
    "meicar": {"time_bins", "statics", "age_token", "evaluations", "rolling_context"},
}


def main() -> None:
    model, patch, sys.argv[1:] = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3:]
    unknown = set(patch) - SUPPORTED[model]
    if unknown:
        raise SystemExit(f"{model} has no override for {sorted(unknown)}")
    if patch.get("statics") not in {
        None,
        *{"ethos": ("none", "age"), "curiosity": ("none", "window"), "meicar": ("prefix",)}[model],
    }:
        raise SystemExit(f"{model} does not support statics={patch['statics']}")
    if patch.get("age_token") not in {None, "quantized"}:
        raise SystemExit(f"{model} does not support age_token={patch['age_token']}")
    os.environ["ABLATION_PATCH"] = json.dumps(patch, sort_keys=True)
    {"ethos": patch_ethos, "curiosity": patch_curiosity, "meicar": patch_meicar}[model](patch)
    if model == "ethos":
        from ethos_meds.__main__ import main as cli
    elif model == "curiosity":
        from curiosity_meds.__main__ import main as cli
    else:
        from eic_ar.__main__ import main as cli
    sys.exit(cli())


if __name__ == "__main__":
    main()
