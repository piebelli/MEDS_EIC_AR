"""Train and score one common-ground arm at a fixed FLOP budget.

    python common_run.py --meds MEDS_DIR --out results.jsonl --arm base --budget 1e12 [--seed 0] [--set time=ethos ...]

Scores are bits on the tuning split, over the clinical rows every arm can express (``shared``), split into what
happened (code) and how much (value). The bits spent on gap tokens are reported apart: coarser bins say less, so they
are cheaper by construction. Each row is scored once, in windows that advance by half a context.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np
import torch

from common_tokens import (
    CODE,
    TIME,
    VALUE,
    Choices,
    Stream,
    encode,
    ethos_keeps,
    fit,
    kept_rows,
    prefix_names,
    rank_labs,
    read_split,
)
from flops import budget_steps, flops_per_token

ARMS = {
    "base": {},
    "demographics_header": {"demographics": "header"},
    "demographics_window": {"demographics": "window"},
    "context_1024": {"context": 1024},
    "context_2048": {"context": 2048},
    "vocab_filtered": {"vocabulary": "filtered"},
    "vocab_split": {"vocabulary": "split"},
    "vocab_bpe": {"vocabulary": "bpe"},
    "numeric_factorized": {"numeric": "factorized"},
    "time_ethos": {"time": "ethos"},
    "time_curiosity": {"time": "curiosity"},
    "windows_stream": {"windows": "stream"},
    "windows_packed": {"windows": "packed"},
    "windows_packed_shuffled": {"windows": "packed_shuffled"},
    "backbone_gpt2": {"backbone": "gpt2"},
    "backbone_qwen2": {"backbone": "qwen2"},
    "downsample_6h": {"downsample_hours": 6.0},
}
FLOP_MODEL = {"llama": "meicar", "qwen2": "curiosity", "gpt2": "ethos"}


def build(choices: Choices, vocab: int, hidden: int, layers: int):
    from transformers import (
        GPT2Config,
        GPT2LMHeadModel,
        LlamaConfig,
        LlamaForCausalLM,
        Qwen2Config,
        Qwen2ForCausalLM,
    )

    heads = hidden // 64
    if choices.backbone == "gpt2":
        return GPT2LMHeadModel(
            GPT2Config(
                vocab_size=vocab,
                n_positions=choices.context,
                n_embd=hidden,
                n_layer=layers,
                n_head=heads,
                resid_pdrop=0,
                embd_pdrop=0,
                attn_pdrop=0,
                bos_token_id=1,
                eos_token_id=2,
            )
        )
    kind, model = (LlamaConfig, LlamaForCausalLM) if choices.backbone == "llama" else (Qwen2Config, Qwen2ForCausalLM)
    return model(
        kind(
            vocab_size=vocab,
            hidden_size=hidden,
            intermediate_size=4 * hidden,
            num_hidden_layers=layers,
            num_attention_heads=heads,
            num_key_value_heads=heads,
            max_position_embeddings=choices.context,
            tie_word_embeddings=choices.backbone == "qwen2",
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
    )


class Windows:
    """Training windows of one arm: ``batch(n)`` gives ``n`` windows of exactly ``context`` tokens."""

    def __init__(self, stream: Stream, rows, vocabulary, choices: Choices, seed: int):
        self.stream, self.rows, self.vocabulary, self.choices = stream, rows, vocabulary, choices
        self.rng = np.random.default_rng(seed)
        self.starts = np.flatnonzero(np.r_[True, stream.subject[1:] != stream.subject[:-1]])
        self.ends = np.r_[self.starts[1:], len(stream.token)]
        self.pending = np.zeros(0, np.int64)
        self.body = choices.context - (3 if choices.demographics == "window" else 0)

    def prefix(self, position: int) -> list[int]:
        if self.choices.demographics != "window":
            return []
        s = self.stream
        names = prefix_names(self.rows, int(s.subject[position]), float(s.seconds[position]))
        return [self.vocabulary.prefix.get(n, 3) for n in names]

    def _patient(self) -> np.ndarray:
        """A random window of a random patient, padded if the record is shorter (MEDS-EIC-AR)."""
        i = self.rng.integers(len(self.starts))
        a, b = self.starts[i], self.ends[i]
        start = a + self.rng.integers(max(1, b - a - self.body + 1))
        return np.r_[self.prefix(start), self.stream.token[start : min(b, start + self.body)]]

    def _stream(self) -> np.ndarray:
        """A window from anywhere in the concatenated patients, so it can cross into the next one (ETHOS)."""
        start = self.rng.integers(len(self.stream.token) - self.body)
        return np.r_[self.prefix(start), self.stream.token[start : start + self.body]]

    def _packed_shuffled(self) -> np.ndarray:
        """The same windows as ``_packed``, in random order, so a step does not hold one patient's neighbours."""
        if not len(self.pending):
            order = self.rng.permutation(len(self.starts))
            tokens = np.concatenate([np.arange(self.starts[i], self.ends[i]) for i in order])
            windows = tokens[: len(tokens) // self.body * self.body].reshape(-1, self.body)
            self.pending = windows[self.rng.permutation(len(windows))].ravel()
        take, self.pending = self.pending[: self.body], self.pending[self.body :]
        return np.r_[self.prefix(take[0]), self.stream.token[take]]

    def _packed(self) -> np.ndarray:
        """Consecutive windows of the shuffled, concatenated patients (Curiosity, which does not shuffle windows)."""
        while len(self.pending) < self.body:
            order = self.rng.permutation(len(self.starts))
            self.pending = np.concatenate([self.pending, *(np.arange(self.starts[i], self.ends[i]) for i in order)])
        take, self.pending = self.pending[: self.body], self.pending[self.body :]
        return np.r_[self.prefix(take[0]), self.stream.token[take]]

    def batch(self, n: int) -> torch.Tensor:
        out = np.zeros((n, self.choices.context), np.int64)
        for k in range(n):
            window = {
                "patient": self._patient,
                "stream": self._stream,
                "packed": self._packed,
                "packed_shuffled": self._packed_shuffled,
            }[self.choices.windows]()
            out[k, : len(window)] = window
        return torch.from_numpy(out)


@torch.no_grad()
def token_bits(
    model, windows: Windows, batch_size: int, allowed: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Bits of every token of the stream given at least half a context of its past, and the part that is its code.

    With fused values, P(code) is the sum over the code's value tokens, so a fused token splits exactly into code bits
    and value bits, as the two tokens of the factorized form do. ``allowed``: probabilities renormalized over these
    tokens only, to compare with a model whose vocabulary has no others.
    """
    s, body = windows.stream, windows.body
    total, code = np.full(len(s.token), np.nan), np.full(len(s.token), np.nan)
    parent = torch.from_numpy(windows.vocabulary.parent)
    jobs = []
    for a, b in zip(windows.starts, windows.ends, strict=True):
        start = a
        while True:
            first = start + 1 if start == a else start + body // 2
            stop = min(b, start + body)
            if first < stop:
                jobs.append((start, first, stop))
            if stop >= b:
                break
            start += body - body // 2
    model.eval()
    for i in range(0, len(jobs), batch_size):
        chunk = jobs[i : i + batch_size]
        ids, shift = np.zeros((len(chunk), windows.choices.context), np.int64), []
        for k, (start, _, stop) in enumerate(chunk):
            window = np.r_[windows.prefix(start), s.token[start:stop]]
            ids[k, : len(window)] = window
            shift.append(len(window) - (stop - start))
        logits = model(input_ids=torch.from_numpy(ids)).logits.float()
        if allowed is not None:
            logits[..., torch.from_numpy(~allowed)] = -torch.inf
        logp = torch.log_softmax(logits, -1)
        for k, (start, first, stop) in enumerate(chunk):
            here = logp[k, first - start + shift[k] - 1 : stop - start + shift[k] - 1]
            target = torch.from_numpy(s.token[first:stop])
            total[first:stop] = -here.gather(1, target[:, None])[:, 0].numpy() / math.log(2)
            group = parent[target]
            grouped = torch.zeros(len(target), len(parent)).index_add_(1, parent, here.exp())
            code[first:stop] = -grouped.gather(1, group[:, None])[:, 0].clamp_min(1e-30).log2().numpy()
    return total, code


def train(model, windows: Windows, *, steps: int, sequences: int, lr: float, micro: int) -> list[float]:
    decay = [p for p in model.parameters() if p.dim() > 1]
    other = [p for p in model.parameters() if p.dim() <= 1]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}], lr=lr
    )
    warmup, losses = max(1, round(0.1 * steps)), []
    model.train()
    for step in range(steps):
        progress = max(0, step - warmup) / max(1, steps - warmup)
        scale = (step + 1) / warmup if step < warmup else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = lr * scale
        batch = windows.batch(sequences)
        for part in batch.split(micro):
            loss = model(input_ids=part, labels=part.masked_fill(part == 0, -100)).loss * len(part) / sequences
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()) * sequences / len(part))
    return losses


def score(
    stream: Stream, total: np.ndarray, code: np.ndarray, shared: dict[str, np.ndarray], subjects: np.ndarray
) -> dict:
    """Bits and rows per patient, so that arms can be compared on the same patients.

    ``shared``: named sets of rows. Empty when tokens cover several rows (merging), where only the total over all rows
    (``bits_all``) means something.
    """
    known = ~np.isnan(total)
    clinical = known & (stream.kind <= VALUE)
    where = {s: i for i, s in enumerate(subjects)}
    who = np.array([where[s] for s in stream.subject])

    def per_subject(mask, x):
        return np.bincount(who[mask], x[mask], len(subjects)).tolist()

    out = {
        "subjects": len(subjects),
        "rows_all": per_subject(clinical, stream.n_rows),
        "bits_all": per_subject(clinical, total),
        "time_bits": per_subject(known & (stream.kind == TIME), total),
    }
    for name, mask in shared.items():
        here = clinical & mask[np.maximum(stream.row, 0)]
        out[f"rows_{name}"] = per_subject(here, stream.n_rows)
        out[f"code_bits_{name}"] = per_subject(here, np.where(stream.kind == CODE, code, 0.0))
        out[f"value_bits_{name}"] = per_subject(here, np.where(stream.kind == CODE, total - code, total))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", nargs="+", default=["base"], choices=[*ARMS, "all"])
    parser.add_argument("--set", nargs="*", default=[], help="extra choices, field=value, on top of every arm")
    parser.add_argument("--budget", type=float, default=1e12)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--lr", type=float, nargs="+", default=[3e-3])
    parser.add_argument("--seed", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="the protocol: every rate at the first seed, the best one at the rest",
    )
    parser.add_argument(
        "--also-score",
        choices=["held_out"],
        help="score this split too, stored under its name; the learning rate is still chosen on tuning",
    )
    parser.add_argument("--tokens-per-step", type=int, default=32768)
    parser.add_argument("--threads", type=int, default=1)
    a = parser.parse_args()
    torch.set_num_threads(a.threads)
    types = {f.name: f.type for f in fields(Choices)}
    extra = {
        k: (
            None
            if v == "none" and k == "downsample_hours"
            else float(v)
            if k == "downsample_hours"
            else int(v)
            if types[k] == "int"
            else v
        )
        for k, v in (item.split("=", 1) for item in a.set)
    }
    rows = {split: read_split(a.meds, split) for split in ("train", "tuning", *filter(None, [a.also_score]))}
    top_labs = rank_labs(rows["train"])
    reference = fit(rows["train"], Choices())
    # Rows every arm but downsampling can express: known to the full vocabulary and kept by ETHOS's filter.
    known = np.isin(rows["tuning"].code.astype(str), reference.names)
    shared = known & ethos_keeps(rows["tuning"], top_labs)
    # Downsampling drops most repeated values, so it gets a smaller set of its own ("late": the last value per 6 h).
    late = shared & kept_rows(rows["tuning"], Choices(downsample_hours=6.0), top_labs)
    subjects = np.unique(rows["tuning"].subject)

    def run_arm(arm: str) -> None:
        choices = replace(Choices(), **{**extra, **ARMS[arm]})
        vocabulary = fit(rows["train"], choices)
        streams = {split: encode(rows[split], vocabulary, choices, top_labs) for split in rows}
        vocab, model_name = len(vocabulary.names), FLOP_MODEL[choices.backbone]
        cost = flops_per_token(model_name, a.hidden, a.layers, choices.context, vocab)
        steps = budget_steps(a.budget, model_name, a.hidden, a.layers, choices.context, vocab, a.tokens_per_step)

        def one(lr: float, seed: int) -> float:
            # A run that is already in the results file is not repeated, so an interrupted sweep can be restarted.
            for line in a.out.read_text().splitlines() if a.out.exists() else []:
                r = json.loads(line)
                if (r["arm"], r["choices"], r["budget"], r["steps"], r["lr"], r["seed"]) == (
                    arm,
                    asdict(choices),
                    a.budget,
                    steps,
                    lr,
                    seed,
                ):
                    return sum(r["bits_all"]) / sum(r["rows_all"])
            torch.manual_seed(seed)
            started = time.monotonic()
            model = build(choices, vocab, a.hidden, a.layers)
            sequences = a.tokens_per_step // choices.context
            losses = train(
                model,
                Windows(streams["train"], rows["train"], vocabulary, choices, seed),
                steps=steps,
                sequences=sequences,
                lr=lr,
                micro=max(1, 8192 // choices.context),
            )
            evaluation = Windows(streams["tuning"], rows["tuning"], vocabulary, choices, seed)
            total, code = token_bits(model, evaluation, max(1, 8192 // choices.context))
            restricted = {}
            if (
                arm == "base" and not extra
            ):  # the base when it only has to choose among the filtered vocabulary's tokens
                allowed = np.isin(vocabulary.names, fit(rows["train"], replace(choices, vocabulary="filtered")).names)
                t, c = token_bits(model, evaluation, max(1, 8192 // choices.context), allowed)
                restricted = {
                    f"{k}_among_filtered": v
                    for k, v in score(streams["tuning"], t, c, {"shared": shared}, subjects).items()
                    if k.endswith("_shared")
                }
            record = {
                "arm": arm,
                "seed": seed,
                "lr": lr,
                "budget": a.budget,
                "spent": steps * a.tokens_per_step * cost,
                "steps": steps,
                "vocab": vocab,
                "flops_per_token": cost,
                "final_train_loss": float(np.mean(losses[-5:])),
                "train_tokens": len(streams["train"].token),
                "choices": asdict(choices),
                "seconds": round(time.monotonic() - started, 1),
                **restricted,
                **score(
                    streams["tuning"],
                    total,
                    code,
                    {} if choices.vocabulary == "bpe" else {"shared": shared, "late": late},
                    subjects,
                ),
            }
            if a.also_score:
                other = streams[a.also_score]
                there = Windows(other, rows[a.also_score], vocabulary, choices, seed)
                total, code = token_bits(model, there, max(1, 8192 // choices.context))
                record[a.also_score] = score(other, total, code, {}, np.unique(rows[a.also_score].subject))
            with a.out.open("a") as f:
                f.write(json.dumps(record) + "\n")
            bits = {"all": sum(record["bits_all"]) / sum(record["rows_all"])}
            for part in ("code", "value"):
                if "rows_shared" in record:
                    bits[part] = sum(record[f"{part}_bits_shared"]) / sum(record["rows_shared"])
            print(
                f"{arm:20} lr {lr:.0e} seed {seed}: {steps} steps, V {vocab}, {record['seconds']:.0f} s, bits per row: "
                + ", ".join(f"{k} {v:.3f}" for k, v in bits.items()),
                flush=True,
            )

            return bits["all"]

        if a.sweep:
            losses_by_rate = {lr: one(lr, a.seed[0]) for lr in a.lr}
            plan = [(min(losses_by_rate, key=losses_by_rate.get), seed) for seed in a.seed[1:]]
        else:
            plan = [(lr, seed) for lr in a.lr for seed in a.seed]
        for lr, seed in plan:
            one(lr, seed)

    for arm in list(ARMS) if "all" in a.arm else a.arm:
        run_arm(arm)


if __name__ == "__main__":
    main()
