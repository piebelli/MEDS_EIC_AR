"""Turn ``protocol.yaml`` and ``arms.yaml`` into config files and commands for the unmodified clones.

    python plan.py list
    python plan.py preprocess --out RUNS --meds MEDS_DIR [--predicates FILE]
    python plan.py train --out RUNS [--budget 1e14 ...] [--arm baseline ...] [--smoke]
    python plan.py evaluate --out RUNS --meds MEDS_DIR --labels LABELS --task FILE --predicates FILE [--split tuning]

``preprocess`` writes one config and one command per tokenization. ``train`` is called once those have run, because
FLOPs depend on each arm's fitted vocabulary; it writes the learning-rate sweep (seed 0). ``evaluate`` writes the
generation and scoring commands of one task for every run ``train`` planned with the same options. ``--smoke`` writes a tiny
CPU version of the same runs, to test the plumbing on the demo; its numbers mean nothing.
"""

from __future__ import annotations

import argparse
import csv
import json
import shlex
from pathlib import Path

import yaml

from flops import budget_steps, flops_per_token, padded_vocab

HERE = Path(__file__).parent
MODELS = ("meicar", "ethos", "curiosity")
CLI = {"meicar": "eic_ar", "ethos": "ethos_meds", "curiosity": "curiosity_meds"}


def load(name: str) -> dict:
    return yaml.safe_load((HERE / name).read_text())


def vocab_size(model: str, data: Path) -> int:
    """Fitted vocabulary size of a ``preprocess_data`` artifact."""
    if model == "ethos":
        return len(json.loads((data / "state" / "tokenizer.json").read_text())["vocab"])
    if model == "curiosity":
        return len(json.loads((data / "vocabulary.json").read_text())["tokens"])
    return (
        json.loads((data / "eic_ar.json").read_text())["vocab_size"]
        if (data / "eic_ar.json").is_file()
        else _meicar_vocab(data)
    )


def _meicar_vocab(data: Path) -> int:
    import polars as pl

    return pl.scan_parquet(data / "tensorized" / "metadata" / "codes.parquet").select(pl.len()).collect().item() + 1


def tokenization_config(model: str, arm: dict, clones: dict, smoke: bool) -> dict:
    """The fields of the clone's config that ``preprocess_data`` reads."""
    config = {k: v for k, v in (arm.get("config") or {}).items() if k != "context"}
    if model == "ethos":
        specs = Path(clones["ethos"]) / "src" / "ethos_meds" / "_specs"
        name = str(config.get("tokenization_file", "package:mimic_iv")).removeprefix("package:")
        config["tokenization_file"] = str(specs / f"{name}.yaml")
        if name == "mimic_iv":
            config["additional_predicates_file"] = str(specs / "mimic_iv_predicates.yaml")
    if model == "curiosity" and config.get("hierarchy_file"):
        config["hierarchy_file"] = str(
            Path(clones["curiosity"]) / "src" / "curiosity_meds" / "hierarchies" / config["hierarchy_file"]
        )
    if model == "meicar" and smoke:  # the demo has 80 training patients; 1,000 patients per code drops everything
        config["min_subjects_per_code"] = 2 if "min_subjects_per_code" in config else 5
    return config


def training_config(
    model: str,
    arm: dict,
    protocol: dict,
    *,
    budget: float,
    hidden: int,
    vocab: int,
    lr: float,
    smoke: bool = False,
) -> tuple[dict, dict]:
    """``(clone config fields, facts about the run)`` for one budget and learning rate."""
    p, g = protocol, protocol["generation"]
    context = (arm.get("config") or {}).get("context", p["context"])
    layers, heads = p["model_shape"]["layers"], hidden // p["model_shape"]["head_dim"]
    sequences = p["tokens_per_step"] // context
    steps = budget_steps(budget, model, hidden, layers, context, vocab, p["tokens_per_step"])
    cost = flops_per_token(model, hidden, layers, context, padded_vocab(model, vocab))
    prompt = round(context * g["prompt_fraction"])
    facts = {
        "budget": budget,
        "steps": steps,
        "flops_per_token": cost,
        "tokens": steps * p["tokens_per_step"],
        "spent": steps * p["tokens_per_step"] * cost / budget,
        "vocab": vocab,
        "context": context,
        "hidden": hidden,
        "layers": layers,
        "learning_rate": lr,
        "prompt_tokens": prompt,
    }
    if model == "meicar":
        config = {
            "num_hidden_layers": layers,
            "num_attention_heads": heads,
            "max_seq_len": context,
            "max_steps": steps,
            "learning_rate": lr,
            "batch_size": sequences,
            "weight_decay": p["weight_decay"],
            "dropout": p["dropout"],
            "n_trajectories": g["n_trajectories"],
            "frac_seq_len_as_context": g["prompt_fraction"],
            "max_new_tokens": g["max_new_tokens"],
        }
        if smoke:
            config |= {"accelerator": "cpu", "precision": "32-true", "num_dataloader_workers": 0}
    elif model == "ethos":
        micro = min(sequences, 32)
        config = {
            "n_positions": context,
            "n_layer": layers,
            "n_head": heads,
            "n_embd": hidden,
            "dropout": p["dropout"],
            "learning_rate": lr,
            "min_learning_rate": lr * p["final_lr_ratio"],
            "batch_size": micro,
            "gradient_accumulation_steps": sequences // micro,
            "weight_decay": p["weight_decay"],
            "warmup_iters": round(p["warmup_fraction"] * steps),
            "lr_decay_iters": steps,
            "max_iters": steps,
            # The only evaluation is after the last step, so the "best" checkpoint is the final one.
            "eval_interval": steps,
            "n_samples": g["n_trajectories"],
            "max_new_tokens": g["max_new_tokens"],
            "temperature": g["temperature"],
        }
        if smoke:
            config |= {
                "device": "cpu",
                "dtype": "float32",
                "compile": False,
                "val_size": 0.05,
                "generation_batch_size": 16,
            }
    else:
        # Curiosity spends max_new_tokens per attempt and re-prompts with context - max_new_tokens tokens.
        chunk = context - prompt
        micro = min(sequences, 8)
        config = {
            "num_layers": layers,
            "reference_heads": heads,
            "context_length": context,
            "extended_context_length": context,
            "extension_warmup_epochs": 0,
            "extension_epochs": 0,
            "learning_rate": lr,
            "final_lr_ratio": p["final_lr_ratio"],
            "warmup_fraction": p["warmup_fraction"],
            "weight_decay": p["weight_decay"],
            "dropout": p["dropout"],
            "batch_size": micro,
            "sequences_per_step": sequences,
            "train_flops_budget": budget,
            "n_samples": g["n_trajectories"],
            "max_new_tokens": chunk,
            "max_attempts": -(-g["max_new_tokens"] // chunk),
            "temperature": g["temperature"],
        }
        if smoke:
            config |= {"device": "cpu", "generation_batch_size": 16}
    return config, facts


def command(model: str, clones: dict, patch: dict, step: str, **arguments) -> str:
    """One clone step through ``clone_driver.py``."""
    environment = clones["meicar_age_environment"] if "age_token" in patch else Path(clones[model]) / ".venv"
    words = [
        str(Path(environment) / "bin/python"),
        str(HERE / "clone_driver.py"),
        model,
        json.dumps(patch, sort_keys=True),
        step,
        "--profile",
        "zero_shot_materialized",
        *(f"{k}={v}" for k, v in arguments.items() if v is not None),
    ]
    return shlex.join(words)


def runs(arms: dict, models: list[str], wanted: list[str] | None):
    for model in models:
        for name, arm in arms[model].items():
            if "todo" not in arm and (wanted is None or name in wanted):
                yield model, name, arm


def data_dir(out: Path, model: str, name: str, arm: dict) -> Path:
    return out / "data" / model / (name if arm.get("retokenize") else "baseline")


def write_yaml(path: Path, document: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return path


def full_config(model, arm, clones, smoke, protocol, **training) -> dict:
    """Tokenization and training fields together: ETHOS and Curiosity check that every step used one config."""
    extra, _ = training_config(model, arm, protocol, smoke=smoke, **training)
    return tokenization_config(model, arm, clones, smoke) | extra


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("list", "preprocess", "train", "evaluate"))
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--meds", type=Path)
    parser.add_argument("--predicates", type=Path)
    parser.add_argument("--clones", type=Path, default=HERE / "clones.yaml", help="model -> path of its checkout")
    parser.add_argument("--model", nargs="*", choices=MODELS, default=list(MODELS))
    parser.add_argument("--arm", nargs="*")
    parser.add_argument("--budget", nargs="*", type=float)
    parser.add_argument("--learning-rate", nargs="*", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--labels", type=Path, help="the task's label directory, <split>/*.parquet inside")
    parser.add_argument("--task", type=Path, help="the task's ACES criteria file")
    parser.add_argument("--split", default="tuning")
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    arms, protocol = load("arms.yaml"), load("protocol.yaml")
    if a.action == "list":
        for model in a.model:
            for name, arm in arms[model].items():
                print(
                    f"{model:10} {name:20} {arm.get('ablation', '-'):13} {'TODO: ' + arm['todo'] if 'todo' in arm else 'ready'}"
                )
        return
    clones, out = yaml.safe_load(a.clones.read_text()), a.out.resolve()
    if a.smoke:
        protocol |= {"tokens_per_step": 4096, "context": 512}
        protocol["generation"] |= {"n_trajectories": 2, "max_new_tokens": 128}
        protocol["budgets"] = {1e11: 64}
        protocol["learning_rates"] = [1e-3]
    lines, table = [], []
    for model, name, arm in runs(arms, a.model, a.arm):
        patch, data = arm.get("patch") or {}, data_dir(out, model, name, arm)
        if a.action == "preprocess":
            if not arm.get("retokenize"):
                continue
            path = write_yaml(
                out / "configs" / model / name / "tokenize.yaml",
                tokenization_config(model, arm, clones, a.smoke),
            )
            lines.append(
                command(
                    model,
                    clones,
                    patch,
                    "preprocess_data",
                    config_file=path,
                    external_meds_dir=a.meds,
                    output_data_dir=data,
                    do_overwrite="true",
                    external_predicates_file=a.predicates if model == "ethos" else None,
                )
            )
            continue
        vocab = vocab_size(model, data)
        for budget, hidden in protocol["budgets"].items():
            if a.budget and float(budget) not in a.budget:
                continue
            for lr in a.learning_rate or protocol["learning_rates"]:
                settings = {"budget": float(budget), "hidden": hidden, "vocab": vocab, "lr": lr}
                _, facts = training_config(model, arm, protocol, smoke=a.smoke, **settings)
                run = f"{model}/{name}/{float(budget):.1e}/lr{lr:.0e}_seed{a.seed}"
                path = write_yaml(
                    out / "configs" / f"{run}.yaml",
                    full_config(model, arm, clones, a.smoke, protocol, **settings),
                )
                # Curiosity has a setting for the length of the history; the other two need an override.
                knob = {"meicar": "rolling_context", "ethos": "prompt_tokens"}.get(model)
                extra = {knob: facts["prompt_tokens"]} if knob else {}
                model_dir = out / "models" / run
                if a.action == "train":
                    lines.append(
                        command(
                            model,
                            clones,
                            patch | extra,
                            "pretrain",
                            config_file=path,
                            input_data_dir=data,
                            output_pretrained_algorithm_dir=model_dir,
                            seed=a.seed,
                            do_overwrite="true",
                        )
                    )
                else:
                    # <family>/<...>/<task>: file names alone repeat across tasks.
                    task_name = (
                        "__".join(a.task.with_suffix("").parts[a.task.parts.index("tasks") + 1 :])
                        if "tasks" in a.task.parts
                        else a.task.stem
                    )
                    results = out / "results" / task_name / a.split / run
                    common = {
                        "config_file": path,
                        "input_data_dir": data,
                        "external_index_dir": a.labels,
                        "splits": f"[{a.split}]",
                    }
                    task = {"external_task_criteria_file": a.task, "external_predicates_file": a.predicates}
                    lines.append(" && ".join([
                        command(model, clones, patch | extra, "infer_trajectories", **common, seed=a.seed, do_overwrite="true",
                                input_pretrained_algorithm_dir=model_dir, output_trajectories_dir=results / "trajectories"),
                        command(model, clones, patch | extra, "predict_zero_shot_materialized", **common, **task,
                                external_meds_dir=a.meds, do_overwrite="true",
                                input_trajectories_dir=results / "trajectories", output_predictions_dir=results / "predictions"),
                    ]))  # fmt: skip
                table.append({"run": run, "model": model, "arm": name, "seed": a.seed, **facts})
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.action}.sh").write_text("\n".join(lines) + "\n")
    if a.action == "train":
        with (out / "train.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, table[0].keys())
            writer.writeheader()
            writer.writerows(table)
    print(f"{len(lines)} commands in {out / f'{a.action}.sh'}")


if __name__ == "__main__":
    main()
