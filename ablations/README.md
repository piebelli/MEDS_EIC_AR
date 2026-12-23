# Ablations of MEDS-EIC-AR, ETHOS and Curiosity

Five choices, each changed one at a time in each model: demographics and age, context length, vocabulary, numeric
values, time tokens. The order agreed with Florent: first the three unmodified clones at full scale, then these.

There are two parts:

1. **The three clones.** `plan.py` turns one shared protocol into configs and commands. The clones' files are never
   edited: an arm is a config field, or a runtime override in `clone_driver.py`.
2. **Common ground.** `common_run.py` is one small model and one tokenizer where every choice is a switch. A
   difference between two arms is then only that choice, which the clones cannot guarantee. It also has the optional
   ones: training windows, backbone, 6-hour downsampling, and merging codes that occur together (BPE).

## Files

| File | What it does |
| --- | --- |
| `protocol.yaml` | Budgets, model sizes, seeds, tuning, generation, tasks. The same for every model |
| `arms.yaml` | The arms of each clone, including one that needs new code first (`todo`) |
| `clones.yaml` | Where each clone is checked out, and its commit |
| `plan.py` | Writes the configs and the commands: `list`, `preprocess`, `train`, `evaluate` |
| `run_commands.sh` | Runs a command file, N at a time, one log each |
| `clone_driver.py` | Starts a clone with one override: time bins, demographics or numeric tokens |
| `prefixes.py` | Demographics in front of every window: MEDS-EIC-AR while it generates, Curiosity in training and generation |
| `collect.py` | One table of task scores (AUROC) for all models and arms, on the rows they share, with intervals over patients |
| `answerable.py` | Which MEDS-DEV tasks each model's vocabulary can answer |
| `tasks/`, `check_tasks.py` | Three MEDS-DEV tasks worded so that ETHOS can score them, and the proof that labels are the same |
| `measure_tokens.py` | How much patient history N tokens cover in each model |
| `common_tokens.py`, `common_run.py`, `summarize.py` | The common-ground tokenizer, training and paired comparison |
| `factorial.py` | The five choices together: 16 combinations, to see whether they change each other's effect |

## Protocol

- **Same FLOPs, not same steps.** Steps follow from the budget, the model size and the vocabulary. One formula for all:
  `6 (k L h^2 + V h + 2 L T h)` per token, as in meds-algorithm. Our earlier MEDS-EIC-AR and ETHOS comparison counted
  attention at half of that, so its budgets are about 11% off from these at 512 tokens.
- **Final weights.** No early stopping. MEDS-EIC-AR's own early stopping would keep a checkpoint from before the budget
  is spent, so the plan turns it off.
- **Tuning and seeds.** Three learning rates with seed 0, then the best one with two more seeds: 5 runs per arm and
  budget.
- **Data and tasks.** MIMIC-IV-MEDS 0.4.0 and one task for each of seven MEDS-DEV families. ETHOS's own MIMIC-IV spec
  does not work on 0.4.0 yet; until it is updated, only its generic spec (`vocab_generic`) runs.
- **Generation.** 20 trajectories, up to 4,096 tokens, 384 tokens of history and demographics for all three models.
  ETHOS has no setting for this, so `clone_driver.py` limits it.

- **Demographics.** An arm that puts them in front of each training window also keeps them there while it generates.
  They replace the oldest tokens, so windows and prompts keep their length. MEDS-EIC-AR's age token is the one on
  meds-torch-data's `feature/age-features` branch (ten bins, age at the start of the window). That branch is not
  released, so the arm has its own environment (`clones.yaml`).

`protocol.yaml` marks what still has to be confirmed.

## Run the clones

`PY` is any Python with the packages in `requirements.txt`. Stop for approval before the selected full-data run.

```bash
$PY plan.py preprocess --out RUNS --meds MEDS_DIR --predicates PREDICATES.yaml
./run_commands.sh RUNS/preprocess.sh 2
```

```bash
$PY plan.py train --out RUNS
./run_commands.sh RUNS/train.sh 1
```

```bash
$PY plan.py evaluate --out RUNS --meds MEDS_DIR --labels LABELS --task TASK.yaml --predicates PREDICATES.yaml
./run_commands.sh RUNS/evaluate.sh 1
```

```bash
$PY collect.py --out RUNS --labels LABELS_ROOT --csv scores.csv
```

`--smoke` uses a tiny CPU budget, `--arm` and `--budget` select runs, `--seed` and `--learning-rate` do the second
half of the tuning. MEDS-EIC-AR's tokenization needs about 4 GB of memory per process on the demo.

## Run the common ground

```bash
$PY common_run.py --meds MEDS_DIR --out results.jsonl --arm base --budget 1e13 --lr 1e-3 3e-3 1e-2 --seed 0 1 2 --sweep --tokens-per-step 4096
$PY summarize.py results.jsonl
```

The score is bits per clinical event on the tuning patients, on the rows every arm can express, split into the code
and its value. Bits spent on time tokens are reported apart, because coarser bins are cheaper by construction.

The factorial runs 16 of the 32 on/off combinations of the five choices, with the learning rate tuned for each on the
tuning patients and the effects measured on the held-out patients. It can be stopped and restarted.

```bash
$PY factorial.py commands --meds MEDS_DIR --out DIR
./run_commands.sh DIR/factorial.sh 4
$PY factorial.py analyze --out DIR
```

Results on the demo: [`results/demo.md`](results/demo.md).
