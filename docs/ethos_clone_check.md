# ETHOS clone check: is it the same replica as ETHOS-ARES?

Dates: 2026-12-10 (tokenization), 2026-12-11 (full pipeline).

- **Clone:** `McDermottHealthAI/meds-model-ethos`.
  - `main` @ `981cd1d`: Florent's leak fixes, ETHOS-ARES as a submodule.
  - Plus our local fixes, uncommitted (see "Fixes"). Earlier tokenization runs used `5f0ff79`.
- **Reference:** `ipolharvard/ethos-ares` @ `2d54383`.
- **Data:** MIMIC-IV Clinical Database Demo 2.2 + MIMIC-IV-ED Demo 2.2 (100 patients).
- **Hardware:** CPU only; small models trained for the comparison.

## Answer

With our fixes, the clone reproduces ETHOS-ARES **exactly** at every step, on the same input. The exceptions
are the deliberate deviations listed below, each now measured. Without the fixes, the clone drops BMI from
the timeline.

| Layer | Test | Result |
|---|---|---|
| 1. Tokens | Same MEDS input and split; per-patient tokens and times | 100/100 patients identical once SOFA is off and lab ties are broken the same way |
| 2. Training windows | Every start index (353,796): x, y, patient context | Targets y identical everywhere. Inputs x differ only in the patient context, at 5.0% of windows (the leak fix). With the upstream context rule: identical. |
| 3. Training | Same tokens, same seed, ETHOS's training loop | **Bit-identical weights** and losses (upstream context rule). The leak fix alone: val loss +0.00007. |
| 4. Inference | 19 test admissions, `n_positions=256` (window slides) | Clone `Sampler` = upstream `spawn_inference_worker`, token for token on trajectories of up to 9,724 tokens, given the same draws and eval mode |
| 4. Prompts | 275 admissions, prompt at the admission | 264/275 identical (context included). The 11 others: events sharing the admission timestamp (time cut vs token cut). |
| 5. End-to-end | In-hospital mortality risk, 19 admissions × 32 trajectories, same weights | Upstream eval vs clone: 0.061 vs 0.044 (p = 0.25). Upstream as shipped (dropout on): 0.069. No significant difference, but underpowered. |

## Every difference found

| # | Difference | Where | Size on the demo | Verdict |
|---|---|---|---|---|
| 1 | **BMI removed from the timeline** (ETHOS keeps `BMI//Qk` as timeline events *and* in the context) | tokenizer | 749 tokens, 62 patients | **Bug, fixed locally** |
| 2 | **Split blood pressure** in MIMIC-IV-MEDS 0.4.0 (`Blood Pressure//SYSTOLIC`/`//DIASTOLIC` rows) crashes the MIMIC spec | tokenizer | crash | **Bug, fixed locally** (rows re-joined to ETHOS's `"S/D"` form) |
| 3 | `INFUSION//START|END` (0.4.0 naming) not dropped | spec | — | **Bug, fixed locally** |
| 4 | MEDS-DEV test misses `dataset_type=full`: gate fails with `KeyError: 'model_initialization_dir'` | tests | gate fails | **Bug, fixed locally** (still failing on `main`) |
| 5 | **ETHOS-ARES infers with dropout on.** It never calls `model.eval()`, and a new PyTorch model starts in training mode. So every generated token is sampled from a dropout-perturbed model (p = 0.3 in the paper config). The clone uses eval mode. | inference | see layer 5 | **Deviation, undocumented.** Arguably an upstream bug, but published ETHOS numbers come from it. Decide: match it, or document it. |
| 6 | Patient context: a race/marital/BMI value recorded after the window start becomes `UNKNOWN` (Florent's leak fix). ETHOS-ARES uses it. | windows, prompts | 5.0% of training windows; RACE 72, MARITAL 36, BMI 8 patients | Deliberate deviation (correct leak fix) |
| 7 | SOFA token omitted | tokenizer | 128 tokens | Deliberate deviation 5 |
| 8 | Lab top-200 ties: the clone breaks them by code; ETHOS's order is arbitrary | tokenizer | 2 labs swapped | Not a bug. ETHOS's own sort is unstable: 20 input orders gave 13 different top-200 sets. |
| 9 | Vocabulary order: the clone puts `Q1`–`Q10` right after the static codes and adds `GENDER//UNKNOWN`, `MEDS_BIRTH//UNKNOWN` | vocab | ids permuted | Cosmetic. It changes the random initialization, not the model. |
| 10 | Prompt cut by time (every event at or before the prediction time), not by token position | prompts | 11/275 prompts at the admission time | Deliberate (MEDS/ACES semantics). Matters only for events sharing the prediction timestamp. |
| 11 | Task-independent stopping (death, end of timeline, `max_new_tokens`); no ETHOS task stop tokens or 2-year limit; labels by ACES on decoded events | inference | — | Deliberate. The label depends only on the trajectory prefix, so the risk is unchanged in distribution. |
| 12 | Random draws: per-row Philox inverse-CDF instead of `th.multinomial` | inference | — | Deliberate (batch-independent). Same distribution: identical trajectories given the same uniforms. |
| 13 | Single process instead of 8-GPU DDP | training | — | Same effective batch (ETHOS divides the 16 accumulation steps by 8 GPUs). Only the sample order differs. |
| 14 | `static_data.pickle`: missing prefix stored as `time: [None]`, not `None` | format | — | Cosmetic. The clone cannot read an ETHOS-written pickle with absent prefixes; no real code path does that. |

**Outside the port: the input data.** ETHOS-ARES runs its own MIMIC extraction, which never includes ICU
charted data. MIMIC-IV-MEDS (any version) does include it. Results on MIMIC-IV-MEDS 0.1.2 and 0.4.0:

- **ICU charts take the lab slots.** On 0.1.2 they enter as `LAB//<itemid>`: 145 of the 200 lab slots
  become ICU chart items, and only 55 of ETHOS's labs are kept. On 0.4.0 they are `ICU_CHART//` and pass
  through as raw tokens (637,724 on the demo).
- **0.4.0 codes no longer match the spec.** ATC and ICD tokens are 0 on 0.4.0, against 121,508 and 12,599
  for ETHOS. Demographics are timed events: `LANGUAGE` appears, and the static data differs for every
  patient.

This is not a port bug. It is a decision about which MIMIC-IV-MEDS version the spec targets (question for
Matthew).

## Layer 1: tokens

Both tools write ETHOS's tensor format, so the comparison is per patient, token by token, with times.

- **Input:** ETHOS-ARES's own MEDS (`scripts/meds/run_mimic.sh … ed`) and its 90/10 split, given to the clone
  unchanged (`test` renamed to `held_out`). `config_file=package:mimic_iv`.

| | ETHOS-ARES | Clone @ 5f0ff79 | Clone main + fixes |
|---|---:|---:|---:|
| Vocabulary | 1,486 | 1,487 | 1,487 |
| Train tokens | 356,087 | 355,019 | 355,838 |
| Identical patients after removing SOFA and tied labs | — | 38/100 | 94/100 |

The remaining 6 patients all contain a tied lab. To confirm, a **matched ETHOS-ARES** was built. It is a
throwaway copy that changes only two lines: SOFA is off and lab ties are broken by code. Result:
**100/100 patients identical in tokens and times** (371,252 tokens), static context identical. The
vocabularies hold the same 1,485 codes in a different order, plus the clone's 2 `UNKNOWN` entries.

## Layer 2: training windows

The clone's `SafeTimelineDataset` subclasses ETHOS's `TimelineDataset` and replaces only
`_get_patient_context`. Every start index was compared, decoded to strings, at `n_positions = 2048`:

- Window count (353,796), context size (6), timeline size (2,042), tokens, times and patient ids: identical.
- Targets y: identical (context positions are masked with -100 on both sides).
- Inputs x: differ only in the context, at 17,800 start indices (5.0%):

| Change | Start indices | Patients |
|---|---:|---:|
| `RACE//<value>` becomes `RACE//UNKNOWN` | 10,419 | 72 |
| `BMI//Qk` becomes `BMI//UNKNOWN` | 7,927 | 8 |
| `MARITAL//<value>` becomes `MARITAL//UNKNOWN` | 4,085 | 36 |

With the clone's `_known_at` switched back to the upstream rule (a lone row is always used), the
differences go to 0.

## Layer 3: training

The clone does not reimplement training. `_train.py` runs `ethos.train.run_training.main()` with:

- `SafeTimelineDataset`;
- a `device` property and device-moving evaluation loaders (upstream crashes without them outside DDP);
- seed `42 + request seed`;
- a verbatim copy of `training.yaml`.

The defaults in `ETHOSConfig` equal ETHOS-ARES's `scripts/run_training.sh`: 6 layers, 12 heads, 768
dimensions, dropout 0.3, lr 6e-4 → 1e-5, warmup 5,000, decay 100,000, 200,000 iterations, batch 32 ×
accumulation 16, `val_size` 6, eval every 1,500, bfloat16, compiled.

Experiment: a 2-layer model, 40 iterations, CPU float32, dropout 0.3, overrides from the clone's own
`training_overrides()`.

| Run | Weights vs upstream | Best val loss |
|---|---|---:|
| a. upstream `run_training` (only the `device` property added, which it needs to run at all) | — | 6.373195 |
| b. clone `_train`, upstream context rule | **bit-identical** | 6.373195 |
| c. clone `_train` as shipped (leak fix) | max \|Δw\| 0.003 | 6.373262 |
| d. clone on its own tokenized output (vocabulary ids permuted) | different initialization | 6.372235 |

## Layer 4: inference

- **Sampler.** ETHOS-ARES's own `spawn_inference_worker` (task `HOSPITAL_MORTALITY`) was compared with the
  clone's `Sampler`. Setup:
  - same weights (2 layers, 1,500 iterations, val loss 2.07);
  - upstream in eval mode, and both sides drawing from the same uniform stream;
  - `n_positions = 256`, so the sliding window is exercised.

  Result: on all 19 test admissions the trajectories are identical token for token (mean 2,083 tokens, max
  9,724; the window slid in all 19). Stop events are identical where both stop (2 deaths, 1 invalid id), and
  so are the final-token probabilities.
- **Dropout (difference 5).** Upstream `load_model_checkpoint` returns a model with `training=True`;
  `th.compile` keeps it. Two upstream forward passes on the same prompt give different probabilities, while
  the clone's are deterministic.
- **Prompts.** At the time of upstream's mortality prompt end (`HOSPITAL_ADMISSION` + 2 tokens):
  - test: 19/19 identical, context included;
  - train: 245/256 identical, context 256/256.

  In the 11 others, the clone also includes events at the same timestamp, such as a same-time discharge with
  its diagnoses, procedures at admission, or BMI. In MEDS-DEV tasks the prediction time is set by the task
  (e.g. 48 h after admission), so this edge rarely matters.
- **Decoding.** Generated `HOSPITAL_DISCHARGE`, `MEDS_DEATH`, `HOSPITAL_ADMISSION` and `ICU_ADMISSION` tokens
  decode to codes the MEDS-DEV MIMIC-IV predicates match.

## Layer 5: end-to-end risk

In-hospital mortality risk per admission on the 19 test admissions: the fraction of 32 trajectories reaching
`MEDS_DEATH` before `HOSPITAL_DISCHARGE`.

- **Model:** the same weights for every pipeline (2 layers, 1,500 iterations, **dropout 0.1**),
  `n_positions = 256`.
- **Clone generation:** cut at the first discharge, for cost. The label depends only on the trajectory up to
  discharge or death, so this does not change it.
- **Upstream as shipped:** run with `th.no_grad()` added for speed. This does not change the result.

| Pipeline | Deaths / trajectories | Mean risk |
|---|---:|---:|
| ETHOS-ARES as shipped (dropout on, `th.multinomial`) | 42 / 608 | 0.069 |
| ETHOS-ARES, eval mode | 37 / 608 | 0.061 |
| Clone (eval mode, Philox draws) | 27 / 608 | 0.044 |

Stratified permutation tests (labels shuffled within each admission):

| Comparison | Difference | p |
|---|---:|---:|
| Upstream, dropout vs eval | +0.008 | 0.64 |
| Upstream eval vs clone | +0.016 | 0.25 |
| Upstream as shipped vs clone | +0.025 | 0.08 |

**Reading.** No difference is significant, but this layer is **underpowered**:

- risks are around 5%;
- there are 32 samples per admission;
- this small model barely tells admissions apart (per-admission correlation between pipelines ≈ 0).

The exact evidence is in layer 4: given the same draws, the clone's trajectories are identical to ETHOS's, so
"eval vs clone" can differ only by Monte Carlo noise. The open question is the dropout effect (#5) on the
real model, which has 6 layers and dropout 0.3, not this one. It cannot be measured at this scale. It needs
either a decision (match or document), or a check on a trained model with more samples.

## Fixes (local branch on `main`, not committed)

`fix/ethos-fidelity-on-main` in a worktree of `main` @ `981cd1d`:

- `TokenizationSpec.timeline_attributes`: static prefixes that also stay as timeline events (`[BMI]` for
  MIMIC).
- `TokenizationSpec.merge_components` and `merge_components()`: re-join split systolic/diastolic rows into
  ETHOS's `"S/D"` form before any op.
- `mimic_iv_predicates.yaml`: `ethos_drop` also matches `INFUSION//`.
- `tests/e2e.py`: `dataset_type=full`.
- Two tests: BMI in timeline and context; split blood pressure tokenizes like the text form.

Results on the branch:

- **Local gate:** `uv run pytest`: 50 passed, 3 skipped.
- **MEDS-DEV gate:** `UV_PYTHON=3.12 uv run pytest -m meds_dev -rs`: 1 passed (fails on `main` without the
  `dataset_type` fix).
- **MIMIC-IV demo gate:** not run; it needs Matthew's approval.

## Open decisions

1. **Inference dropout (#5):** match ETHOS-ARES (a `inference_dropout` switch, default faithful) or keep eval
   mode and document it as a deviation.
2. **Leak fix (#6):** keep it as the default, and add a faithful switch for the replication arm?
3. **MIMIC-IV-MEDS version** for the spec (0.1.2 vs 0.4.0/0.5.x), and ICU charts: drop them (faithful) or
   keep them as a documented **[cmp]** choice.
4. **SOFA (#7):** keep omitted?
5. **Approval** for the MIMIC-IV demo gate.

## Reproduce

- **ETHOS-ARES:** Python 3.12 venv, `pip install -e ethos-ares@2d54383`, then from `scripts/meds`:

  ```bash
  N_WORKERS=2 bash run_mimic.sh RAW PREMEDS MEDS ed
  ```

  Then `ethos_tokenize` **without** `-m` (with `-m worker='range(0,1)'` it hangs).
- **Matched ETHOS-ARES:** the same, with `PYTHONPATH` pointing to a copy where `make_quantiles` sorts counts by
  `(-count, code)` and `ICUStayData.process` emits no SOFA.
- **MIMIC-IV-MEDS 0.1.2:**

  ```bash
  uv pip install --exclude-newer 2026-04-25 "MIMIC-IV-MEDS==0.1.2" "meds-extract<0.6"
  ```

- **Scripts** (session scratchpad, not committed): `tokdiff.py`, `normcmp.py` (layer 1); `cmp/windows.py`
  (2); `cmp/ref_train.py`, `cmp/clone_train_upstreamrule.py` (3); `cmp/sampler_cmp.py`, `cmp/prompt_cmp.py`
  (4); `cmp/e2e_risk.py` (5).
