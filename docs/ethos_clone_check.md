# ETHOS clone check: tokenization fidelity on the MIMIC-IV demo

Date: 2026-12-10.

- **Clone:** `McDermottHealthAI/meds-model-ethos` @ `5f0ff79`.
- **Reference:** `ipolharvard/ethos-ares` @ `2d54383`.
- **Data:** MIMIC-IV Clinical Database Demo 2.2 + MIMIC-IV-ED Demo 2.2 (100 patients). CPU only, no training.

## Gates

| Gate | Command | Result |
|---|---|---|
| Local | `uv run pytest -rs` | 45 passed, 2 skipped (MEDS-DEV and real-data tiers, not selected), on Python 3.13 and 3.12. The handoff expected 44 passed; the repo now has one more test. |
| MEDS-DEV | `UV_PYTHON=3.12 uv run pytest -m meds_dev -rs` | **Fails as committed; passes (1 passed) with a one-line fix.** See below. |
| MIMIC-IV demo | `uv run pytest -m real_data -rs` | Not run: needs Matthew's approval. |

### MEDS-DEV gate

- **Test-wiring bug:** `tests/e2e.py::prepare_meds_dev_run` passes `mode=full` but not `dataset_type=full`.
  MEDS-DEV (pinned `19a8aa34`) defaults to `dataset_type: supervised`, so the unsupervised `train`
  (preprocess + pretrain) never runs. The supervised `predict` command then fails with
  `KeyError: 'model_initialization_dir'`. Adding `"dataset_type=full"` to the args makes the gate pass
  (1 passed, 103 s). The same flag is needed for any real `meds-dev-model` run of this model.
- **Environment:** the gate needs Python 3.12 (`UV_PYTHON=3.12`). The MEDS-DEV venv it creates otherwise
  picks 3.13, where `pyarrow==17.0.0` has no wheel and fails to build.

## Method

Both tools write ETHOS's own tensor format (`0.safetensors`, `vocab_t*.csv`, `static_data.pickle`), so the
comparison is per patient, token by token, with times included.

- **A. Tokenizer only.** Real ETHOS-ARES runs its own MIMIC extraction (`scripts/meds/run_mimic.sh … ed`) and
  `ethos_tokenize`. The clone (`config_file=package:mimic_iv`) runs on **the same MEDS files and the same
  90/10 split**. Any difference comes from the port.
- **B. Extraction effect.** The clone runs on the standard MIMIC-IV-MEDS ETL, re-split to ETHOS's exact
  train/test subjects so that quantiles and the top-200 labs are fitted on the same patients. The reference is
  ETHOS-ARES without the ED extension, because MIMIC-IV-MEDS maps only hosp and icu. Versions tested:
  - 0.1.2, used in the earlier ETHOS-vs-MEICAR comparison;
  - 0.4.0, what MEDS-DEV builds now.

## A. Tokenizer port: same input

| | ETHOS-ARES | Clone |
|---|---:|---:|
| Vocabulary | 1,486 | 1,487 |
| Train tokens (90 patients) | 356,087 | 355,019 |
| Test tokens (10 patients) | 15,435 | 15,389 |
| Static context (age, gender, marital, race, BMI) | — | identical for 100/100 patients |

Every difference, sorted:

| Difference | Size (train) | Verdict |
|---|---|---|
| **BMI removed from the timeline.** ETHOS-ARES keeps `BMI//Qk` in the timeline and also puts it in the static context. Its final `filter_codes` drops only `MEDS_BIRTH`, `GENDER`, `MARITAL`, `RACE`. The clone's `_is_static()` takes every `static_attributes` prefix out of the timeline, BMI included. | 749 BMI tokens missing; 62 patients differ | **Bug** |
| SOFA token omitted | 128 `SOFA`+decile pairs | Expected (deviation 5). Note: ETHOS's bundled SOFA file does cover the demo stays. |
| Top-200 lab cutoff: 2 labs swapped | 4 labs tied at 7 counts around rank 200 | Expected (documented tie-break). Unlikely to matter on full data. |
| `GENDER//UNKNOWN`, `MEDS_BIRTH//UNKNOWN` in vocabulary | vocabulary only | Expected (deviation 7) |
| DRG look-ahead across patients | 0 tokens | Expected (deviation 4); no effect on the demo |
| Null template tokens | 0 | No null-field tokens on the demo |

**Check of the BMI diagnosis:** a temporary, uncommitted change keeping BMI in the clone's timeline gives
94/100 patients with identical tokens and times after removing SOFA and the tied labs. The other 6 all
contain a tied lab, and the remaining differences are gap tokens next to it. As committed, only 38/100
match. So, with BMI fixed, the clone reproduces ETHOS-ARES's tokenization except for the documented
deviations.

## B. Extraction effect: MIMIC-IV-MEDS input

ETHOS-ARES's own extraction comments out `icu/chartevents`, `inputevents`, `outputevents` and
`procedureevents` (`scripts/meds/mimic/configs/event_configs*.yaml`). ETHOS-ARES never sees ICU charted
data. Every MIMIC-IV-MEDS build contains it, so the clone's MIMIC spec meets rows that ETHOS-ARES never
had to handle.

### 0.1.2 (used in the earlier comparison)

| | ETHOS-ARES (no ED) | Clone on 0.1.2 |
|---|---:|---:|
| Train tokens | 339,468 | 779,551 (2.3×) |
| Lab tokens in vocabulary | 200 hospital labs | 145 ICU chart items + 55 hospital labs |
| ETHOS-ARES's 200 labs kept | — | 55 |

- **ICU charts become "labs" (material).** 0.1.2 codes ICU chartevents as `LAB//<itemid>//<unit>`, for
  example `LAB//220045//bpm` (heart rate). The spec selects labs with `^LAB//`, so vitals and other charted
  items win most of the 200 lab slots. On 0.1.2 the "ETHOS" arm therefore sees ICU vitals that ETHOS-ARES
  never sees and loses 145 of ETHOS-ARES's 200 hospital labs. This affects the ETHOS-vs-MEICAR comparison
  (`docs/ETHOS_vs_MEICAR.md`). That doc lists ICU charts neither as kept nor as dropped, and its lab-task
  answerability depends on the top-200 set.
- **ICD procedures dated at discharge** (0.1.2 ETL change), not at the procedure date: `ICD//PCS` tokens
  move after the discharge. This is an extraction difference.
- **Same BMI bug** as in A.

### 0.4.0 (what MEDS-DEV builds now)

- **Crash.** 0.4.0 splits OMR blood pressure into `Blood Pressure//SYSTOLIC` and
  `Blood Pressure//DIASTOLIC` rows with numeric values, where earlier versions had one `"127/48"` text value.
  The clone's `blood_pressure` op expects the text form, so diastolic is never filled and `preprocess_data`
  fails with "Quantile markers remain after the ops" (1,710 `VITAL//DBP` markers). The demo gate's default plan
  uses the generic spec, but the optional `package:mimic_iv` demo run would hit this.
- **Other renames that the spec's regexes no longer match:**
  - `INFUSION_START`/`INFUSION_END` became `INFUSION//START`/`INFUSION//END`. `ethos_drop` matches
    `^INFUSION_`, so infusions would no longer be dropped.
  - ICU charts are `ICU_CHART//…`: not selected as labs and not dropped, so they would pass through as raw
    tokens.
  - Labs are `LAB//RESULT//…`; `LAB//SPECIMEN_COLLECTED//…` rows have no value and are removed by
    `require_numeric`.

## Proposed fixes (for discussion, not applied)

1. **BMI:** separate "static context prefixes" from "prefixes removed from the timeline", for example a spec
   key listing the prefixes to keep in the timeline (`BMI` for MIMIC). Add a test that BMI appears in both.
2. **ICU charts:** for a faithful ETHOS-ARES arm, drop ICU chart rows in the MIMIC spec:
   - 0.1.2: `LAB//2xxxxx` itemids;
   - 0.4.0: `ICU_CHART//`.

   Alternatively, keep them as an explicit, documented **[cmp]** choice.
3. **0.4.0 compatibility:** handle split systolic/diastolic rows, and update `ethos_drop` for
   `INFUSION//START|END`. Pin which MIMIC-IV-MEDS version the spec supports.
4. **MEDS-DEV test:** add `"dataset_type=full"` in `tests/e2e.py::prepare_meds_dev_run`.
5. Optionally, add this per-patient diff (real ETHOS-ARES vs clone on ETHOS's own MEDS) as a regression check.

## Reproduce

- **ETHOS-ARES:** Python 3.12 venv, `pip install -e ethos-ares@2d54383`, then from `scripts/meds`:

  ```bash
  N_WORKERS=2 bash run_mimic.sh RAW PREMEDS MEDS ed
  ```

  Then `ethos_tokenize` **without** `-m`. With `-m worker='range(0,1)'` it hangs: only the process with
  `worker == 1` finishes the vocabulary.
- **MIMIC-IV-MEDS 0.1.2:** needs dependencies as of its release:

  ```bash
  uv pip install --exclude-newer 2026-04-25 "MIMIC-IV-MEDS==0.1.2" "meds-extract<0.6"
  ```

- **MEDS-DEV gate:** `UV_PYTHON=3.12`. MEDS-DEV pins `pyarrow==17.0.0`, which has no 3.13 wheel.
- **Diff scripts:** `tokdiff.py` and `normcmp.py`, kept in the session scratchpad.
