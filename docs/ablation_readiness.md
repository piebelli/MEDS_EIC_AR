# Ablation readiness: what we have and what we still need

Checked 2026-12-16. Scope: the five ablations in the shared design-choice doc (demographics and age, context
length, vocabulary, numeric values, time tokens), run on MEDS-EIC-AR, ETHOS and Curiosity at small compute
budgets (Matthew: "1e12 compute budget ... maybe 1e13").

## Summary

We have all three models' code, the MIMIC-IV demo, MEDS-DEV and the template's rules. The ablation knobs
exist for most choices. Five things are missing before real runs:

1. **MEDS-EIC-AR on the algorithm template.** A wrapper exists (`florian6973/meds-model-meds-eic-ar-zs`,
   linked from the Curiosity README) but it is private: we have no access.
2. **A FLOP-budget harness for all three models.** meds-algorithm already defines one (`ScalableNNConfig`,
   `train_flops_budget`, `scaling/run.json`), and `mmcdermott/scale-ladder` plans the runs. Only Curiosity
   implements it (0.1.8+, meds-algorithm 0.4.0a10). The ETHOS clone is on 0.4.0a7 without it. scale-ladder is
   private: no access.
3. **Budgets that fit the harness.** Curiosity's scaling base config uses 32 x 8,192 tokens per step and
   1e15-1e17 FLOPs. At 1e12-1e13 FLOPs a small model gets less than one such step, so the ablation runs need a
   much smaller batch, context and model.
4. **The full-data task bundle.** The template evaluates every algorithm on one shared, frozen bundle built
   upstream (ACES tasks, or random code-by-horizon tasks). We do not have it or know which tasks are in it.
5. **Cluster access and a person to run it.** Full MIMIC-IV lives on the lab's cluster. Matthew said he would
   connect us with people in his lab.

## Models

| Model | Code | Version checked | On the template | FLOP-budget interface |
| --- | --- | --- | --- | --- |
| MEDS-EIC-AR | [mmcdermott/MEDS_EIC_AR](https://github.com/mmcdermott/MEDS_EIC_AR) (our fork: [piebelli/MEDS_EIC_AR](https://github.com/piebelli/MEDS_EIC_AR)) | upstream HEAD `556e9a9` | No. Template wrapper `florian6973/meds-model-meds-eic-ar-zs` is private. MEDS-DEV has an `eic_ar` entry (zs, ft, lp, sup) | Unknown (wrapper not visible) |
| ETHOS clone | [McDermottHealthAI/meds-algorithm-ethos](https://github.com/McDermottHealthAI/meds-algorithm-ethos) | main `981cd1d`; PR #7 (`generic-hierarchy`, `c844cac`) open | Yes, meds-algorithm 0.4.0a7 | No |
| ETHOS upstream | [ipolharvard/ethos-ares](https://github.com/ipolharvard/ethos-ares/tree/2d54383997318eb52f3d47b5969a66fc166b71ff) | `2d54383` (bundled as a submodule in the clone) | n/a | n/a |
| Curiosity clone | [florian6973/meds-algo-curiosity](https://github.com/florian6973/meds-algo-curiosity) | HEAD `b587ad8` (0.1.9); we checked `60c25ed` | Yes, meds-algorithm 0.4.0a10 | Yes: `ScalableNNConfig`, cosine schedule, `configs/scaling/base.yaml` |

New in Curiosity since our check (`60c25ed..b587ad8`): FLOP-budget pretraining for scale-ladder, non-embedding
parameter counts, low-memory preprocessing, resume after a killed run, an optional SGLang backend, and
`train_windows`. Our clone check should be re-run on 0.1.9 before the ablations use it.

## Framework and tools

| What | Link | Status |
| --- | --- | --- |
| Algorithm contract (meds-algorithm) | [McDermottHealthAI/meds-algorithm](https://github.com/McDermottHealthAI/meds-algorithm), [docs](https://meds-algorithm.readthedocs.io/en/latest/) | Public. ETHOS on 0.4.0a7, Curiosity on 0.4.0a10 |
| Scaling studies (FLOP budgets) | [meds-algorithm scaling docs](https://meds-algorithm.readthedocs.io/en/latest/scaling/) | Public docs |
| Ladder planner | [mmcdermott/scale-ladder](https://github.com/mmcdermott/scale-ladder) | Private: need access |
| Algorithm template | [McDermottHealthAI/MEDS_algorithm_template](https://github.com/McDermottHealthAI/MEDS_algorithm_template) | Have it (`e5673e7`) |
| Benchmark harness | [Medical-Event-Data-Standard/MEDS-DEV](https://github.com/Medical-Event-Data-Standard/MEDS-DEV) | Have it (`ec074667`) |
| Batching and statics for MEDS-EIC-AR | [mmcdermott/meds-torch-data](https://github.com/mmcdermott/meds-torch-data) ~0.9.0 | `static_inclusion_mode` OMIT / INCLUDE / PREPEND |
| Zero-shot task queries for MEDS-EIC-AR | [McDermottHealthAI/aces-to-meds-eic-ar](https://github.com/McDermottHealthAI/aces-to-meds-eic-ar) | Have it (`05997ce`) |
| Random tasks | [florian6973/meds-random-task-sampler](https://github.com/florian6973/meds-random-task-sampler), [florian6973/meds-task-selection](https://github.com/florian6973/meds-task-selection) | Public |

## Data

| Dataset | Source | Where |
| --- | --- | --- |
| MIMIC-IV demo (100 patients) | [PhysioNet mimic-iv-demo 2.2](https://physionet.org/content/mimic-iv-demo/2.2/) | Local: `/home/user/data/mimic040` (MEDS 0.4.0), `/home/user/data/mimic012` |
| MIMIC-IV full | [PhysioNet MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/), MIMIC-IV-MEDS 0.4.0 per MEDS-DEV | Lab cluster only |
| NWICU (later) | [PhysioNet NWICU 0.1.0](https://physionet.org/content/nwicu-northwestern-icu/0.1.0/), NWICU-MEDS 1.2.0 per MEDS-DEV | Lab cluster only. The ETHOS clone already has `nwicu.yaml` |

## Tasks and evaluation

- Demo smoke task required by the template: `mortality/in_icu/first_24h`. Optional demo tasks: the
  `abnormal_lab/.../first_24h` family.
- MEDS-DEV MIMIC-IV task families include mortality (in hospital, in ICU, post discharge), readmission,
  length of stay, ICU transfer and abnormal labs.
- Full-data comparisons must use the same reviewed task bundle for every model. We need its path, its task
  list, and the ACES criteria for zero-shot use.

## Florent's MIMIC-IV spec

[`src/ethos_meds/_specs/mimic_iv.yaml`](https://github.com/McDermottHealthAI/meds-algorithm-ethos/blob/main/src/ethos_meds/_specs/mimic_iv.yaml)
is the ETHOS clone's port of ETHOS-ARES's MIMIC-IV tokenization, as an ordered list of ops. It is relevant to
three ablations:

- **Vocabulary:** it is the "ETHOS MIMIC-IV spec" side of "MIMIC-IV spec vs generic spec":
  - non-numeric labs dropped (`require_numeric`);
  - only the 200 most frequent labs quantized (`top_n: 200`);
  - ICD-CM, ICD-PCS and ATC mapping;
  - care units, admission types, discharge locations and race collapsed into a few categories.
  
  The generic side is `generic.yaml`, which PR #7 changes; PR #7 is still open.
- **Demographics:** `static_attributes: [MARITAL, RACE, BMI]` plus age is what ETHOS puts at the start of each
  window.
- **Numeric values:** the quantize ops (labs, vitals, fluid output, BMI, blood pressure, pain) define which
  codes get Q1-Q10 value tokens.

It omits ETHOS's SOFA token, which ETHOS reads from a precomputed MIMIC file.

## What each ablation needs

| Ablation | MEDS-EIC-AR | ETHOS clone | Curiosity clone | Code to write |
| --- | --- | --- | --- | --- |
| Demographics and age | `datamodule.config.static_inclusion_mode: OMIT` to `PREPEND`. No age token yet (Matthew mentioned an age PR) | Drop the statics from the window start (spec `static_attributes`, age tokens) | Drop the start-of-timeline statics | Age token for MEDS-EIC-AR; per-window vs per-timeline statics |
| Context length | `max_seq_len: 512`; history at prediction time = `frac_seq_len_as_context: 0.25` (128 tokens) | Context 2,048 | Context 8,192, then 16,384 | Configs only, if each model accepts 512 / 1,024 / 2,048 |
| Vocabulary | Code kept if seen in at least 1,000 patients | `mimic_iv.yaml` vs `generic.yaml` | Every code; rare codes become [UNK] | ETHOS-style filtering for MEDS-EIC-AR; the code-dropping experiments |
| Numeric values | Fused: one token per code and decile | Factorized: code token + Q1-Q10 | Factorized: code token + 30 z-score buckets | Factorized values for MEDS-EIC-AR; fused values for ETHOS and Curiosity |
| Time tokens | 23 fine gap bins | 19 coarser bins + 6-month tokens | 13 ranges + 6-month tokens | Swap the bins in each tokenizer |

## Asks

- **Matthew or his lab:**
  - who we work with;
  - access to `scale-ladder` and `meds-model-meds-eic-ar-zs`;
  - the task bundle;
  - the budget range;
  - cluster runs.
- **Florent:** whether the ETHOS clone will move to meds-algorithm 0.4.0a10 and the scaling interface, as
  Curiosity did; where PR #7 stands.
- **Us, once we have access:**
  - set up the separate ablation repo;
  - add the scaling interface where it is missing;
  - run the three baselines at a tiny budget on the demo, after approval for the demo gate.
