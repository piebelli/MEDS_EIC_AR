# Ablation readiness: what we have and what we still need

Updated 2026-12-23. Scope: the five ablations in the shared design-choice doc (demographics and age, context length,
vocabulary, numeric values, time tokens), run on MEDS-EIC-AR, ETHOS and Curiosity. Budgets follow Florent's comment:
start at 1e14 to 1e15 FLOPs, since 1e12 to 1e13 is too small.

## Summary

We have the code of all three models on the algorithm template, the MIMIC-IV demo, and a plan that runs all three
from one protocol: [`ablations/`](../ablations/README.md). 28 arms are ready and one needs new code. scale-ladder is
not needed.

Decided:

- **Data:** MIMIC-IV-MEDS 0.4.0, the version the MEDS-DEV tasks are written for.
- **Budgets:** 1e14 and 2.5e14 (width 64) and 1e15 (width 128), then others such as 4e15 (width 192).
- **Tasks (proposed):** one for each of seven MEDS-DEV families. ETHOS's scoring refused the length-of-stay, ICU-transfer
  and in-ICU mortality tasks as they are written. Worded from the prediction time, it accepts them, with identical
  labels on the demo.
- **History (proposed):** 384 of 512 tokens for all three models, 20 trajectories.

Still open before the full-scale runs:

1. **ETHOS's MIMIC-IV spec on 0.4.0.** It fails there: blood pressure rows, ICD codes and medications changed, race became
   a code, and ICU charts have their own names. ETHOS's baseline and all its arms but the generic vocabulary wait for
   this. Its generic spec works.
2. **One FLOP formula.** meds-algorithm counts attention twice as high as our earlier comparison. The plan uses
   meds-algorithm's for all three.
3. **Cluster access and a person to run it.** Full MIMIC-IV lives on the lab's cluster.

## Models

| Model | Code | Version checked | On the template | FLOP-budget interface |
| --- | --- | --- | --- | --- |
| MEDS-EIC-AR | [mmcdermott/MEDS_EIC_AR](https://github.com/mmcdermott/MEDS_EIC_AR) (our fork: [piebelli/MEDS_EIC_AR](https://github.com/piebelli/MEDS_EIC_AR)) | wrapper `b9bbdd4` | Yes: [florian6973/meds-algo-eic-ar-dual](https://github.com/florian6973/meds-algo-eic-ar-dual) | No, the plan sets the steps |
| ETHOS clone | [McDermottHealthAI/meds-algorithm-ethos](https://github.com/McDermottHealthAI/meds-algorithm-ethos) | main `981cd1d`; PR #7 (`generic-hierarchy`, `c844cac`) open | Yes, meds-algorithm 0.4.0a7 | No, the plan sets the steps |
| ETHOS upstream | [ipolharvard/ethos-ares](https://github.com/ipolharvard/ethos-ares/tree/2d54383997318eb52f3d47b5969a66fc166b71ff) | `2d54383` (bundled as a submodule in the clone) | n/a | n/a |
| Curiosity clone | [florian6973/meds-algo-curiosity](https://github.com/florian6973/meds-algo-curiosity) | `b587ad8` (0.1.9) | Yes, meds-algorithm 0.4.0a10 | Yes: `ScalableNNConfig`, cosine schedule, `configs/scaling/base.yaml` |

Our detailed Curiosity check was on `60c25ed`. On 0.1.9 we have run tokenization, budget training, generation and
scoring on the demo.

## Framework and tools

| What | Link | Status |
| --- | --- | --- |
| Algorithm contract (meds-algorithm) | [McDermottHealthAI/meds-algorithm](https://github.com/McDermottHealthAI/meds-algorithm), [docs](https://meds-algorithm.readthedocs.io/en/latest/) | Public. ETHOS on 0.4.0a7, Curiosity on 0.4.0a10 |
| Scaling studies (FLOP budgets) | [meds-algorithm scaling docs](https://meds-algorithm.readthedocs.io/en/latest/scaling/) | Public docs |
| Ladder planner | [mmcdermott/scale-ladder](https://github.com/mmcdermott/scale-ladder) | Not needed for these ablations |
| Algorithm template | [McDermottHealthAI/MEDS_algorithm_template](https://github.com/McDermottHealthAI/MEDS_algorithm_template) | Have it (`e5673e7`) |
| Benchmark harness | [Medical-Event-Data-Standard/MEDS-DEV](https://github.com/Medical-Event-Data-Standard/MEDS-DEV) | Have it (`ec074667`) |
| Batching and statics for MEDS-EIC-AR | [mmcdermott/meds-torch-data](https://github.com/mmcdermott/meds-torch-data) ~0.9.0 | `static_inclusion_mode` OMIT / INCLUDE / PREPEND. Age token on the unreleased branch `feature/age-features` (`4d9515e`) |
| Zero-shot task queries for MEDS-EIC-AR | [McDermottHealthAI/aces-to-meds-eic-ar](https://github.com/McDermottHealthAI/aces-to-meds-eic-ar) | Have it (`05997ce`) |
| Random tasks | [florian6973/meds-random-task-sampler](https://github.com/florian6973/meds-random-task-sampler), [florian6973/meds-task-selection](https://github.com/florian6973/meds-task-selection) | Public |

## Data

| Dataset | Source | Where |
| --- | --- | --- |
| MIMIC-IV demo (100 patients) | [PhysioNet mimic-iv-demo 2.2](https://physionet.org/content/mimic-iv-demo/2.2/) | Local: `/home/user/data/mimic040` (MEDS 0.4.0), `/home/user/data/mimic012` |
| MIMIC-IV full | [PhysioNet MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/), MIMIC-IV-MEDS 0.4.0 per MEDS-DEV | Lab cluster only |
| NWICU (later) | [PhysioNet NWICU 0.1.0](https://physionet.org/content/nwicu-northwestern-icu/0.1.0/), NWICU-MEDS 1.2.0 per MEDS-DEV | Lab cluster only. The ETHOS clone already has `nwicu.yaml` |

## Tasks and evaluation

One task per MEDS-DEV family as a first approximation (Florent), listed in
[`protocol.yaml`](../ablations/protocol.yaml). `ablations/answerable.py` checks, on the real tokenization, that each
model's vocabulary can generate the events a task looks for.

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

| Ablation | MEDS-EIC-AR | ETHOS | Curiosity |
| --- | --- | --- | --- |
| Demographics and age | Ready: added at the start of each window; age token; both together | Ready: none, age only | Ready: none; repeated in each window |
| Context length | Ready: 512, 1,024, 2,048 | Ready | Ready |
| Vocabulary | Ready: more codes (100 instead of 1,000 patients) | Ready: generic spec | Ready: ICD codes split into parts |
| Numeric values | Needs code: factorized values in the decoder | Ready: fused | Ready: fused |
| Time tokens | Ready: ETHOS's and Curiosity's bins | Ready: MEDS-EIC-AR's and Curiosity's | Ready: MEDS-EIC-AR's and ETHOS's |

## Asks

- **Florent:** an update of the ETHOS MIMIC-IV spec for 0.4.0, including what to do with ICU charts.
- **Florent and Matthew:** the task list, the 384-token history, and the FLOP formula.
- **Matthew:** is `feature/age-features` in meds-torch-data the age token to use, and will it be released?
- **Matthew or his lab:** who runs the full-scale jobs, and the go-ahead for them.
