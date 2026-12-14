# Curiosity clone check: how close is it to the papers?

Date: 2026-12-14.

- **Clone:** `florian6973/meds-algo-curiosity` @ `60c25ed` (main; adds an optional SGLang generation backend to
  `91cf11d`).
- **Reference:** the two papers. Neither released code, weights or data (Epic Cosmos is not public).
  - Curiosity-0826-4B: Nagarathnam et al., arXiv:2611.15710v1. This is the version the clone implements.
  - Curiosity-0226: Waxler et al., arXiv:2508.12104v3. 0826 inherits every representation it does not
    describe from it.
- **Data:** MIMIC-IV demo (100 patients), MIMIC-IV-MEDS 0.4.0 and 0.1.2. CPU only.

## Answer

**A "full match" in the ETHOS sense is not possible for Curiosity.** There is no reference code to diff
against, and the papers describe a tokenizer built on Epic Cosmos's own event categories (LOINC labs, ATC
medications, CPT procedures, clinical vital bins) that MIMIC does not have. The clone is a **paper-guided,
dataset-agnostic adaptation**.

That said, it is a careful one:

- Every part that does not depend on Cosmos matches the papers, including the parameter counts, which match
  Table 3 exactly. This covers the model, training schedule, context extension, generation, time tokens, age
  and year tokens, value buckets, death and censoring.
- Every Cosmos-dependent part is replaced by a recorded adaptation. Florent confirmed each one in
  `IMPLEMENTATION_REPORT.md`.

The check found:

- no bugs in what the code claims to do;
- 2 small departures from the paper text that the report labels as "ported";
- 1 adaptation whose size on MIMIC is large enough to matter for the ablations (downsampling);
- 1 data-version effect (race header);
- the MEDS-DEV gate fails on CPU from memory, not logic: generation has no memory bound on CPU, and the batch
  size is locked at pretraining. With a capped batch the full chain passes (see Gates).

## Gates

| Gate | Command | Result |
|---|---|---|
| Local | `uv run pytest -rs` | **66 passed, 4 skipped.** Skips by design: null world (zero-shot), the opt-in MEDS-DEV and real-data tiers, SGLang (needs CUDA). |
| MEDS-DEV | `UV_PYTHON=3.12 uv run pytest -m meds_dev -rs` | **1 failed on this CPU machine (15 GB RAM), out of memory.** Preprocessing and pretraining passed (3 min). `infer_trajectories` was killed (exit 137) right after starting generation. With a capped generation batch, the same chain passes (see below). |
| MIMIC-IV demo | `uv run pytest -m real_data -rs` | Not run: needs Matthew's approval. |

The MEDS-DEV test already passes `dataset_type=full`, so it does not have the ETHOS clone's wiring bug.

**Why the MEDS-DEV gate fails here.** It is a resource limit, not a logic bug, but two design choices make it
easy to hit:

1. **No memory bound on CPU.** With `generation_batch_size = None` (the default), the clone batches as many
   futures as fit in 70% of free GPU memory, and on CPU it batches *all* of them. The gate asks for 100 futures
   × 10 prediction times = 1,000 futures in one batch.
   - Each future preallocates an attention cache of context + new tokens = 16,384 positions. On CPU this is
     fp32 (no bf16 autocast): 6 layers × 2 × 768 × 4 bytes ≈ 37 KB a token, ≈ 0.6 GB a future.
   - CPU attention during prefill also materializes 512 × 16,384 scores per head (≈ 0.4 GB a future).
   - Even 2 futures per batch peaked at 12 GB and was killed.
   - The test's docstring says the defaults are meant to "run on the GPU when available".
2. **The memory-only batch setting is locked at pretraining.** MEDS-DEV passes no `config_file`, so every step
   uses the defaults. Running `infer_trajectories` with a config that differs only in `generation_batch_size`
   fails with "Fitted algorithm/configuration mismatch". The config comment calls this setting "routine; speed
   and memory only", and draws don't depend on it, yet changing it means re-preprocessing and re-pretraining.

**Check with a capped batch:** the same commands on the same fixture, with `config_file` setting
`generation_batch_size=1` and `n_samples=4`, everything else at the defaults (Curiosity-S, two-stage context,
5 × 4,000 tokens, 365 days):

- preprocess 2 s; pretrain 190 s; `infer_trajectories` 25 s; `predict_zero_shot_materialized` 3 s. All passed.
- 10 well-formed predictions (probability plus label).

So the pipeline is correct end to end, and the gate needs either a GPU or a CPU memory bound.

**Suggested fix for Florent** (small):

- on CPU, size batches from available RAM, as on CUDA;
- exclude routine generation settings (`generation_batch_size`, the SGLang engine settings) from the
  fitted-configuration check.

## What matches the papers

| Element | Paper | Clone | Check |
|---|---|---|---|
| Architecture | Qwen2, random init (0226 §5.3) | `Qwen2ForCausalLM`, random init | ✓ |
| Sizes S / M / L | 62M / 119M / 1B; 6/12/16 layers; 768/768/2048 wide; 12/12/32 heads; MLP 4× (0226 Table 3) | 62.1M / 118.7M / 1.09B at the 7,105-token vocabulary (tied embeddings, full multi-head attention) | ✓ exact |
| 0826 size | ~4.3B, 40 layers, width not reported (0826 §3.1) | `xlarge` = 40 × 2,560: 4.21B (4.23B at the 0826 vocabulary of 14,704) | ✓ (width inferred) |
| Batch, schedule | 512 sequences, dense packing, cosine with 10× decay, AdamW (0226 §5.3.1) | Same | ✓ |
| Context | 8,192, then 16,384 with unscaled RoPE; 1,000 steps + 1.5 epochs (0826 §3.2) | Same; the 1,000 steps are expressed as 0.007 of a pass (2B of 289B tokens, Table 3) | ✓ (arithmetic checked) |
| BOS | Prepended to every sequence (0826 §2.2.1) | Same | ✓ |
| Header order | `<bos>` Sex, Race, Age, YearAtStart (0826 Fig. 11) | `[BOS] GENDER RACE AGE YEAR` on 0.1.2 | ✓ on 0.1.2 (see the race header issue below) |
| Age tokens | Days to 1 week, weeks to 4 weeks, 4-week steps to 1 year, 6-month steps to 5 years, then years up to 120 (0826 §2.1) | Same | ✓ |
| Year at start | 5-year buckets (0826 §2.1) | Same | ✓ |
| Time tokens | ETHOS ranges, "1–5 minutes" to "3–6 months", plus 6-month tokens rounded to the nearest integer (0226 §5.2.7) | Same: 13 ranges + `6mt` | ✓ (0226 Table 2 counts 13 time tokens; the clone has 14, an ambiguity in the paper) |
| Value buckets | 30: two 0.1% tails, 28 equal-width-in-z interior buckets; ≥ 500 observations (0826 §2.3.4) | Levels 0.001 to 0.999, 29 edges, 30 buckets, ≥ 500 | ✓ |
| Lab collection and result | Value-less marker at collection, result at result time (0826 §2.3.1) | MIMIC-IV-MEDS already has `LAB//SPECIMEN_COLLECTED` rows; used as is | ✓ |
| Death | Death token at the last instant of the death date; EOS only after a death (0826 §2.2.2) | Same | ✓ (but see the events after death below) |
| Censoring | Six-month time tokens only, no EOS (0826 §2.2.2) | Same | ✓ (but see the rounding below) |
| Generation | Monte Carlo, temperature 1, left truncation, geometric-midpoint time decoding, retries that continue incomplete futures, incomplete futures discarded (0226 §5.5, 0826 §4.1) | Same; eval mode (no dropout at inference) | ✓ |

## Departures from the paper text not flagged as deviations

1. **Events after the death date are dropped; the paper keeps them.** 0826 §2.2.2 says events may carry
   timestamps later than the recorded death, and places EOS "after the patient's last medical event". The
   clone drops every event after the death date and puts EOS right after `MEDS_DEATH`. The report lists this
   row as "ported".
   - On the demo: 59 rows in 6 of the 27 patients who died, mostly medications.
   - Small, and arguably cleaner (MIMIC's post-death rows are administrative), but it differs from the paper.
2. **Censoring padding is rounded, not floored.** 0826 says only whole six-month tokens are emitted, and a
   final gap under six months gets no padding. The code uses `round()`, so a gap of 3–6 months gets one
   token.
   - On the demo: no effect. The clone ends observation at last event + 365 days, so every censored patient
     gets exactly 2 padding tokens.
   - It only matters where the global data cutoff binds.

Minor inaccuracies in the report:

- It calls "4,000 tokens, four retries" "the paper's 365-day mortality setting". The paper's 365-day
  (ambulatory) setting is 60 simulations of up to 3,000 tokens with four retries; 4,000 tokens is the
  lab-value and pediatric setting. This doesn't change the code.
- The MEDS-DEV test docstring still says n = 60; the default is 100.

## Deliberate adaptations (documented, confirmed by Florent)

These are why the clone is "Curiosity-like" rather than Curiosity. Each is an ablation axis in its own right.

| # | Paper | Clone | Size on the demo |
|---|---|---|---|
| A1 | Fixed vocabulary of Cosmos event types; ICD split 3/2/2, ATC 3/2/rest | Every MEDS code is one whole token. An optional `hierarchy_file` restores ICD splitting (example shipped for MIMIC-IV; off by default). | 3,186 code tokens (0.4.0) |
| A2 | Per-type inclusion thresholds (numeric labs ≥ 400,000 events, non-numeric ≥ 22,000, procedures ≥ 10,000) | One threshold for everything: ≥ max(10, 1e-6 × events); rarer codes become `[UNK]` | 1.9% of events `[UNK]` |
| A3 | Vitals: one token with clinical bins (Table 2); labs: z-buckets without the unit | Every numeric code with ≥ 500 values gets the 30 z-buckets; the code token keeps its unit | 185 bucketed codes |
| A4 | **6-hour downsampling for 5 vital types only** (SBP, DBP, height, weight, BMI), rolling window | **Every numeric code**, clock-aligned 6-hour windows | **15.4% of all training events hidden**. On 0.4.0: 108k ICU chart values, 12.5k infusions, 4.3k labs. On 0.1.2 (ICU charts coded `LAB//`): 112k "labs". |
| A5 | Observation end = global data cutoff | min(global cutoff, last event + 365 days) | Every censored patient gets 2 padding tokens |
| A6 | Birth, gestational-age and birth-weight tokens; cause of death after death; patient-reported medication flag | Removed (no MIMIC equivalent); `MEDS_BIRTH` only dates the age token | — |
| A7 | Medication route/form, dose/strength, frequency/quantity tokens | Attribute tokens from optional `route`, `dose`, `frequency` columns | 65 attribute tokens on 0.4.0 |
| A8 | Compute-optimal: about 1 epoch at 4.3B | Size S by default; early stopping on tuning loss, up to 20 epochs | — |
| A9 | 20–80 simulations per task | 100 futures, up to 5 × 4,000 tokens, 365-day horizon, task-independent | — |

**A4 matters most for the ablations.** On MIMIC it removes a sixth of the events, mostly ICU charted data,
which the paper never downsampled because Cosmos has no ICU charts. Whether ICU charts are in the data at all
is the same question as for ETHOS (MIMIC-IV-MEDS version). The two models should get the same answer so the
comparison is fair.

## Data-version effects

- **Race header.** The race token is in the header only when the MEDS data has a `race` column (0.1.x). On
  0.4.0 race is a timed `RACE//` event, so the header becomes `[BOS] GENDER AGE YEAR` and race appears
  later as an ordinary event. Same root cause as the ETHOS static-data differences on 0.4.0.
- **Sequence length.** MIMIC patients are far longer than Cosmos patients: on the demo, 17,581 tokens on
  average and median 8,186, against Cosmos's 1,685. The default prompt window is 16,384 − 4,000 = 12,384
  tokens, so most ICU-heavy prompts are left-truncated and lose the header, as the paper allows.

| | 0.4.0 | 0.1.2 |
|---|---:|---:|
| Vocabulary | 4,584 | 4,184 |
| Race in header | no | yes |
| `[UNK]` events | 1.9% | 1.2% |
| Events hidden by downsampling | 15.4% | 15.4% |

## What this means for the ablation ladder

- "Curiosity as it is raw" can only mean "this clone at its defaults". It is an adaptation of the paper, not a
  reproduction, and that should be stated wherever results are reported.
- The axes where Curiosity differs from ETHOS and MEICAR are mostly settings already:
  - context 8k/16k (`context_length`, `extended_context_length`);
  - code hierarchy (`hierarchy_file`);
  - downsampling (`downsample_hours`, `None` turns it off);
  - value buckets (`min_bucket_observations`);
  - model size (`size`, `capacity`).

  The demographic header and the time tokens are fixed in code.
- Before the runs, align the data input across the three models: the same MIMIC-IV-MEDS version, and the
  same decision on ICU charts.

## Decisions for Matthew and Florent

1. A4: keep downsampling every numeric code, or restrict it to vitals as in the paper? (On MIMIC this
   decides how much ICU data Curiosity sees.)
2. Events after death and padding rounding: follow the paper text, or record them as deviations?
3. MIMIC-IV-MEDS version: same decision as for ETHOS. It also decides whether race is in the header.
4. MEDS-DEV gate: run it on a GPU node, or ask Florent for a CPU memory bound and to drop routine generation
   settings from the fitted-configuration check.

## Reproduce

- Papers: `pdftotext -layout` of arXiv:2611.15710v1 and 2508.12104v3.
- Tokenization:

  ```bash
  uv run curiosity-meds preprocess_data --profile zero_shot_materialized external_meds_dir=<MIMIC-IV-MEDS demo> output_data_dir=<out>
  ```

- Probe script (session scratchpad): `cur/probe.py <out> <meds>`. It reports vocabulary, `[UNK]` share,
  downsampling by family, rows after death, padding, header and lengths.
- Capped MEDS-DEV chain: the four step commands from `algorithms/zero_shot_materialized/model.yaml` on the
  gate's fixture, each with `config_file=<defaults + generation_batch_size=1, n_samples=4>`.
