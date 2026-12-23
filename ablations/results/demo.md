# What ran on the demo

MIMIC-IV demo, 80 training and 10 tuning patients. Enough to check that everything works and to size the runs, not to
decide between designs.

## The three clones

The first 25 arms run from start to end: tokenize, train to their budget (1e11 FLOPs, a plumbing test), generate and
score `mortality/in_icu/first_24h_gap_2h`. For the time, numeric and demographic arms that change the tokens, undoing
the override gives back the unmodified model's tokens exactly, so each changes only its own choice.

The runs above used MIMIC-IV-MEDS 0.1.2. On 0.4.0, the version chosen since, MEDS-EIC-AR, Curiosity and ETHOS with its
generic spec also run from start to end, on a length-of-stay and an ICU-transfer task, all with at most 384 tokens of
history. ETHOS's own MIMIC-IV spec fails on 0.4.0.

Three arms were added later and ran on 0.4.0 only, on the ICU-transfer task: MEDS-EIC-AR's age token, alone and
with the static demographics, and Curiosity's demographics in every window. In Curiosity, all 2,769 training windows open with the patient's demographics (1 of
2,748 before, 0.8% more windows), with the age and year of that window. In both models, every input during generation
opens with them too, also after the window has moved past the start of the history.

## How much history the same number of tokens covers

Median hours before the prediction time, over 128 ICU stays (24 h after admission). In brackets, the MEDS rows.

| Tokens | MEDS-EIC-AR | ETHOS | ETHOS, fused values | Curiosity | Curiosity, no downsampling |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 384 | 6.4 (370) | 9.8 (522) | 17.5 (1,042) | 4.3 (241) | 3.7 (210) |
| 512 | 8.8 (494) | 12.9 (705) | 22.0 (1,309) | 5.5 (325) | 4.8 (275) |
| 1,024 | 16.5 (980) | 22.8 (1,386) | 149.5 (2,148) | 11.4 (652) | 9.7 (543) |
| 2,048 | 33.3 (1,913) | 247.7 (2,248) | 583.9 (2,406) | 21.4 (1,295) | 17.6 (1,073) |

- At the same context length the three models do not see the same history. ETHOS sees the most, because it drops more
  than half of the lab and chart rows. Fused values double what it sees.
- Curiosity's 6-hour downsampling adds 15% to 22% more time for the same tokens.

## Budget

Bits per clinical event on the common ground, same model, seeds at one learning rate:

| Budget | Steps | Seeds |
| ---: | ---: | --- |
| 1e12 | 47 | 8.61, 6.97, 7.06 (rate 1e-2) |
| 1e13 | 472 | 2.91, 2.90 (rate 3e-3) |

At 1e12 the seeds differ by more than any design choice could. This supports Florent's point that 1e12 is too small.

## One choice at a time

This is a separate small model, not the three clones. Data: 0.1.2.

One small model (width 64, 4 layers, about 1e13 FLOPs, 4,096 tokens per step). The base has fused values,
MEDS-EIC-AR's time bins, every code, no demographics, 512 tokens and one random window per patient. The table shows
the change in bits per clinical event against the base (3.89 bits). Negative is better. In brackets, the 95% range
over the 10 tuning patients. Two seeds each, learning rate 1e-2.

| Choice | Change in bits per event |
| --- | --- |
| Demographics once, at the start of the record | -0.01 [-0.02, 0.00] |
| Demographics and age in every window | +0.02 [0.00, +0.02] |
| Context 1,024 | +0.28 [+0.25, +0.33] |
| Context 2,048 | +0.65 [+0.60, +0.77] |
| Codes split into parts (ICD) | 0.00 [-0.01, +0.02] |
| Codes that occur together merged (BPE), on all events | +0.09 [+0.09, +0.10] |
| ETHOS's filter, choosing among the same codes | +0.08 [-0.02, +0.13] |
| Factorized values | -0.08 [-0.13, -0.02] |
| ETHOS's time bins | +0.06 [+0.04, +0.09] |
| Curiosity's time bins | -0.02 [-0.03, +0.01] |
| *Optional:* windows from anywhere in the data (ETHOS) | -0.06 [-0.11, -0.02] |
| *Optional:* packed windows in order (Curiosity) | +0.45 [+0.40, +0.53] |
| *Optional:* packed windows, shuffled | -0.07 [-0.13, -0.02] |
| *Optional:* Qwen2 instead of Llama | -0.03 [-0.06, -0.01] |
| *Optional:* GPT-2 instead of Llama | +0.29 [+0.26, +0.31] |

How to read it:

- **Packed windows need shuffling.** Curiosity cuts the packed records into windows and trains on them in order, so one
  step can hold neighbouring windows of one patient. Shuffling the same windows removes the whole loss (0.5 bits). The
  effect should be smaller with 64 windows per step and shorter records, so it has to be checked at full scale.
- **Longer context does not pay off at this budget.** It costs more per token, so there are fewer steps (362 and 247
  instead of 472) and fewer windows per step. This can reverse at larger budgets.
- **Dropping codes gives no clear gain.** Without the same-codes correction, the filtered model looks 0.29 bits
  better, only because it never has to consider the dropped codes. With it, codes are predicted worse (+0.20) and
  values better (-0.12).
- **Factorized values are slightly better** at the same compute. They need more tokens, but the smaller vocabulary makes
  each token cheaper.
- **Coarser time bins say less about time**, so part of their gain is by construction. Counting events and time
  together: base 3.02 bits per event, ETHOS's bins 3.01, Curiosity's 2.96 (all events).
- **Demographics make almost no difference** to next-event prediction. A task such as mortality may differ.
- 6-hour downsampling is not in the table: it changes which events are predicted, so bits are not comparable. It needs
  a task score.

## The five choices together

`factorial.py`: the same small model at 1e13 with 16 of the 32 on/off combinations, picked so that every choice and every pair
can be measured separately. Each combination was trained at four learning rates (2.5e-3 to 2e-2); the best one on the tuning
patients got a second seed. The table is for the 10 held-out patients: the average change in bits per clinical event when a
choice is switched on, over all combinations. Negative is better. Ranges are 95%, over patients and seeds.

| Choice | Events | Events and time |
| --- | --- | --- |
| Demographics and age in every window | -0.01 [-0.02, +0.01] | -0.01 [-0.02, 0.00] |
| Context 1,024 | +0.32 [+0.28, +0.38] | +0.33 [+0.29, +0.40] |
| Codes that occur together merged (BPE) | +0.02 [+0.01, +0.03] | +0.02 [+0.01, +0.03] |
| Factorized values | -0.07 [-0.08, -0.05] | -0.07 [-0.09, -0.06] |
| ETHOS's time bins | +0.06 [+0.04, +0.07] | -0.01 [-0.03, 0.00] |

- **The choices mostly do not change each other's effect.** Of the ten pairs, one is clear after correcting for looking at 15
  effects: factorized values gain 0.05 with ETHOS's time bins and 0.09 with MEDS-EIC-AR's. The tuning patients show the
  same pair, and two weaker ones that the held-out patients do not confirm.
- **The learning rate has to be tuned for each version.** At a fixed 1e-2, BPE looks 0.22 bits worse on the tuning patients;
  with tuned rates it is 0.02. BPE wants a lower rate (5e-3) and fails at 2e-2. The lowest rate was never the best one.
- Three-way effects were not measured. They would be mixed into the pairs above.

## Larger budgets

Same setup at 3e13 and 1e14 FLOPs, one seed each. Change in bits per clinical event against the base of that budget:

| Choice | 1e13 | 3e13 | 1e14 (memorizing) |
| --- | --- | --- | --- |
| Base, bits per event | 3.89 | 3.72 | 4.19 |
| Context 1,024 | +0.28 [+0.25, +0.33] | +0.08 [+0.04, +0.16] | -0.26 [-0.46, -0.17] |
| Context 2,048 | +0.65 [+0.60, +0.77] | +0.27 [+0.23, +0.36] | -0.27 [-0.56, -0.12] |
| Factorized values | -0.08 [-0.13, -0.02] | -0.09 [-0.15, -0.03] | -0.13 [-0.27, -0.04] |

- **At 1e14 the model memorizes the 80 training patients.** The base passes over them 20 times. Its training loss keeps
  falling (1.33 to 0.81) while it predicts new patients worse (3.72 to 4.19 bits). Do not read the 1e14 column as a
  result: longer context looks better there mostly because it makes fewer passes (15 and 10) and memorizes less.
- **The same effect may already help longer context at 3e13** (3 passes at 2,048 tokens against 6 for the base). Whether
  longer context pays off needs the full data.
- Budgets above 3e13 cannot be tested on the demo.

## Limits

80 training patients, no usable result at the planned 1e14 and above, one or two seeds, and bits per event instead of task
performance. Except in the factorial, the learning rate was not tuned per choice. A lower rate (3e-3) was tried on the base and on GPT-2, both
longer contexts and BPE; it was worse for all but BPE, where it changed almost nothing. These results show what to look
at in the full-scale runs, not which design to choose.
