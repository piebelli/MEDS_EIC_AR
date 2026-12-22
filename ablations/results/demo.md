# What ran on the demo

MIMIC-IV demo, 80 training and 10 tuning patients. Enough to check that everything works and to size the runs, not to
decide between designs.

## The three clones

All 25 ready arms run from start to end: tokenize, train to their budget (1e11 FLOPs, a plumbing test), generate and
score `mortality/in_icu/first_24h_gap_2h`. For the time, numeric and demographic arms that change the tokens, undoing
the override gives back the unmodified model's tokens exactly, so each changes only its own choice.

History at the start of generation is 384 tokens for MEDS-EIC-AR and Curiosity. ETHOS always fills its window: 506
tokens of history and 6 of demographics. This is not consistent yet, and ETHOS has no setting for it.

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
