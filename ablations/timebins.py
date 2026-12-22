"""The three models' time-gap bins, as lower bounds in seconds.

``meicar``: ``_data.yaml`` of MEDS-EIC-AR 0.5.1. ``ethos``: ``TIME_INTERVALS_SPEC`` of the ETHOS clone.
``curiosity``: ``TIME_BUCKETS`` of the Curiosity clone. The last bin of ``ethos`` and ``curiosity`` is six months
and repeats for longer gaps; MEDS-EIC-AR never repeats. A gap below the first bound has no token.

>>> {name: len(bins) for name, bins in BINS.items()}
{'meicar': 23, 'ethos': 19, 'curiosity': 14}
"""

M, H, D = 60, 3600, 86400
Y = 365.25 * D

BINS = {
    "meicar": [0, M, 5 * M, 10 * M, 30 * M, H, 3 * H, 6 * H, 12 * H, D, 2 * D, 4 * D, 7 * D, 14 * D, 30 * D,
               60 * D, 120 * D, Y, 2 * Y, 5 * Y, 10 * Y, 20 * Y, 40 * Y],
    "ethos": [5 * M, 15 * M, 45 * M, 75 * M, 2 * H, 3 * H, 5 * H, 8 * H, 12 * H, 18 * H, D, 2 * D, 4 * D, 7 * D,
              12 * D, 20 * D, 30 * D, 60 * D, 180 * D],
    "curiosity": [M, 5 * M, 15 * M, H, 2 * H, 6 * H, 12 * H, D, 3 * D, 7 * D, 14 * D, 30 * D, 90 * D, 180 * D],
}  # fmt: skip
REPEATS = {"meicar": False, "ethos": True, "curiosity": True}
