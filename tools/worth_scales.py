"""What the scales of a design's worth could be set by, tried on the rows of a search that has been run.

    PYTHONPATH=. python tools/worth_scales.py ROWS.jsonl [draws]

`worth3.worth` is the geometric mean of what each reading counts, x / (1 + x) with x the reading over its `HALF` to the power `STEEP`.
Some halves are the world's (a machine carries its weight or does not: 1); the others were medians of a few starts, read once and written
in.  Three ways to have those others (the user, 2026-12-30: by the data, as the search goes, not once):
  typed    as they stand in the code
  median   the median of the readings above nothing among all rows so far
  rank     no half at all: a reading counts its place among all rows so far, 0 .. 1 (the share of rows it is at least as good as)
Told of each: how its ranking stands against the typed one's (Spearman), and how much its ranking moves when the rows it is set from are
drawn again with putting back (the mean Spearman between the ranking from all rows and from a draw, read on the rows of the draw; and how
often the best ten keep at least seven).
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, "experiments/field")
import trial3 as t3  # noqa: E402
import worth3        # noqa: E402

WORLDS = ("lift_weight", "pull_weight", "aloft", "leave")          # halves that are the world's own
LESS = ("metre",)                                                  # less is better


def ranks(a):
    order = np.argsort(a, kind="stable")
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    return r


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def keys(rows):
    return [k for k in worth3.HALF if any(r.get(k) is not None for r in rows)]


def worths(rows, how, of=None):
    """The worth of each row, the scales set from the rows ``of`` (all of them, if none are given)."""
    of = rows if of is None else of
    ks = keys(rows)
    out = np.ones(len(rows))
    n = np.zeros(len(rows))
    for k in ks:
        ref = np.array([r[k] for r in of if r.get(k) is not None and r[k] > 0], float)
        for i, r in enumerate(rows):
            v = r.get(k)
            if v is None:
                continue
            v = max(v, 1e-9)
            if how == "typed" or k in WORLDS or len(ref) < 8:
                c = worth3.counts(k, v)
            elif how == "median":
                x = (v / np.median(ref)) ** worth3.STEEP[k]
                c = x / (1 + x)
            else:
                c = max(float(np.mean(ref >= v) if k in LESS else np.mean(ref <= v)), 1e-9)
            out[i] *= max(c, 1e-9)
            n[i] += 1
    return out ** (1.0 / np.maximum(n, 1))


if __name__ == "__main__":
    rows = [json.loads(line) for line in open(sys.argv[1])]
    rows = [r for r in rows if any(r.get(k) is not None for k in worth3.FIVE)]
    draws = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    rng = np.random.default_rng(20261230)
    base = {h: worths(rows, h) for h in ("typed", "median", "rank")}
    print(f"{len(rows)} rows; readings: {', '.join(keys(rows))}")
    print(f"{'how':7s} {'against typed':>14s} {'moved by a draw':>16s} {'best ten keep 7':>16s}")
    for h, w in base.items():
        moved, kept = [], []
        for _ in range(draws):
            pick = rng.integers(0, len(rows), len(rows))
            some = [rows[i] for i in pick]
            again = worths(rows, h, of=some)
            moved.append(spearman(w, again))
            kept.append(len(set(np.argsort(-w)[:10]) & set(np.argsort(-again)[:10])) >= 7)
        print(f"{h:7s} {spearman(base['typed'], w):14.3f} {np.mean(moved):16.4f} {np.mean(kept):16.2f}")
