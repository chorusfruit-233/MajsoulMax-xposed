"""Paired uncertainty for counters available only in eight-wall arena batches.

The denominator of a conditional rate can differ between policies. Bootstrap
the two sums together instead of averaging the batch percentages.
"""

import argparse
import gzip
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from compare import load
from evaluate_shape import BATCH, STAGES, validate

RATES = {
    "heavy_pct": ("heavy", "hands"),
    "free_deal_pct": ("free_hit", "free_hands"),
    "free_win_pct": ("free_wins", "free_hands"),
    "wide_chase_pct": ("wide_chase", "wide_offers"),
    "high_chase_pct": ("high_chase", "high_offers"),
    "high_wide_chase_pct": ("both_good_chase", "both_good_offers"),
    "one_back_pct": ("one_no_ready_back", "one_no_ready"),
    "open_pct": ("open_deal", "hands"),
    "silent_pct": ("silent_deal", "hands"),
}
REPEATS = 10000


def measure(arms, samples=REPEATS):
    keys = list(arms)
    n = len(arms[keys[0]])
    assert n > 0 and all(len(x) == n for x in arms.values())
    draws = np.random.default_rng(311229).integers(0, n, (samples, n), dtype=np.int32)
    out = {}
    for name, (numerator, denominator) in RATES.items():
        estimates = {}
        row = {"rates": {}, "paired": {}}
        for k, blocks in arms.items():
            hits, total = np.array(
                [(b.get(numerator, 0), b.get(denominator, 0)) for b in blocks], dtype=np.int64
            ).T
            if not ((hits >= 0) & (hits <= total)).all():
                raise ValueError(f"Invalid rate {k} {name}")
            if total.sum() == 0:
                break
            resampled = total[draws].sum(1)
            if (resampled == 0).any():
                # A missing denominator is not evidence of a zero rate.
                break
            estimates[k] = 100 * hits[draws].sum(1) / resampled
            a, b = int(hits.sum()), int(total.sum())
            row["rates"][k] = {"events": a, "opportunities": b, "pct": 100 * a / b}
        else:
            for a, b in combinations(keys, 2):
                row["paired"][f"{b}_vs_{a}"] = {
                    "delta": row["rates"][b]["pct"] - row["rates"][a]["pct"],
                    "ci95": np.quantile(estimates[b] - estimates[a], [0.025, 0.975]).tolist(),
                }
            out[name] = row
    return out


def audit(folder, verify):
    note = json.loads((folder / "result.json").read_text())
    m = note["manifest"]
    first, n, points = STAGES[folder.name]
    assert [first, n, points, BATCH] == [m[k] for k in ("first", "seeds", "points", "batch")]
    offsets = list(range(first, first + n, BATCH))
    src, dest = folder / "blocks.json.gz", folder / "risk.json"
    if verify:
        with gzip.open(src, "rt") as f:
            raw = json.load(f)
        assert list(raw) == list(m["sha256"])
    else:
        raw = {
            k: [json.loads((folder / "batches" / f"{k}-{i}.json").read_text()) for i in offsets]
            for k in m["sha256"]
        }
    arms = {}
    for k, counters in raw.items():
        counts = Counter()
        table = load(folder / (k + ".csv"))
        assert len(table) == n
        arms[k] = []
        for i, (offset, c) in enumerate(zip(offsets, counters, strict=True)):
            rows = table[i * BATCH : (i + 1) * BATCH]
            # A single batch need not have any West rounds.
            validate(rows, Counter(c), dict(m, first=offset, seeds=BATCH), require_extension=False)
            counts.update(c)
            arms[k].append(dict(c, hands=int(rows["hands"].sum())))
        assert dict(counts) == note["offers"][k]
    rates = measure(arms)
    assert set(rates) == set(RATES)
    for k in arms:
        assert rates["heavy_pct"]["rates"][k]["pct"] == note["metrics"][k]["heavy_pct"]
    result = {"walls_per_block": BATCH, "blocks": len(offsets), "samples": REPEATS, "rates": rates}
    if verify:
        assert json.loads(dest.read_text()) == result
    else:
        src.write_bytes(gzip.compress(json.dumps(raw, separators=(",", ":")).encode(), mtime=0))
        dest.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    print(audit(a.root / a.stage, a.verify)["rates"]["heavy_pct"])
