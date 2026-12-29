"""Count major losses and payments to unannounced hands on the same test walls."""

import numpy as np


def losses(hands, seat):
    """One record per hand lost by ron. Multiple winners can span categories."""
    rows = []
    for i, hand in enumerate(hands):
        recipients = {
            e["actor"] for e in hand if e["type"] == "hora" and e["target"] == seat and e["actor"] != seat
        }
        if not recipients:
            continue
        declared = {e["actor"] for e in hand if e["type"] == "reach_accepted"}
        opened = {e["actor"] for e in hand if e["type"] in ("pon", "daiminkan", "kakan")}
        # Same definition as train_watch. Include our own paid riichi stick.
        cost = 1000 * int(seat in declared) - sum(e["deltas"][seat] for e in hand if e["type"] == "hora")
        rows.append(
            [
                i,
                cost,
                bool(recipients & declared),
                bool(recipients & opened),
                bool(recipients - declared - opened),
            ]
        )
    return rows


def summarize(games, tables):
    n = len(tables[0]) // 3
    counts = np.zeros((n, 2, 4), dtype=np.int64)
    for i, g in enumerate(games):
        for j, logs in enumerate(g["losses"]):
            t = tables[j][i]
            assert (g["seed"], g["seat"]) == (t["seed"], t["seat"])
            assert len(logs) == t["deal_ins"] == len({r[0] for r in logs})
            assert sum(r[2] for r in logs) == t["deal_to_riichi"]
            counts[i // 3, j, 0] += t["hands"]
            for hand, cost, declared, opened, closed in logs:
                assert 0 <= hand < t["hands"] and cost > 0 and (declared or opened or closed)
                counts[i // 3, j, 1:] += [int(cost >= 8000), int(opened), int(closed)]
    rng = np.random.default_rng(281227)
    samples = np.concatenate([counts[rng.integers(0, n, size=(100, n))].sum(1) for _ in range(100)])
    total = counts.sum(0)
    out = {}
    for k, label in enumerate(("heavy", "open", "silent"), 1):
        rate = 100 * total[:, k] / total[:, 0]
        draws = 100 * samples[:, :, k] / samples[:, :, 0]
        out[label] = {
            "counts": total[:, [0, k]].tolist(),
            "baseline": float(rate[0]),
            "candidate": float(rate[1]),
            "delta": float(rate[1] - rate[0]),
            "ci95": np.quantile(draws[:, 1] - draws[:, 0], [0.025, 0.975]).tolist(),
        }
    return out
