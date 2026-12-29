"""Paired sanma arena measurements. A seed, including all its seats, is one sampling unit."""

import argparse
import json
from pathlib import Path

import numpy as np

DEFENSE = ("threat_hands", "deal_to_riichi", "win_points", "deal_points")


def load(path):
    table = np.genfromtxt(path, names=True, dtype=np.int64, delimiter=",", ndmin=1)
    if not len(table) or len(table) % 3:
        raise ValueError("Expected three seat outcomes per seed")
    groups = table.reshape(-1, 3)
    if not np.all(groups["seat"] == [0, 1, 2]) or not np.all(groups["seed"] == groups["seed"][:, :1]):
        raise ValueError("Missing or misplaced seat")
    _, counts = np.unique(groups["seed"], return_counts=True)
    if not np.all(counts == 3):
        raise ValueError("Duplicate seed")
    if not (np.isin(table["rank"], [1, 2, 3]).all() and (table["hands"] > 0).all()):
        raise ValueError("Invalid rank or hand count")
    if np.any(table["wins"] + table["deal_ins"] > table["hands"]):
        raise ValueError("Too many outcomes for hand count")
    if "tsumo" in table.dtype.names and (
        np.any(table["tsumo"] < 0) or np.any(table["tsumo"] > table["wins"])
    ):
        raise ValueError("Invalid self-draw wins")
    if set(DEFENSE).intersection(table.dtype.names):
        if not set(DEFENSE).issubset(table.dtype.names):
            raise ValueError("Missing defensive counters")
        if (
            any(np.any(table[k] < 0) for k in DEFENSE)
            or np.any(table["threat_hands"] > table["hands"])
            or np.any(table["deal_to_riichi"] > np.minimum(table["threat_hands"], table["deal_ins"]))
        ):
            raise ValueError("Invalid defensive counters")
    return groups


def totals(games):
    # Keep integer numerators and denominators per seed until after resampling.
    metrics = {
        "games": np.ones_like(games["rank"]),
        "hands": games["hands"],
        "first": games["rank"] == 1,
        "second": games["rank"] == 2,
        "last": games["rank"] == 3,
        "wins": games["wins"],
        "deal_ins": games["deal_ins"],
        "rank": games["rank"],
        "points": games["points"],
        "riichi": games["riichi"],
        "north": games["north"],
    }
    if "pon" in games.dtype.names and "tsumo" in games.dtype.names:
        metrics.update(pon=games["pon"], tsumo=games["tsumo"])
    if set(DEFENSE).issubset(games.dtype.names):
        metrics.update({k: games[k] for k in DEFENSE})
    for name in ("heavy", "big_wins"):
        if name in games.dtype.names:
            metrics[name] = games[name]
    return {k: v.sum(axis=1) for k, v in metrics.items()}


def measures(t):
    games, hands = t["games"], t["hands"]
    result = {
        "first_pct": 100 * t["first"] / games,
        "last_pct": 100 * t["last"] / games,
        "mean_rank": t["rank"] / games,
        "mean_points": t["points"] / games,
        "win_pct": 100 * t["wins"] / hands,
        "deal_in_pct": 100 * t["deal_ins"] / hands,
        "riichi_pct": 100 * t["riichi"] / hands,
        "north_per_hand": t["north"] / hands,
    }
    if "pon" in t and "tsumo" in t:
        result["pon_per_100_hands"] = 100 * t["pon"] / hands
        result["tsumo_pct"] = 100 * t["tsumo"] / hands
        result["ron_pct"] = 100 * (t["wins"] - t["tsumo"]) / hands
    if "heavy" in t:
        result["heavy_pct"] = 100 * t["heavy"] / hands
    if "big_wins" in t:
        result["big_win_pct"] = 100 * t["big_wins"] / hands
    if "threat_hands" in t:
        # Use the same denominator as overall deal-in rate. Conditional
        # rates are descriptive and reported with both raw counts.
        result["deal_to_riichi_pct"] = 100 * t["deal_to_riichi"] / hands
        result["win_points_per_hand"] = t["win_points"] / hands
        result["deal_points_per_hand"] = t["deal_points"] / hands
    return result


def compare(control, candidate, samples=10000, paired_challengers=False):
    if not np.array_equal(control["seed"], candidate["seed"]):
        raise ValueError("Use exactly the same seeds in each arm")
    if not paired_challengers and not np.all(np.sort(control["rank"], axis=1) == [1, 2, 3]):
        raise ValueError("Control ranks must describe one all-baseline game per seed")
    if not paired_challengers and (
        not np.all(control["hands"] == control["hands"][:, :1])
        or not np.all(control["points"].sum(axis=1) == 105000)
    ):
        raise ValueError("Control seats disagree on the game result")

    n = len(control)
    per_seed = [totals(g) for g in (control, candidate)]
    # Only compare the extra event counters when both arms recorded them.
    for key in ("pon", "tsumo", *DEFENSE, "heavy", "big_wins"):
        if any(key not in arm for arm in per_seed):
            for arm in per_seed:
                arm.pop(key, None)
    counts = [{k: int(v.sum()) for k, v in t.items()} for t in per_seed]
    old, new = map(measures, counts)
    # Sampling individual hands or seats would ignore the shared wall and
    # correlations between dealer repeats, scores and later decisions.
    rng = np.random.default_rng(6155)
    differences = {metric: [] for metric in old}
    for start in range(0, samples, 200):
        idx = rng.integers(0, n, size=(min(samples - start, 200), n))
        a, b = (measures({k: v[idx].sum(axis=1) for k, v in t.items()}) for t in per_seed)
        for metric, values in differences.items():
            values.append(b[metric] - a[metric])
    estimates = {}
    for metric in old:
        ci = np.quantile(np.concatenate(differences[metric]), [0.025, 0.975])
        estimates[metric] = {
            "baseline": old[metric],
            "candidate": new[metric],
            "delta": new[metric] - old[metric],
            "ci95": ci.tolist(),
        }
    return {
        "seeds": n,
        "unique_hanchans": n * (6 if paired_challengers else 4),
        "bootstrap_samples": samples,
        "baseline_seat_counts": counts[0],
        "candidate_seat_counts": counts[1],
        "first_gained": int(((candidate["rank"] == 1) & (control["rank"] != 1)).sum()),
        "first_lost": int(((candidate["rank"] != 1) & (control["rank"] == 1)).sum()),
        "measures": estimates,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(load(args.control), load(args.candidate)), indent=2))
