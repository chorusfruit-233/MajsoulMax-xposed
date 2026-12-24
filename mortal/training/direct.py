"""Sanma robustness check. Play the three finalists together in all seat orders."""

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
from arena import KEY, Engine

START, SEEDS, BATCH = 30000, 256, 8


def play(job):
    from libriichi.arena import ThreeWay

    first, models = job
    arena = ThreeWay(disable_progress_bar=True)
    players = {key: Engine(path, key) for key, path in models.items()}
    games = []
    # The arena randomizes seats deterministically from the seed range.
    # Permute the inputs to cover all six assignments for every seed.
    for engines in permutations(players.values()):
        results = arena.py_vs_py_vs_py(*engines, (first, KEY), BATCH)
        for seed, key, names, scores, ranks, ids in results:
            if key != KEY or names != [engines[i].name for i in ids]:
                raise ValueError("Unexpected engine assignment")
            games.append((seed, tuple(names), tuple(scores), tuple(ranks)))
    return games


def summarize(games, players, seeds):
    groups = defaultdict(dict)
    for seed, names, scores, ranks in games:
        if sum(scores) != 105000 or sorted(ranks) != [0, 1, 2]:
            raise ValueError("Invalid game result")
        if names in groups[seed]:
            raise ValueError("Duplicate assignment")
        groups[seed][names] = {
            k: (rank + 1, points) for k, rank, points in zip(names, ranks, scores, strict=True)
        }
    expected = set(permutations(players))
    if groups.keys() != set(seeds) or any(group.keys() != expected for group in groups.values()):
        raise ValueError("Incomplete seat rotation")
    stats = {}
    for k in players:
        data = np.array([[g[k] for g in groups[s].values()] for s in seeds])
        ranks = data[:, :, 0]
        stats[k] = {
            "mean_rank": ranks.mean(axis=1),
            "first_pct": 100 * (ranks == 1).mean(axis=1),
            "last_pct": 100 * (ranks == 3).mean(axis=1),
            "mean_points": data[:, :, 1].mean(axis=1),
        }
    metrics = {k: {m: float(v.mean()) for m, v in row.items()} for k, row in stats.items()}
    order = sorted(players, key=lambda k: (metrics[k]["mean_rank"], -metrics[k]["first_pct"], k))
    rng = np.random.default_rng(6155)
    idx = rng.integers(0, len(seeds), size=(10000, len(seeds)))
    diffs = {}
    for opp in players[:2]:
        diffs[opp] = {}
        for metric, vals in stats[players[-1]].items():
            d = vals - stats[opp][metric]
            diffs[opp][metric] = {
                "delta": float(d.mean()),
                "ci95": np.quantile(d[idx].mean(axis=1), [0.025, 0.975]).tolist(),
            }
    return {"order": order, "metrics": metrics, "candidate_minus": diffs}


def run(args):
    folder = args.directory / "direct"
    folder.mkdir(exist_ok=True)
    candidate = json.loads((args.directory / "screen/result.json").read_text())["best_new"]
    models = {
        "baseline": args.baseline,
        "continued": args.continued,
        candidate: args.directory / (candidate + ".onnx"),
    }
    screen = json.loads((args.directory / "screen/manifest.json").read_text())["hashes"]
    hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in models.items()}
    if any(hashes[k] != screen[k] for k in hashes):
        raise ValueError("Models changed since screening")
    manifest = {"start": START, "seeds": SEEDS, "key": KEY, "hashes": hashes, "batch": BATCH}
    jobs = [(first, models) for first in range(START, START + SEEDS, BATCH)]
    os.environ["RAYON_NUM_THREADS"] = "1"
    games = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for block in pool.imap_unordered(play, jobs):
            games.extend(block)
            print(len(games), "/", 6 * SEEDS, flush=True)
    games.sort()
    result = summarize(games, list(models), range(START, START + SEEDS))
    with (folder / "games.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["seed", "east", "south", "west", "score0", "score1", "score2", "rank0", "rank1", "rank2"]
        )
        for seed, names, scores, ranks in games:
            writer.writerow([seed, *names, *scores, *(r + 1 for r in ranks)])
    for name, data in [("manifest", manifest), ("result", result)]:
        (folder / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("continued", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args())
