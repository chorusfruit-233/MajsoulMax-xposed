"""All six seat assignments of each finalist playing against attack08 and watch04."""

import argparse
import gzip
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
from arena import COLUMNS, DEFENSE, KEY, RIICHI_NORTH, Engine, counts
from compare import compare, measures, totals
from evaluate_selfplay import digest
from evaluate_shape import BATCH, policies
from south_cases import histories, scores_after
from watch_risk import losses

FIRST, SEEDS = 3800000, 2048
FIELDS = (*COLUMNS, "pon", "tsumo", *DEFENSE, "heavy", "big_wins")
DTYPE = [(k, "<i8") for k in FIELDS]


def big_wins(hands, seat):
    # A hand with a win must gain at least 8,000 points net, including
    # the effect of sticks paid and collected in this hand.
    return sum(
        int(scores_after(hand)[seat] - hand[0]["scores"][seat] >= 8000)
        for hand in hands
        if any(e["type"] == "hora" and e["actor"] == seat for e in hand)
    )


def data_log(path, seed, names, scores):
    rows = counts(path, seed, names, True, True)
    with gzip.open(path, "rt") as f:
        hands, final = histories([json.loads(line) for line in f])
    assert final == list(scores)
    for seat, row in enumerate(rows):
        hits = losses(hands, seat)
        assert len(hits) == row[2]
        row.append(sum(d[1] >= 8000 for d in hits))
        row.append(big_wins(hands, seat))
    return rows


def play(job):
    from libriichi.arena import ThreeWay, end_points, three_riichi_abort

    assert end_points == 40000 and not three_riichi_abort
    folder, paths, first = job
    cached = folder / f"{first}.npy"
    if cached.exists():
        return np.load(cached, allow_pickle=False)
    players = {k: Engine(p, k) for k, p in paths.items()}
    slots = tuple(players)
    results = np.zeros((BATCH, 6, 3), dtype=DTYPE)
    with tempfile.TemporaryDirectory() as tmp:
        a = ThreeWay(disable_progress_bar=True, log_dir=tmp)
        for j, engines in enumerate(permutations(players.values())):
            batch = a.py_vs_py_vs_py(*engines, (first, KEY), BATCH)
            assert len(batch) == BATCH
            for i, (seed, key, names, scores, ranks, ids) in enumerate(batch):
                assert names == [engines[x].name for x in ids]
                assert key == KEY and seed == first + i
                path = Path(tmp) / f"{seed}_{key}_{i:04}.json.gz"
                rows = data_log(path, seed, names, scores)
                for seat, k in enumerate(names):
                    results[i, j, slots.index(k)] = (seed, seat, ranks[seat] + 1, scores[seat], *rows[seat])
    validate(results, first, BATCH)
    partial = cached.with_suffix(".tmp")
    with partial.open("wb") as f:
        np.save(f, results, allow_pickle=False)
    partial.replace(cached)
    return results


def validate(rows, first, n):
    assert rows.shape == (n, 6, 3) and rows.dtype == DTYPE
    assert (rows["seed"] == np.arange(first, first + n)[:, None, None]).all()
    assert np.all(np.sort(rows["rank"], axis=-1) == [1, 2, 3])
    assert np.all(rows["points"].sum(-1) == 105000)
    # Rank ties favour the earlier starting seat.
    value = 3 * rows["points"] - rows["seat"]
    assert np.array_equal(rows["rank"], 1 + np.argsort(np.argsort(-value, axis=-1), axis=-1))
    ids = rows["seat"] @ np.array([1, 3, 9])
    expected = np.sort(np.array(list(permutations(range(3)))) @ np.array([1, 3, 9]))
    assert (np.sort(ids, axis=1) == expected).all()
    assert (rows["hands"] > 0).all() and not np.ptp(rows["hands"], axis=-1).any()
    assert all((rows[k] >= 0).all() for k in FIELDS[4:])
    assert (rows["wins"] + rows["deal_ins"] <= rows["hands"]).all()
    assert (rows["heavy"] <= rows["deal_ins"]).all()
    assert (rows["big_wins"] <= rows["wins"]).all()
    assert (rows["deal_to_riichi"] <= np.minimum(rows["threat_hands"], rows["deal_ins"])).all()
    assert (rows["tsumo"] <= rows["wins"]).all()
    ron = (rows["wins"] - rows["tsumo"]).sum(-1)
    dealt = rows["deal_ins"].sum(-1)
    assert (ron >= dealt).all() and (ron <= 2 * dealt).all()


def summarize(rows, meta):
    first, n = meta["first"], meta["seeds"]
    validate(rows, first, n)
    arms = {k: rows[:, :, i] for i, k in enumerate(meta["sha256"])}
    metrics = {}
    for k, arm in arms.items():
        counts = {key: int(v.sum()) for key, v in totals(arm).items()}
        metrics[k] = {**measures(counts), "counts": counts}
    comparisons = {
        f"{b}_vs_{a}": compare(arms[a], arms[b], paired_challengers=True) for a, b in combinations(arms, 2)
    }
    return {"manifest": meta, "hanchans": 6 * n, "metrics": metrics, "comparisons": comparisons}


def rotation(root, workers, verify, paths, label):
    meta = {
        "first": FIRST,
        "seeds": SEEDS,
        "batch": BATCH,
        "key": KEY,
        "points": 40000,
        "riichi_north": RIICHI_NORTH,
        "three_riichi_abort": False,
        "win_rule": "accept",
        "fields": list(FIELDS),
        "sha256": {k: digest(p) for k, p in paths.items()},
    }
    d = root / "mixed" / label
    guard = d / "manifest.json"
    dest = d / "result.json"
    data = d / "games.npz"
    if verify:
        assert json.loads(guard.read_text()) == meta
        with np.load(data, allow_pickle=False) as f:
            result = summarize(f["results"], meta)
        assert result == json.loads(dest.read_text())
    else:
        folder = d / "batches"
        folder.mkdir(exist_ok=True, parents=True)
        if guard.exists():
            assert json.loads(guard.read_text()) == meta
        else:
            assert not any(folder.iterdir())
            guard.write_text(json.dumps(meta, indent=2) + "\n")
        jobs = [(folder, paths, s) for s in range(FIRST, FIRST + SEEDS, BATCH)]
        batches = []
        t = time.monotonic()
        with ProcessPoolExecutor(workers) as pool:
            for i, batch in enumerate(pool.map(play, jobs), 1):
                batches.append(batch)
                if i % 4 == 0:
                    print("mixed", label, i * BATCH, SEEDS, round(time.monotonic() - t, 1), flush=True)
        rows = np.concatenate(batches)
        result = summarize(rows, meta)
        np.savez_compressed(data, results=rows)
        dest.write_text(json.dumps(result, indent=2) + "\n")
    return result


def run(root, workers, verify):
    paths = policies(root)
    del paths["baseline"]
    reference, parent, shape, honor = paths
    results = {}
    rows = []
    for label, name in (("shape", shape), ("honor", honor)):
        subset = {k: paths[k] for k in (reference, parent, name)}
        results[name] = rotation(root, workers, verify, subset, label)
        with np.load(root / "mixed" / label / "games.npz", allow_pickle=False) as f:
            rows.append(f["results"])
    # All three seat assignments must be identical when swapping the third policy.
    np.testing.assert_array_equal(rows[0]["seat"], rows[1]["seat"])
    pair = compare(rows[0][:, :, 2], rows[1][:, :, 2], paired_challengers=True)
    pair["unique_hanchans"] = 12 * SEEDS
    merged = {"hanchans": 12 * SEEDS, "challengers": list(results), "honor_vs_shape": pair}
    out = root / "mixed/result.json"
    if verify:
        assert merged == json.loads(out.read_text())
    else:
        out.write_text(json.dumps(merged, indent=2) + "\n")
    return {**merged, "tables": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    r = run(a.root, a.workers, a.verify)
    for rival, result in r["tables"].items():
        for k, row in result["metrics"].items():
            print(
                rival,
                k,
                {
                    name: round(row[name], 4)
                    for name in ("first_pct", "win_pct", "deal_in_pct", "heavy_pct", "last_pct")
                },
            )
