"""Locked test of the shipped sanma weights against two defensive watch04 opponents."""

import argparse
import gzip
import json
import os
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from arena import KEY, RIICHI_NORTH, play
from compare import compare, load, measures, totals
from evaluate_selfplay import digest
from evaluate_shape import BATCH, policies, validate
from shape_direct import DTYPE, big_wins
from south_cases import histories
from strike import REFERENCE, START
from watch_risk import losses

FIRST, SEEDS = 4000000, 8192
PRIMARY = ("first_pct", "win_pct")
SELECTED = "honor16"
MOBILE = "45c1584c7a6adfe374542d5042a6a810450586f8afa1354bf60c8d398e00b408"


def inputs(root):
    models = policies(root)
    paths = {k: models[k] for k in (START, REFERENCE, SELECTED)}
    selection = json.loads((root / "selection.json").read_text())
    assert selection["selected"] == SELECTED
    assert digest(paths[SELECTED]) == MOBILE == selection["sha256"]
    # The choice predates the discovery of the simulator's illegal nuki.
    # Keep that signed-off selection table for provenance and never pool it
    # with the corrected evaluation. The ONNX remains locked.
    original = root / "selection-screen.json"
    if not original.exists():
        original = root / "screen/result.json"
    assert digest(original) == selection["screen_sha256"]
    assert json.loads(original.read_text())["manifest"]["sha256"][SELECTED] == MOBILE
    metadata = {
        "first": FIRST,
        "seeds": SEEDS,
        "batch": BATCH,
        "key": KEY,
        "points": 40000,
        "riichi_north": RIICHI_NORTH,
        "three_riichi_abort": False,
        "win_rule": "accept",
        "opponent": START,
        "sha256": {k: digest(p) for k, p in paths.items()},
        "primary": list(PRIMARY),
        "contrast": f"{SELECTED}_vs_{REFERENCE}",
    }
    return paths, metadata


def add_settlements(records, table, control):
    out = np.empty(table.shape, dtype=DTYPE)
    assert tuple(table.dtype.names) == tuple(out.dtype.names[:-2])
    for k in table.dtype.names:
        out[k] = table[k]
    for i, group in enumerate(out):
        for seat, row in enumerate(group):
            if not control or seat == 0:
                suffix = f"{i:04}" if control else "abc"[seat]
                path = records / f"{row['seed']}_{KEY}_{suffix}.json.gz"
                with gzip.open(path, "rt") as f:
                    hands, final = histories([json.loads(s) for s in f])
            assert final[seat] == row["points"] and len(hands) == row["hands"]
            hits = losses(hands, seat)
            assert len(hits) == row["deal_ins"] and sum(r[2] for r in hits) == row["deal_to_riichi"]
            row["heavy"] = sum(r[1] >= 8000 for r in hits)
            row["big_wins"] = big_wins(hands, seat)
    return out


def check(table, counts, first):
    assert table.dtype == DTYPE and table.shape == (BATCH, 3)
    assert np.all(table["seat"] == [0, 1, 2])
    assert np.all((table["rank"] >= 1) & (table["rank"] <= 3))
    assert (table["hands"] > 0).all() and (table["hands"] >= table["wins"] + table["deal_ins"]).all()
    assert (table["heavy"] <= table["deal_ins"]).all() and counts.get("heavy", 0) == table["heavy"].sum()
    assert (table["big_wins"] <= table["wins"]).all()
    assert all((table[k] >= 0).all() for k in table.dtype.names[4:])
    validate(
        table,
        Counter(counts),
        {"first": first, "seeds": BATCH, "three_riichi_abort": False},
        require_extension=False,
    )


def batch(job):
    from libriichi.arena import end_points, three_riichi_abort

    assert end_points == 40000 and not three_riichi_abort
    folder, paths, first = job
    rows = []
    offers = {}
    for k, model in paths.items():
        target = folder / f"{first}-{k}.npz"
        if target.exists():
            with np.load(target, allow_pickle=False) as f:
                table = f["table"]
                counters = json.loads(str(f["counts"]))
        else:
            with tempfile.TemporaryDirectory() as d:
                base = Path(d)
                args = SimpleNamespace(
                    baseline=paths[START],
                    candidate=None if k == START else model,
                    learned_agari=False,
                    shape=True,
                    details=True,
                    defense=True,
                    out=base / "seats.csv",
                    batch=BATCH,
                    start=first,
                    seeds=BATCH,
                    records=base,
                )
                with open(os.devnull, "w") as sink, redirect_stdout(sink):
                    counters = play(args)
                table = add_settlements(base, load(args.out), k == START)
            check(table, counters, first)
            tmp = target.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, table=table, counts=json.dumps(counters))
            tmp.replace(target)
        check(table, counters, first)
        rows.append(table)
        offers[k] = counters
    return np.stack(rows), offers


def adjusted(a, b, repetitions=20000):
    """Family-wise intervals for two pre-specified differences using the same grouped resamples."""
    assert a.shape == b.shape and np.array_equal(a["seed"], b["seed"])
    assert np.array_equal(a["seat"], b["seat"])
    arms = [totals(x) for x in (a, b)]
    rng = np.random.default_rng(391231)
    draws = []
    n = len(a)

    def rates(t, idx):
        return np.stack(
            [100 * t[k][idx].sum(1) / t[d][idx].sum(1) for k, d in (("first", "games"), ("wins", "hands"))]
        )

    for start in range(0, repetitions, 100):
        idx = rng.integers(0, n, size=(min(100, repetitions - start), n), dtype=np.int32)

        draws.append(rates(arms[1], idx) - rates(arms[0], idx))
    estimates = np.concatenate(draws, axis=1)
    q = 0.05 / (2 * len(PRIMARY))
    return {metric: np.quantile(estimates[j], [q, 1 - q]).tolist() for j, metric in enumerate(PRIMARY)}


def summary(meta, rows, blocks):
    names = list(meta["sha256"])
    n = meta["seeds"]
    assert names == [START, REFERENCE, SELECTED] and rows.shape == (len(names), n, 3)
    assert len(blocks) == n // BATCH
    arms = dict(zip(names, rows, strict=True))
    metrics = {}
    for k, table in arms.items():
        for i, block in enumerate(blocks):
            check(table[i * BATCH : (i + 1) * BATCH], block[k], meta["first"] + i * BATCH)
        assert sum(b[k].get("west_games", 0) for b in blocks) > 0
        total = {field: int(v.sum()) for field, v in totals(table).items()}
        metrics[k] = {**measures(total), "counts": total}
    comparisons = {
        f"{b}_vs_{a}": compare(arms[a], arms[b], paired_challengers=a != START)
        for a, b in combinations(arms, 2)
    }
    ci = adjusted(arms[REFERENCE], arms[SELECTED])
    return {
        "manifest": meta,
        "hanchans": 7 * n,
        "metrics": metrics,
        "comparisons": comparisons,
        "primary_bootstraps": 20000,
        "bonferroni_ci97_5": ci,
    }


def run(root, workers, verify):
    models, meta = inputs(root)
    folder = root / "transfer"
    guard = folder / "manifest.json"
    data = folder / "games.npz"
    dest = folder / "result.json"
    if verify:
        assert json.loads(guard.read_text()) == meta
        with np.load(data, allow_pickle=False) as f:
            result = summary(meta, f["rows"], json.loads(str(f["blocks"])))
        assert json.loads(dest.read_text()) == result
        return result
    saved = folder / "batches"
    saved.mkdir(exist_ok=True, parents=True)
    if guard.exists():
        assert json.loads(guard.read_text()) == meta
    else:
        assert not any(saved.iterdir())
        guard.write_text(json.dumps(meta, indent=2) + "\n")
    jobs = [(saved, models, first) for first in range(FIRST, FIRST + SEEDS, BATCH)]
    rows, blocks = [], []
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for i, (table, offers) in enumerate(pool.map(batch, jobs), 1):
            rows.append(table)
            blocks.append(offers)
            if i % 4 == 0:
                print("transfer", i * BATCH, SEEDS, round(time.monotonic() - start, 1), flush=True)
    rows = np.concatenate(rows, axis=1)
    np.savez_compressed(data, rows=rows, blocks=json.dumps(blocks))
    result = summary(meta, rows, blocks)
    dest.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    r = run(a.root.resolve(), a.workers, a.verify)
    for k, metrics in r["metrics"].items():
        print(k, {m: round(metrics[m], 4) for m in ("first_pct", "win_pct", "deal_in_pct", "last_pct")})
    print(r["bonferroni_ci97_5"])
