"""Replay every deployment seat with the calibrated ONNX. Count no new independent walls."""

import argparse
import json
import os
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from arena import KEY, RIICHI_NORTH, play
from compare import load, measures, totals
from evaluate_joint import BASE
from evaluate_selfplay import digest
from evaluate_shape import BATCH, STAGES, policies, validate
from rare_net import verify_parent
from rare_samples import PARENT
from shape_direct import DTYPE, rotation
from shape_transfer import FIRST, SEEDS, add_settlements
from strike import REFERENCE, START
from train_rare import FINAL


def artifacts(root, stage):
    pool = policies(root)
    parent = pool["honor16"]
    updated = root / "run" / (FINAL + ".onnx")
    cfg = json.loads((root / "rare/calibration.json").read_text())
    assert digest(updated) == cfg["sha256"] and digest(parent) == PARENT == cfg["parent"]
    verify_parent(parent, updated)
    rival = pool[START] if stage == "transfer" else BASE
    first, n, threshold = STAGES.get(stage, (FIRST, SEEDS, 40000))
    meta = {
        "first": first,
        "seeds": n,
        "batch": BATCH,
        "points": threshold,
        "key": KEY,
        "riichi_north": RIICHI_NORTH,
        "three_riichi_abort": threshold == 30000,
        "opponent": digest(rival),
        "parent": PARENT,
        "model": digest(updated),
        "win_rule": "model" if stage in STAGES else "accept",
    }
    return updated, rival, meta


def run_batch(job):
    from libriichi import arena

    folder, updated, rival, meta, first = job
    assert getattr(arena, "three_riichi_abort", True) == meta["three_riichi_abort"]
    assert getattr(arena, "end_points", 30000) == meta["points"]
    path = folder / f"{first}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            return f["rows"], json.loads(str(f["counts"]))
    with tempfile.TemporaryDirectory() as temp:
        d = Path(temp)
        opts = SimpleNamespace(
            baseline=rival,
            candidate=updated,
            shape=True,
            details=True,
            defense=True,
            out=d / "seats.csv",
            batch=BATCH,
            start=first,
            seeds=BATCH,
            records=d,
            learned_agari=meta["win_rule"] == "model",
        )
        with open(os.devnull, "w") as sink, redirect_stdout(sink):
            counts = play(opts)
        rows = add_settlements(d, load(opts.out), False)
    validate(rows, Counter(counts), dict(meta, first=first, seeds=BATCH), require_extension=False)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, rows=rows, counts=json.dumps(counts))
    tmp.replace(path)
    return rows, counts


def audit(root, stage, meta, rows, counters):
    n = meta["seeds"]
    assert rows.dtype == DTYPE and rows.shape == (n, 3)
    assert (rows["heavy"] <= rows["deal_ins"]).all() and (rows["big_wins"] <= rows["wins"]).all()
    assert len(counters) == n // BATCH
    total = Counter()
    for i, c in enumerate(counters):
        sl = rows[i * BATCH : (i + 1) * BATCH]
        validate(
            sl, Counter(c), dict(meta, first=meta["first"] + i * BATCH, seeds=BATCH), require_extension=False
        )
        assert c.get("heavy", 0) == sl["heavy"].sum()
        total.update(c)
    validate(rows, total, meta)
    if stage in STAGES:
        old = load(root / stage / "honor16.csv")
        history = json.loads((root / stage / "result.json").read_text())
        previous = Counter(history["offers"]["honor16"])
        if stage == "screen":
            record = json.loads((root / stage / "calls.json").read_text())
            assert record["big_wins"][1] == rows["big_wins"].sum()
    else:
        history = json.loads((root / stage / "result.json").read_text())
        with np.load(root / stage / "games.npz", allow_pickle=False) as f:
            old = f["rows"][list(history["manifest"]["sha256"]).index("honor16")]
            previous = Counter()
            for b in json.loads(str(f["blocks"])):
                previous.update(b["honor16"])
    old_meta = history["manifest"]
    assert old_meta["sha256"]["honor16"] == PARENT
    for k in ("first", "seeds", "batch", "points", "key", "three_riichi_abort", "riichi_north"):
        assert old_meta[k] == meta[k]
    for field in old.dtype.names:
        np.testing.assert_array_equal(rows[field], old[field])
    for field in ("would_decline_ron", "would_decline_tsumo"):
        assert total[field] <= previous[field]
        if stage in STAGES:
            assert total[field] == 0
        previous[field] = total[field]
    assert previous == total
    t = {k: int(v.sum()) for k, v in totals(rows).items()}
    return {
        "manifest": meta,
        "hanchans": n * 3,
        "mismatches": 0,
        "counts": t,
        "metrics": measures(t),
        "offers": dict(total),
    }


def mixed(root, workers, verify):
    pool = policies(root)
    updated, _, _ = artifacts(root, "mixed")
    paths = {REFERENCE: pool[REFERENCE], START: pool[START], FINAL: updated}
    result = rotation(root, workers, verify, paths, "updated")
    with (
        np.load(root / "mixed/honor/games.npz", allow_pickle=False) as prior,
        np.load(root / "mixed/updated/games.npz", allow_pickle=False) as after,
    ):
        np.testing.assert_array_equal(prior["results"], after["results"])
    return {"hanchans": result["hanchans"], "mismatches": 0, "metrics": result["metrics"][FINAL]}


def run(root, stage, workers, verify):
    if stage == "mixed":
        return mixed(root, workers, verify)
    updated, rival, meta = artifacts(root, stage)
    d = root / "rare" / stage
    guard = d / "manifest.json"
    data = d / "games.npz"
    result = d / "result.json"
    if verify:
        assert json.loads(guard.read_text()) == meta
        with np.load(data, allow_pickle=False) as f:
            answer = audit(root, stage, meta, f["rows"], json.loads(str(f["counts"])))
        assert answer == json.loads(result.read_text())
        return answer
    chunks = d / "batches"
    chunks.mkdir(parents=True, exist_ok=True)
    if guard.exists():
        assert json.loads(guard.read_text()) == meta
    else:
        assert not any(chunks.iterdir())
        guard.write_text(json.dumps(meta, indent=2) + "\n")
    first, n = meta["first"], meta["seeds"]
    jobs = [(chunks, updated, rival, meta, s) for s in range(first, first + n, BATCH)]
    raw, counts = [], []
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for i, (rows, offers) in enumerate(pool.map(run_batch, jobs), 1):
            raw.append(rows)
            counts.append(offers)
            if i % 4 == 0:
                print("replay", stage, i * BATCH, n, round(time.monotonic() - start, 1), flush=True)
    rows = np.concatenate(raw)
    np.savez_compressed(data, rows=rows, counts=json.dumps(counts))
    answer = audit(root, stage, meta, rows, counts)
    result.write_text(json.dumps(answer, indent=2) + "\n")
    return answer


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=(*STAGES, "mixed", "transfer"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    r = run(args.root.resolve(), args.stage, args.workers, args.verify)
    print("reproduced", args.stage, r["hanchans"], r["mismatches"], r["metrics"]["win_pct"])
