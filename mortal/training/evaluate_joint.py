"""Balanced sanma comparison against both test.17 policies, one challenger at a time."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from arena import KEY, play
from compare import compare
from tournament import merge

# The self-play league uses a fixed opponent even when the app policy changes.
MODELS = Path(__file__).resolve().parent / "reference"
BASE = MODELS / "sanma.onnx"
HEAD = MODELS / "sanma-win.onnx"
FIRST, SEEDS, BATCH = 80000, 1024, 8


def group(job, *, defense=False, attack=False, pressure=False, balance=False, record=(), shape=False):
    folder, policies, first, size = job
    for name, model in policies.items():
        dest = folder / f"{name}-{first}.csv"
        stats = dest.with_suffix(".json")
        records = folder.parent / "records" / dest.stem if name in record else None
        previous = dest.exists() and stats.exists()
        if previous and (records is None or (records / "complete").exists()):
            continue
        if records is not None:
            records.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        with open(os.devnull, "w") as sink, redirect_stdout(sink):
            offers = play(
                SimpleNamespace(
                    baseline=BASE,
                    candidate=None if name == "baseline" else model,
                    learned_agari=name != "baseline" and not shape,
                    shape=shape,
                    details=True,
                    defense=defense,
                    attack=attack,
                    pressure=pressure,
                    balance=balance,
                    records=records,
                    out=tmp,
                    batch=size,
                    start=first,
                    seeds=size,
                )
            )
        if previous and (tmp.read_bytes() != dest.read_bytes() or json.loads(stats.read_text()) != offers):
            raise ValueError("Recording replays changed the results")
        stats.write_text(json.dumps(offers) + "\n")
        tmp.replace(dest)
        if records is not None:
            (records / "complete").touch()
    return size


def summary(folder, jobs):
    tables = {}
    offers = {}
    for name in ("baseline", "head", "joint"):
        data = merge(folder, name, jobs)
        if list(data["seed"][:, 0]) != list(range(FIRST, FIRST + SEEDS)):
            raise ValueError(f"Unexpected seed range for {name}")
        tables[name] = data
        count = Counter()
        for batches, _, first, _ in jobs:
            count.update(json.loads((batches / f"{name}-{first}.json").read_text()))
        offers[name] = dict(count)
    result = {
        "seeds": SEEDS,
        "hanchans": SEEDS * 7,
        "offers": offers,
        "joint_vs_baseline": compare(tables["baseline"], tables["joint"]),
        "joint_vs_head": compare(tables["head"], tables["joint"], paired_challengers=True),
        "head_vs_baseline": compare(tables["baseline"], tables["head"]),
    }
    (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    for key in ("joint_vs_baseline", "joint_vs_head"):
        print(key, result[key]["measures"], flush=True)


def main(args):
    folder = args.out
    batches = folder / "batches"
    batches.mkdir(exist_ok=True, parents=True)
    policies = {"baseline": BASE, "head": HEAD}
    if args.joint:
        policies["joint"] = args.joint
    manifest = {
        "first": FIRST,
        "seeds": SEEDS,
        "batch": BATCH,
        "key": KEY,
        "sha256": {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in policies.items()},
    }
    path = folder / "manifest.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if any(existing.get(k) != v for k, v in manifest.items() if k != "sha256") or any(
            manifest["sha256"].get(k) != v for k, v in existing["sha256"].items()
        ):
            raise ValueError("Choose a new output directory for changed models or seeds")
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    jobs = [(batches, policies, start, BATCH) for start in range(FIRST, FIRST + SEEDS, BATCH)]
    os.environ["RAYON_NUM_THREADS"] = "1"
    start = time.monotonic()
    done = 0
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for n in pool.imap_unordered(group, jobs):
            done += n
            print(done, "/", SEEDS, "groups", round(time.monotonic() - start, 2), "seconds", flush=True)
    if args.joint:
        summary(folder, jobs)
    else:
        for name in policies:
            merge(folder, name, jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--joint", type=Path, help="Omit to prepare both reference arms while training")
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args())
