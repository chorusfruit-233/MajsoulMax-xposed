"""Screen sanma candidates and test the selected one on a disjoint set of walls."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from arena import KEY, play
from compare import compare, load, measures, totals

SCREEN = (10000, 256)
FINAL = (20000, 768)
NEW = ("shape", "points", "blend")


def group(job):
    folder, models, first, n = job
    for name, model in models.items():
        out = folder / f"{name}-{first}.csv"
        if out.is_file():
            continue
        pending = out.with_suffix(".tmp")
        pending.unlink(missing_ok=True)
        with open(os.devnull, "w") as sink, redirect_stdout(sink):
            play(
                SimpleNamespace(
                    baseline=models["baseline"],
                    candidate=None if name == "baseline" else model,
                    out=pending,
                    batch=n,
                    start=first,
                    seeds=n,
                )
            )
        pending.rename(out)
    return n


def merge(folder, name, jobs):
    dest = folder / (name + ".csv")
    with dest.open("wb") as output:
        for i, (_, _, start, n) in enumerate(jobs):
            part = (folder / "batches" / f"{name}-{start}.csv").read_bytes().splitlines(keepends=True)
            if len(part) != n * 3 + 1:
                raise ValueError("Missing result rows")
            output.writelines(part[1 if i else 0 :])
    return load(dest)


def run(args):
    folder = args.directory / args.stage
    chunks = folder / "batches"
    chunks.mkdir(parents=True, exist_ok=True)
    if args.stage == "screen":
        first, n = SCREEN
        selected = NEW
    else:
        first, n = FINAL
        selected = [json.loads((args.directory / "screen/result.json").read_text())["best_new"]]
    models = {"baseline": args.baseline, "continued": args.continued}
    models.update({name: args.directory / (name + ".onnx") for name in selected})
    hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in models.items()}
    if args.stage == "final":
        screened = json.loads((args.directory / "screen/manifest.json").read_text())["hashes"]
        if any(hashes[k] != screened[k] for k in hashes):
            raise ValueError("Weights changed since selection")
    manifest = {"start": first, "seeds": n, "key": KEY, "hashes": hashes, "batch": args.batch}
    path = folder / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Different configuration in this directory")
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    jobs = [(chunks, models, s, min(args.batch, first + n - s)) for s in range(first, first + n, args.batch)]
    os.environ["RAYON_NUM_THREADS"] = "1"
    start = time.monotonic()
    done = 0
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for count in pool.imap_unordered(group, jobs):
            done += count
            print(
                args.stage, done, "/", n, "wall groups", round(time.monotonic() - start, 1), "s", flush=True
            )
    tables = {name: merge(folder, name, jobs) for name in models}
    for data in tables.values():
        if list(data["seed"][:, 0]) != list(range(first, first + n)):
            raise ValueError("Unexpected seed range")
    scores = {
        name: measures({key: int(x.sum()) for key, x in totals(data).items()})
        for name, data in tables.items()
    }
    order = sorted(models, key=lambda k: (scores[k]["mean_rank"], -scores[k]["first_pct"], k))
    best = next(k for k in order if k in selected)
    results = {"order": order, "best_new": best, "metrics": scores}
    if args.stage == "final":
        for name in ["baseline", "continued"]:
            results["vs_" + name] = compare(
                tables[name], tables[best], paired_challengers=name == "continued"
            )
        results["continued_vs_baseline"] = compare(tables["baseline"], tables["continued"])
    (folder / "result.json").write_text(json.dumps(results, indent=2) + "\n")
    print(order, scores, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["screen", "final"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("continued", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch", type=int, default=8)
    run(parser.parse_args())
