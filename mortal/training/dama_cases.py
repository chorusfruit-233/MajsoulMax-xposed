"""Collect paired-branch starting states from the previous push08 wall set."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from arena import KEY, Engine
from attack_stats import tile_id
from balance import START, eligible
from replay_balance import TILES, public_prefix
from selfplay import pack

FIRST, COUNT = 1600000, 1024


def load_state(prefix, seat):
    from libriichi.state import PlayerState

    ps = PlayerState(seat)
    for ev in prefix:
        ps.update(json.dumps(ev))
    return ps


def scan(job, *, start=START):
    source, model, first = job
    engine = Engine(model, "candidate", True)
    cases = []
    for seed in range(first, first + 8):
        for seat in range(3):
            path = source / f"{start}-{first}" / f"{seed}_{KEY}_{'abc'[seat]}.json.gz"
            with gzip.open(path, "rt") as f:
                data = [json.loads(line) for line in f]
            assert data[0]["seed"] == [seed, KEY] and data[0]["names"][seat] == "candidate"
            for i, e in enumerate(data):
                if e["type"] == "start_kyoku":
                    j = i
                    reaches = set()
                if e["type"] == "reach_accepted":
                    reaches.add(e["actor"])
                if (
                    e.get("actor") != seat
                    or seat in reaches
                    or len(reaches) != 1
                    or e["type"] not in ("dahai", "reach")
                ):
                    continue
                if not ((e.get("meta", {}).get("mask_bits") or 0) & (1 << 37)):
                    continue
                prefix = public_prefix(data[j:i], seat)
                state = load_state(prefix, seat)
                obs, mask = state.encode_obs(5, False)
                if not (eligible(obs, mask) and mask[37]):
                    continue
                s = engine.session.run(None, {"obs": obs[None], "mask": mask[None]})[0][0]
                assert s.argmax() == (37 if e["type"] == "reach" else TILES.index(e["pai"]))
                quiet = int(s[:37].argmax())
                if not obs[645, tile_id(quiet)]:
                    continue
                state.update(json.dumps({"type": "reach", "actor": seat}))
                x, m = state.encode_obs(5, False)
                actual = int(engine.session.run(None, {"obs": x[None], "mask": m[None]})[0][0].argmax())
                assert actual < 37 and m[actual]
                if e["type"] == "reach":
                    assert data[i + 1]["pai"] == TILES[actual]
                tile = tile_id(quiet)
                row = pack(obs)
                a, v, p = np.rint(obs[[658, 763, 746]] * 255)
                num = float(a[0] * v[tile] * 30000)
                den = 255 * float(p[tile])
                estimate = round(num / den) if p[tile] >= 8 else None
                old = prefix[0]
                k = "ESW".index(old["bakaze"]) * 3 + old["kyoku"] - 1
                cases.append(
                    {
                        "seed": seed,
                        "seat": seat,
                        "round": k,
                        "honba": old["honba"],
                        "kyotaku": old["kyotaku"],
                        "scores": old["scores"],
                        "index": len(prefix),
                        "reach": bool(s.argmax() == 37),
                        "discard": quiet,
                        "after": actual,
                        "high": bool(p[tile] >= 8 and num >= 8000 * den),
                        "estimate": estimate,
                        "gap": float(s[37] - s[quiet]),
                        "planes": np.flatnonzero((obs != x).any(axis=1)).tolist(),
                        "prefix": prefix,
                        "mask": np.where(mask)[0].tolist(),
                        "obs": row,
                    }
                )
    return cases


def collect(source, root, count=COUNT, *, start=START, first=FIRST):
    from functools import partial

    jobs = [(source, root / "pool" / f"{start}.onnx", i) for i in range(first, first + count, 8)]
    result = []
    with ProcessPoolExecutor(4) as pool:
        for j, batch in enumerate(pool.map(partial(scan, start=start), jobs), 1):
            result.extend(batch)
            if j % 16 == 0:
                print(
                    "scanned",
                    8 * j,
                    len(result),
                    sum(e["high"] for e in result),
                    sum(e["high"] and e["discard"] == e["after"] for e in result),
                    flush=True,
                )
    np.save(root / "cases.npy", np.stack([d.pop("obs") for d in result]))
    (root / "cases.json.gz").write_bytes(gzip.compress(json.dumps(result).encode(), mtime=0))
    print(
        "found",
        len(result),
        "same",
        sum(e["discard"] == e["after"] for e in result),
        "high",
        sum(e["high"] for e in result),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    collect(args.records, args.root)
