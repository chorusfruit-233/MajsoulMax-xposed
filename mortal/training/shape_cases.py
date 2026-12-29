"""Recover pre-discard public observations and record the frozen watch04 policy."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from dama_cases import load_state
from replay_balance import TILES, public_prefix
from selfplay import pack
from south_cases import histories, read_game
from strike import START, check_pool
from tempo_cases import settlement

SOURCES = (2600000, 2800000, 3000000)


def decisions(data, seed, seat):
    hands, final = histories(data)
    for j, hand in enumerate(hands):
        start = hand[0]
        for i, e in enumerate(hand):
            if e.get("actor") != seat:
                continue
            if e["type"] == "reach":
                break
            if e["type"] != "dahai":
                continue
            m = e.get("meta") or {}
            bits = m.get("mask_bits", 0)
            if bits >> 37 or bits.bit_count() < 2 or m.get("shanten", 99) > 1:
                continue
            n = i - int(hand[i - 1]["type"] == "dora")
            prefix = public_prefix(hand[:n], seat)
            state = load_state(prefix, seat)
            obs, mask = state.encode_obs(5, False)
            if not obs[631, 0] or obs[638, 0]:
                continue
            x = pack(obs)
            y = np.full(44, -1e8, np.float32)
            y[[a for a in range(37) if bits & (1 << a)]] = m["q_values"]
            old = TILES.index(e["pai"])
            assert y.argmax() == old and np.array_equal(mask, y > -1e8)
            d = {
                "seed": seed,
                "seat": seat,
                "round": "ESW".index(start["bakaze"]) * 3 + start["kyoku"] - 1,
                "honba": start["honba"],
                "kyotaku": start["kyotaku"],
                "scores": start["scores"],
                "index": i,
                "prefix": prefix,
                "mask": np.flatnonzero(mask).tolist(),
                "old": old,
            }
            result = [*settlement(hand, seat), *final, len(hands) - j]
            yield d, x, y, result


def block(task):
    root, path, first = task
    dest = root / "store" / f"{first}.npz"
    if dest.exists():
        with np.load(dest, allow_pickle=False) as f:
            return len(f["x"])
    data = [
        i
        for k in range(first, first + 8)
        for seat in range(3)
        for i in decisions(read_game(path, first, k, seat, START), k, seat)
    ]
    rows, x, y, history = zip(*data, strict=True)
    temp = dest.with_suffix(".tmp.npz")
    packed = np.frombuffer(json.dumps(rows, separators=(",", ":")).encode(), np.uint8)
    np.savez_compressed(temp, x=np.stack(x), y=np.stack(y), history=np.array(history, np.int32), rows=packed)
    temp.replace(dest)
    return len(rows)


def collect(root, paths, workers):
    check_pool(root / "pool")
    (root / "store").mkdir(exist_ok=True)
    jobs = []
    for first, path in zip(SOURCES, paths, strict=True):
        manifest = json.loads((path.parent / "manifest.json").read_text())
        from strike import FIXED

        assert (manifest["first"], manifest["seeds"], manifest["sha256"][START]) == (
            first,
            1024,
            FIXED[START],
        )
        jobs.extend((root, path, k) for k in range(first, first + 1024, 8))
    start = time.monotonic()
    count = 0
    with ProcessPoolExecutor(workers) as p:
        for i, n in enumerate(p.map(block, jobs), 1):
            count += n
            if i % 8 == 0:
                print(
                    "seeds",
                    i * 8,
                    "choices",
                    count,
                    "seconds",
                    round(time.monotonic() - start, 2),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("records", nargs=3, type=Path)
    p.add_argument("--workers", default=4, type=int)
    a = p.parse_args()
    collect(a.root.resolve(), a.records, a.workers)
