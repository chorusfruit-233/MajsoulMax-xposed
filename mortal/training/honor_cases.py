"""Extract eligible yakuhai calls before looking at future scores or unseen tiles."""

import argparse
import gzip
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from arena import Engine
from dataset import CHANNELS
from replay_balance import public_prefix
from selfplay import pack
from shape_cases import SOURCES
from south_cases import histories, read_game, select
from strike import FIXED, START, check_pool
from tempo_cases import settlement


def route(x, m):
    def r(i):
        return x[CHANNELS.index(i)]

    if not (m[39] and m[43] and m.sum() == 2):
        return None
    t = int(r(639).argmax())
    if not (t >= 31 or r(23)[t] or r(24)[t]) or t < 27 or t == 30:
        return None
    if any(r(i)[0] for i in (622, 623, 625, 626, 629, 630, 637)) or not any(r(i)[0] for i in (631, 632, 633)):
        return None
    if r(520)[0] < 90 or (r(13)[0] and r(23)[28]) or r(571).any() or r(591).any():
        return None
    return {
        "tile": t,
        "shanten": next(i for i in (1, 2, 3) if r(630 + i)[0]),
        "double": bool(r(23)[t] and r(24)[t]),
        "dora": round(int(r(521)[0]) * 12 / 255) + int(r(641)[t] > 0),
    }


def block(args):
    from libriichi.state import PlayerState

    records, first, root = args
    dest = root / "store" / f"{first}.npz"
    if dest.exists():
        return
    engine = Engine(root / "pool/watch04.onnx", START, True)
    rows, xx, history = [], [], []
    for seed in range(first, first + 8):
        for seat in range(3):
            hands, end = histories(read_game(records, first, seed, seat, START))
            for j, events in enumerate(hands):
                hand = public_prefix(events, seat)
                start = hand[0]
                state = PlayerState(seat)
                for i, e in enumerate(hand):
                    if e["type"] in ("end_kyoku", "ryukyoku", "hora", "reach"):
                        break
                    c = state.update(json.dumps(e))
                    if not c.can_pon or hand[i + 1]["type"] == "hora":
                        continue
                    x, m = state.encode_obs(5, False)
                    a = pack(x)
                    details = route(a, m)
                    if details is None:
                        continue
                    assert e["type"] == "dahai"
                    old = 39 if hand[i + 1]["type"] == "pon" and hand[i + 1]["actor"] == seat else 43
                    act, y, _, _ = engine.react_batch([x], [m], None)
                    assert act[0] == old
                    gap = y[0][39] - y[0][43]
                    if abs(gap) > 3:
                        continue
                    rows.append(
                        {
                            "seed": seed,
                            "seat": seat,
                            "round": "ESW".index(start["bakaze"]) * 3 + start["kyoku"] - 1,
                            "honba": start["honba"],
                            "kyotaku": start["kyotaku"],
                            "scores": start["scores"],
                            "index": i + 1,
                            "prefix": hand[: i + 1],
                            "mask": [39, 43],
                            "old": old,
                            "gap": gap,
                            **details,
                        }
                    )
                    xx.append(a)
                    history.append([*settlement(events, seat), *end, len(hands) - j])
    tmp = dest.with_suffix(".tmp.npz")
    packed = np.frombuffer(json.dumps(rows, separators=(",", ":")).encode(), np.uint8)
    np.savez_compressed(tmp, x=np.stack(xx), rows=packed, history=np.array(history, np.int32))
    tmp.replace(dest)


def collect(root, paths, workers, limit):
    shutil.copytree(root.parent / "pool", root / "pool", dirs_exist_ok=True)
    check_pool(root / "pool")
    (root / "store").mkdir(parents=True, exist_ok=True)
    jobs = []
    for source, path in zip(SOURCES, paths, strict=True):
        manifest = json.loads((path.parent / "manifest.json").read_text())
        assert (manifest["first"], manifest["seeds"], manifest["sha256"][START]) == (
            source,
            1024,
            FIXED[START],
        )
        jobs.extend((path, s, root) for s in range(source, source + 1024, 8))
    t = time.monotonic()
    jobs = jobs[:limit]
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(block, jobs), 1):
            if i % 8 == 0:
                print("honor", i, len(jobs), round(time.monotonic() - t, 2), flush=True)
    rows, x, history = [], [], []
    for _, first, _ in jobs:
        with np.load(root / "store" / f"{first}.npz") as f:
            rows.extend(json.loads(f["rows"].tobytes()))
            x.append(f["x"])
            history.append(f["history"])
    assert len(rows) == sum(len(a) for a in x)
    ids = select(rows)
    (root / "cases.json.gz").write_bytes(
        gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), mtime=0)
    )
    np.save(root / "cases.npy", np.concatenate(x))
    np.save(root / "historical.npy", np.concatenate(history))
    print("choices", len(rows), len(ids), "skips", sum(rows[i]["old"] == 43 for i in ids), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("paths", nargs=3, type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=384)
    args = p.parse_args()
    collect(args.root, args.paths, args.workers, args.limit)
