"""Mine alternative legal discards without seeing the other hands or the wall."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from arena import Engine
from dama_cases import load_state
from dataset import CHANNELS
from replay_balance import TILES, public_prefix
from selfplay import pack
from south_cases import MAP, histories, read_game, scores_after, select
from tempo import SOURCE, SPLIT, START, STOP, check_pool

MAX_GAP = 2.5
MIN_GAIN = 4


def route(x, mask, y, kan=False):
    """Choose one candidate using only the packed public v5 features."""

    def row(i):
        return x[CHANNELS.index(i)].astype(np.int32)

    if kan or mask[37:].any() or mask[:37].sum() < 2 or row(637)[0] or row(646)[0]:
        return None
    a, b = bool(row(625)[0]), bool(row(626)[0])
    if a and b or not (row(630)[0] or row(631)[0]):
        return None
    if row(23)[28] and row(13)[0]:
        return None
    if row(571).any() or row(591).any() or (not (a or b) and row(520)[0] < 64):
        return None
    old = int(y.argmax())
    t = MAP[old]
    keep = row(643) > 0
    advance = row(644) > 0
    ready = advance if row(631)[0] else keep
    yaku = row(645) > 0
    p, ev = row(746), row(763)
    live = np.rint(x[-2].astype(float) / 3).astype(int)
    if ready[t] and live[t] >= 5 and p[t] >= 8 and row(658)[0] * ev[t] * 30000 >= 8000 * 255 * p[t]:
        return None
    legal = (keep | advance) & (live > 0) & (~ready | yaku)
    if ready[t]:
        legal &= ready
    if a or b:
        legal &= row(532 if a else 539) > 0
    legal &= (p >= p[t] + MIN_GAIN) & (5 * ev >= 4 * ev[t])
    options = mask[:37] & legal[MAP] & (y[:37] >= y[old] - MAX_GAP)
    if not options.any():
        return None
    # Prefer greater estimated win probability, then relative expected value.
    alt = int(np.where(options, (p * 256 + ev)[MAP], -1).argmax())
    u = MAP[alt]
    kind = "ready" if ready[u] else "one"
    return {
        "lo": old,
        "hi": alt,
        "plan": kind,
        "threat": a or b,
        "leader": bool(row(13)[0]),
        "south": bool(row(23)[28]),
        "copies": [int(live[t]), int(live[u])],
        "prob": [int(p[t]), int(p[u])],
        "ev": [int(ev[t]), int(ev[u])],
        "margin": float(y[alt] - y[old]),
        "old_ready": bool(ready[t]),
        "recover": bool(not advance[t] and not keep[t]),
        "river": bool((a or b) and row(532 if a else 539)[u]),
    }


def recorded(meta):
    bits = meta.get("mask_bits") or 0
    if bits >> 37 or bits.bit_count() < 2 or meta.get("shanten", 99) > 1:
        return None
    idx = [i for i in range(37) if bits & (1 << i)]
    y = np.full(44, -1e8, np.float32)
    y[idx] = meta["q_values"]
    if np.partition(y, -2)[-2] < y.max() - MAX_GAP - 0.0001:
        return None
    return y


def settlement(hand, seat):
    scores = scores_after(hand)
    pot, rest = divmod(105000 - int(scores.sum()), 1000)
    assert not rest and pot >= 0
    won = any(e["type"] == "hora" and e["actor"] == seat for e in hand)
    deal = any(e["type"] == "hora" and e["actor"] != seat and e["target"] == seat for e in hand)
    reach = any(e["type"] == "reach_accepted" and e["actor"] == seat for e in hand)
    return [*scores.tolist(), pot, int(won), int(deal), int(reach)]


def choices(data, seed, seat, net, alternative=None):
    hands, _ = histories(data)
    found = []
    for hand in hands:
        start = hand[0]
        threats = set()
        for i, e in enumerate(hand):
            if e["type"] == "reach" and e["actor"] == seat:
                break
            if e["type"] == "reach_accepted":
                threats.add(e["actor"])
            if len(threats) > 1:
                break
            if e.get("actor") != seat or e["type"] != "dahai":
                continue
            scores = recorded(e.get("meta") or {})
            if scores is None:
                continue
            n = i - int(hand[i - 1]["type"] == "dora")
            prefix = public_prefix(hand[:n], seat)
            state = load_state(prefix, seat)
            obs, mask = state.encode_obs(5, False)
            old = TILES.index(e["pai"])
            assert mask[old] and scores.argmax() == old and np.array_equal(mask, scores > -1e8)
            x = pack(obs)
            plan = route(x, mask, scores, obs[638, 0])
            if not plan:
                continue
            feeds = {"obs": obs[None], "mask": mask[None]}
            y = net.session.run(None, feeds)[0][0]
            assert y.argmax() == old and np.allclose(scores[mask], y[mask], atol=2e-5)
            d = {
                "seed": seed,
                "seat": seat,
                "prefix": prefix,
                "round": "ESW".index(start["bakaze"]) * 3 + start["kyoku"] - 1,
                "honba": start["honba"],
                "kyotaku": start["kyotaku"],
                "scores": start["scores"],
                "index": i,
                "mask": np.flatnonzero(mask).tolist(),
                **plan,
            }
            assert not d["threat"] or d["river"]
            if alternative is None:
                d.update(obs=x, result=settlement(hand, seat))
            else:
                action = int(alternative.session.run(None, feeds)[0][0].argmax())
                assert action in (old, d["hi"])
                d["new"] = action
            found.append(d)
    return found


def block(job):
    path, model, first = job
    net = Engine(model, "candidate", True)
    return [
        d
        for k in range(first, first + 8)
        for seat in range(3)
        for d in choices(read_game(path, first, k, seat, START), k, seat, net)
    ]


def collect(root, records, workers):
    check_pool(root / "pool")
    jobs = [(records, root / "pool" / (START + ".onnx"), k) for k in range(SOURCE, STOP, 8)]
    data = []
    with ProcessPoolExecutor(workers) as pool:
        for i, part in enumerate(pool.map(block, jobs), 1):
            data.extend(part)
            if i % 4 == 0:
                print("seeds", 8 * i, "rows", len(data), "threat", sum(d["threat"] for d in data), flush=True)
    ids = select(data)
    np.save(root / "cases.npy", np.stack([d.pop("obs") for d in data]))
    np.save(root / "historical.npy", np.asarray([d.pop("result") for d in data], np.int32))
    (root / "cases.json.gz").write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))
    print(
        "selected",
        len(ids),
        "train",
        sum(data[j]["seed"] < SPLIT for j in ids),
        "threat",
        sum(data[j]["threat"] for j in ids),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("records", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    collect(args.root.resolve(), args.records.resolve(), args.workers)
