"""High-value sanma options from public information in watch04 self-play."""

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
from south_cases import MAP, histories, read_game, select
from strike import SOURCE, SPLIT, START, STOP, check_pool
from tempo_cases import settlement

MAX_GAP = 5.0
MIN_GAIN = 4


def route(x, mask, y, after, kan=False):
    """Compare riichi to dama on the same tile, or a better tenpai discard."""

    def r(i):
        return x[CHANNELS.index(i)].astype(np.int64)

    if kan or mask[38:].any() or not mask[:37].any() or r(637)[0] or r(646)[0] or r(629)[0]:
        return None
    a, b = bool(r(625)[0]), bool(r(626)[0])
    if a and b or not (r(630)[0] or r(631)[0]):
        return None
    if r(23)[28] and r(13)[0] or r(571).any() or r(591).any():
        return None
    quiet = int(y[:37].argmax())
    old = int(y.argmax())
    t = MAP[quiet]
    p, ev = r(746), r(763)
    live = np.rint(x[-2].astype(float) / 3).astype(int)
    ready = ((r(644) if r(631)[0] else r(643)) > 0) & (r(642) > 0) & (live >= 1)
    good = ready & (p >= 8) & (live >= 5) & (r(658)[0] * ev * 30000 >= 8000 * 255 * p) & (r(645) > 0)
    river = r(532 if a else 539) > 0
    if mask[37] and after == quiet and good[t] and abs(float(y[37] - y[quiet])) <= MAX_GAP:
        alt = quiet if old == 37 else 37
        kind = "dama" if old == 37 else "chase" if a or b else "declare"
        u = t
    else:
        if old == 37:
            return None
        if a or b:
            good &= river
        good[t] = False
        if ready[t]:
            good &= (p >= p[t] + MIN_GAIN) & (5 * ev >= 4 * ev[t])
        options = mask[:37] & good[MAP] & (y[:37] >= y[old] - MAX_GAP)
        if not options.any():
            return None
        alt = int(np.where(options, (p * 256 + ev)[MAP], -1).argmax())
        u = MAP[alt]
        kind = "ready"
    return {
        "lo": old,
        "hi": alt,
        "plan": kind,
        "threat": a or b,
        "leader": bool(r(13)[0]),
        "south": bool(r(23)[28]),
        "copies": int(live[u]),
        "prob": int(p[u]),
        "ev": int(ev[u]),
        "estimate": round(int(r(658)[0] * ev[u]) * 30000 / (255 * int(p[u]))),
        "margin": float(y[alt] - y[old]),
        "old_ready": bool(ready[t]),
        "river": bool((a or b) and river[u]),
    }


def choices(data, seed, seat, net, alternative=None):
    hands, end = histories(data)
    found = []
    for j, hand in enumerate(hands):
        for i, e in enumerate(hand):
            if e.get("actor") != seat or e["type"] not in ("dahai", "reach"):
                continue
            decl = e["type"] == "reach"
            m = e.get("meta") or {}
            bits = m.get("mask_bits", 0)
            if bits and not bits >> 38 and bits.bit_count() > 1 and m.get("shanten", 2) <= 1:
                n = i - int(hand[i - 1]["type"] == "dora" and not decl)
                prefix = public_prefix(hand[:n], seat)
                st = load_state(prefix, seat)
                obs, mask = st.encode_obs(5, False)
                x = pack(obs)
                y = np.full(44, -1e8, np.float32)
                y[[q for q in range(44) if bits & (1 << q)]] = m["q_values"]
                old = 37 if decl else TILES.index(e["pai"])
                assert mask[old] and y.argmax() == old and np.array_equal(mask, y > -1e8)
                quiet = int(y[:37].argmax())
                after = quiet
                # If even the same-tile comparison and every alternative
                # discard fail, the actual declaration cannot open a route.
                if mask[37] and route(x, mask, y, quiet, obs[638, 0]) is not None:
                    st.update(json.dumps({"type": "reach", "actor": seat}))
                    xx, mm = st.encode_obs(5, False)
                    after = int(net.session.run(None, {"obs": xx[None], "mask": mm[None]})[0][0].argmax())
                    if decl:
                        assert after == TILES.index(hand[i + 1]["pai"])
                plan = route(x, mask, y, after, obs[638, 0])
                if plan:
                    start = hand[0]
                    d = dict(
                        seed=seed,
                        seat=seat,
                        round="ESW".index(start["bakaze"]) * 3 + start["kyoku"] - 1,
                        honba=start["honba"],
                        kyotaku=start["kyotaku"],
                        scores=start["scores"],
                        index=i,
                        prefix=prefix,
                        mask=np.flatnonzero(mask).tolist(),
                        old=old,
                        quiet=quiet,
                        after=after,
                        **plan,
                    )
                    if alternative is None:
                        d.update(obs=x, result=[*settlement(hand, seat), *end, len(hands) - j])
                    else:
                        feeds = {"obs": obs[None], "mask": mask[None]}
                        assert np.allclose(net.session.run(None, feeds)[0][0, mask], y[mask], atol=2e-5)
                        d["new"] = int(alternative.session.run(None, feeds)[0][0].argmax())
                        assert d["new"] in (old, d["hi"])
                    found.append(d)
            if decl:
                break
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
