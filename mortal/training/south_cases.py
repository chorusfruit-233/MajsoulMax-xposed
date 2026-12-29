"""Public South-round choices, with hand and hanchan outcomes kept separately."""

import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from arena import KEY, Engine
from attack_stats import tile_id
from dama_cases import load_state
from guard import START, check_pool
from replay_balance import TILES, public_prefix
from selfplay import pack

SOURCE, SPLIT, STOP = 2000000, 2000768, 2001024
TEST_FIRST, TEST_SIZE = 2200000, 1024
SNAPSHOTS = (4, 8, 12)
MAP = np.asarray([tile_id(k) for k in range(37)])


def route(obs, mask, values):
    """Return the two competing plans, ordered conservative then attacking."""
    if not obs[23, 28] or obs[637, 0] or obs[638, 0] or obs[646, 0] or mask[38:].any() or not mask[:37].any():
        return None
    a, b = obs[625, 0], obs[626, 0]
    if a + b > 1 or not (obs[630, 0] or obs[631, 0]):
        return None
    quiet = int(values[:37].argmax())
    live = np.rint(4 * (obs[659:693] * (1 - obs[609])).sum(1))
    ready = obs[644 if obs[631, 0] else 643] > 0
    legal = (obs[645] > 0) & ready & (live > 0)
    safe = (a * obs[532] + b * obs[539]) > 0
    q = tile_id(quiet)
    if mask[37]:
        if legal[q]:
            return ("chase" if a + b else "first", quiet, 37)
        if safe[q] and not ready[q]:
            return ("contest", quiet, 37)
        return None
    if not (a + b):
        return None
    progress = (obs[643] > 0) | (obs[644] > 0)
    defend = mask[:37] & (safe & ~progress)[MAP]
    attack = mask[:37] & ((~safe) & legal)[MAP]
    kind = "tenpai"
    if not attack.any() and obs[631, 0] and not (mask[:37] & ready[MAP]).any():
        attack = mask[:37] & ((~safe) & (obs[643] > 0))[MAP]
        kind = "one"
    if not (defend.any() and attack.any() and (defend[quiet] or attack[quiet])):
        return None
    lo = int(np.where(defend, values[:37], -np.inf).argmax())
    hi = int(np.where(attack, values[:37], -np.inf).argmax())
    if abs(float(values[hi] - values[lo])) > 2.5:
        return None
    return kind, lo, hi


def profile(obs, after):
    from dataset import CHANNELS
    from guard import signals

    row = pack(obs)
    c = CHANNELS.index
    t = tile_id(after)
    active = bool(obs[625, 0] or obs[626, 0])
    flags = signals(row, after)
    p = int(row[c(746), t])
    value = int(row[c(658), 0]) * int(row[c(763), t])
    eligible = bool(obs[644 if obs[631, 0] else 643, t] and obs[642, t] and flags["copies"])
    big = eligible and p >= 8 and value * 30000 >= 8000 * 255 * p
    return {"risk": active and flags["risk"], "high": big, "wide": eligible and flags["copies"] >= 5}


def scores_after(hand):
    points = np.array(hand[0]["scores"])
    for e in hand:
        if e["type"] == "reach_accepted":
            points[e["actor"]] -= 1000
        elif e["type"] in ("hora", "ryukyoku"):
            points += e.get("deltas") or [0, 0, 0]
    return points


def read_game(folder, first, seed, seat, name):
    path = folder / f"{name}-{first}" / f"{seed}_{KEY}_{'abc'[seat]}.json.gz"
    with gzip.open(path, "rt") as f:
        data = [json.loads(s) for s in f]
    assert data[0]["seed"] == [seed, KEY] and data[0]["names"][seat] == "candidate"
    return data


def histories(data):
    hands = []
    for ev in data:
        if ev["type"] == "start_kyoku":
            hands.append([])
        if ev["type"] not in ("start_game", "end_game"):
            hands[-1].append(ev)
    final = scores_after(hands[-1])
    final[final.argmax()] += 105000 - int(final.sum())
    return hands, final.tolist()


def hand_stats(hands, final, j, seat, discard):
    evs = hands[j]
    wins = [ev for ev in evs if ev["type"] == "hora"]
    won = any(e["actor"] == seat for e in wins)
    hit = any(e["target"] == seat and e["actor"] != seat for e in wins)
    accepted = any(e["type"] == "reach_accepted" and e["actor"] == seat for e in evs)
    settled = hands[j + 1][0]["scores"] if j + 1 < len(hands) else final
    return [*final, *settled, int(won), int(hit), int(accepted), discard, len(hands) - j]


def choices(data, seed, seat, engine, alternative=None):
    hands, final = histories(data)
    out = []
    for j, hand in enumerate(hands):
        start = hand[0]
        if start["bakaze"] != "S":
            continue
        rivals = set()
        for i, e in enumerate(hand):
            if e["type"] == "reach_accepted":
                rivals.add(e["actor"])
            if e.get("actor") != seat or e["type"] not in ("reach", "dahai"):
                continue
            meta = e.get("meta") or {}
            bits = meta.get("mask_bits") or 0
            declared = e["type"] == "reach"
            if not (
                bits >> 38
                or len(rivals) > 1
                or seat in rivals
                or meta.get("shanten", 0) > 1
                or (not rivals and not (bits & (1 << 37)))
            ):
                # The port reveals open-kan dora immediately before recording the discard.
                length = i - int(not declared and hand[i - 1]["type"] == "dora")
                prefix = public_prefix(hand[:length], seat)
                state = load_state(prefix, seat)
                obs, mask = state.encode_obs(5, False)
                feeds = {"obs": obs[None], "mask": mask[None]}
                y = engine.session.run(None, feeds)[0][0]
                old = 37 if declared else TILES.index(e["pai"])
                assert old == int(y.argmax()), (
                    seed,
                    seat,
                    j,
                    i,
                    e,
                    y[old],
                    y.max(),
                    y.argmax(),
                    np.flatnonzero(mask),
                )
                pair = route(obs, mask, y)
                if alternative is not None:
                    z = alternative.session.run(None, feeds)[0][0]
                    if pair is None:
                        assert z.argmax() == old
                if pair is not None:
                    kind, lo, hi = pair
                    assert old in (lo, hi) and mask[lo] and mask[hi]
                    after = hi
                    if hi == 37:
                        state.update(json.dumps({"type": "reach", "actor": seat}))
                        post, valid = state.encode_obs(5, False)
                        after = int(
                            engine.session.run(None, {"obs": post[None], "mask": valid[None]})[0][0].argmax()
                        )
                        assert after < 37 and valid[after]
                    actual = after if declared else old
                    assert (hand[i + 1] if declared else e)["pai"] == TILES[actual]
                    copies = np.rint(4 * (obs[659 + tile_id(after)] * (1 - obs[609])).sum())
                    entry = {
                        "seed": seed,
                        "seat": seat,
                        "round": start["kyoku"] + 2,
                        "honba": start["honba"],
                        "kyotaku": start["kyotaku"],
                        "scores": start["scores"],
                        "index": i,
                        "prefix": prefix,
                        "mask": np.flatnonzero(mask).tolist(),
                        "plan": kind,
                        "lo": lo,
                        "hi": hi,
                        "after": after,
                        "old": old,
                        "margin": float(y[hi] - y[lo]),
                        "leader": bool(obs[13, 0]),
                        "gap": round(100000 * (obs[7, 0] - max(obs[9, 0], obs[11, 0]))),
                        "copies": int(copies),
                    }
                    if alternative is None:
                        entry.update(obs=pack(obs), result=hand_stats(hands, final, j, seat, actual))
                    else:
                        assert int(z.argmax()) in (lo, hi)
                        entry["new"] = int(z.argmax())
                        entry.update(profile(obs, after))
                    out.append(entry)
            if declared:
                break
    return out


def block(job):
    folder, model, first = job
    net = Engine(model, "candidate", True)
    out = []
    for seed in range(first, first + 8):
        for seat in range(3):
            game = read_game(folder, first, seed, seat, START)
            out.extend(choices(game, seed, seat, net))
    return out


def select(rows):
    # One opportunity per hand. Use a stable hash independent of play outcomes.
    import hashlib

    ranked = {}
    for i, e in enumerate(rows):
        key = (e["seed"], e["seat"], e["round"], e["honba"])
        ticket = hashlib.sha256(str((*key, e["index"])).encode()).digest()
        if key not in ranked or ranked[key][0] > ticket:
            ranked[key] = (ticket, i)
    return sorted(i for _, i in ranked.values())


def collect(root, records, workers):
    check_pool(root / "pool")
    jobs = [(records, root / "pool" / (START + ".onnx"), k) for k in range(SOURCE, STOP, 8)]
    data = []
    with ProcessPoolExecutor(workers) as p:
        for i, segment in enumerate(p.map(block, jobs), 1):
            data.extend(segment)
            if i % 8 == 0:
                print("seeds", i * 8, "rows", len(data), flush=True)
    ids = select(data)
    with (records.parent / (START + ".csv")).open() as f:
        table = {(int(row["seed"]), int(row["seat"])): row for row in csv.DictReader(f)}
    for d in data:
        seat = d["seat"]
        ref = table[d["seed"], seat]
        final = d["result"][:3]
        assert final[seat] == int(ref["points"]) and 1 + sorted(range(3), key=lambda j: -final[j]).index(
            seat
        ) == int(ref["rank"])
    np.save(root / "cases.npy", np.stack([e.pop("obs") for e in data]))
    np.save(root / "historical.npy", np.array([e.pop("result") for e in data], np.int32))
    (root / "cases.json.gz").write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))
    print("collected", len(data), "selected", len(ids), "train", sum(data[i]["seed"] < SPLIT for i in ids))


def rank_candidates(history):
    """Pick one checkpoint before any fresh candidate games are played."""
    shots = [s for s in history if s["step"] in SNAPSHOTS]
    if [s["step"] for s in shots] != list(SNAPSHOTS):
        raise ValueError("Incomplete South training history")

    def key(s):
        dev = s["dev"]
        return dev["first_net"], -dev["last_net"], dev["points_net"], -s["step"]

    return max(shots, key=key)["step"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("records", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    collect(a.root.resolve(), a.records.resolve(), a.workers)
