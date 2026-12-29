"""Cross-check every first divergence and describe hand results and South entries."""

import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from analyze_south import first_change, rank
from analyze_tempo import ratios, standings
from arena import Engine
from dama_cases import load_state
from evaluate_strike import policies
from replay_balance import TILES, public_prefix
from selfplay import pack
from south_cases import histories, read_game
from strike import REFERENCE, START, TEST_FIRST, TEST_SIZE
from strike_cases import choices, route
from tempo_cases import settlement
from watch_risk import losses


def outcome(hands, d):
    seat = d["seat"]
    hand = next(
        h
        for h in hands
        if "ESW".index(h[0]["bakaze"]) * 3 + h[0]["kyoku"] - 1 == d["round"] and h[0]["honba"] == d["honba"]
    )
    i = len(d["prefix"])
    if hand[i]["type"] == "dora":
        i += 1
    if hand[i]["type"] == "reach":
        i += 1
        assert hand[i]["pai"] == TILES[d["after"]]
    assert hand[i]["type"] == "dahai" and hand[i]["actor"] == seat
    threats = {e["actor"] for e in hand[:i] if e["type"] == "reach_accepted"}
    assert bool(threats) == d["threat"]
    paid = [e["actor"] for e in hand if e["type"] == "hora" and e["target"] == seat and e["actor"] != seat]
    immediate = hand[i + 1]["type"] == "hora" and bool(paid)
    s = settlement(hand, seat)
    return {
        "win": s[4],
        "deal": s[5],
        "gain": s[seat] - d["scores"][seat],
        "direct": int(immediate),
        "paid_declared": int(bool(threats.intersection(paid))),
        "paid_other": int(bool(set(paid) - threats)),
    }


def game_pair(folder, first, seed, seat, best, old, new):
    a, b = (read_game(folder, first, seed, seat, k) for k in (START, best))
    hands, pts = histories(a)
    other, pts2 = histories(b)
    states = choices(a, seed, seat, old, new)
    ix = first_change(a, b, seat, states)
    entries = [
        next((rank(h[0]["scores"], seat) for h in g if h[0]["bakaze"] == "S"), 0) for g in (hands, other)
    ]
    result = {
        "seed": seed,
        "seat": seat,
        "ranks": [rank(s, seat) for s in (pts, pts2)],
        "points": [pts[seat], pts2[seat]],
        "entries": entries,
        "first": ix,
        "states": states,
    }
    result["losses"] = [losses(h, seat) for h in (hands, other)]
    ref, final = histories(read_game(folder, first, seed, seat, REFERENCE))
    result["reference"] = {"rank": rank(final, seat), "points": final[seat], "losses": losses(ref, seat)}
    # Include each hand with a shared qualifying decision once. Later
    # decisions after the first divergence do not enter this comparison.
    shared = {}
    for d in states if ix is None else states[: ix + 1]:
        shared[(d["round"], d["honba"])] = d
    result["shared"] = [[outcome(g, d) for g in (hands, other)] for d in shared.values()]
    if ix is not None:
        result["hand"] = [outcome(g, states[ix]) for g in (hands, other)]
    return result


def inspect(job):
    folder, first, best, paths = job
    a, b = (Engine(p, "candidate", True) for p in paths)
    return [
        game_pair(folder, first, k, seat, best, a, b) for k in range(first, first + 8) for seat in range(3)
    ]


def verify(job):
    games, paths = job
    a, b = (Engine(p, "candidate", True) for p in paths)
    for g in games:
        for d in g["states"]:
            seat = d["seat"]
            assert public_prefix(d["prefix"], seat) == d["prefix"]
            st = load_state(d["prefix"], seat)
            obs, mask = st.encode_obs(5, False)
            assert np.flatnonzero(mask).tolist() == d["mask"]
            feeds = {"obs": obs[None], "mask": mask[None]}
            y, z = (e.session.run(None, feeds)[0][0] for e in (a, b))
            assert [y.argmax(), z.argmax()] == [d["old"], d["new"]]
            after = int(y[:37].argmax())
            if mask[37]:
                st.update(json.dumps({"type": "reach", "actor": seat}))
                xx, mm = st.encode_obs(5, False)
                feed = {"obs": xx[None], "mask": mm[None]}
                for e in (a, b):
                    after = int(e.session.run(None, feed)[0][0].argmax())
                    assert after == d["after"]
            f = route(pack(obs), mask, y, after, obs[638, 0])
            assert f and abs(f.pop("margin") - d["margin"]) < 0.0003
            assert all(d[k] == v for k, v in f.items())
    return len(games)


def summary(folder, games, best, first=TEST_FIRST):
    assert len(games) == TEST_SIZE * 3
    tables = []
    for k in (START, best):
        with (folder / f"{k}.csv").open() as f:
            tables.append(list(csv.DictReader(f)))
    diffs = []
    all_states = []
    for i, g in enumerate(games):
        key = g["seed"], g["seat"]
        assert key == (first + i // 3, i % 3)
        for j, t in enumerate(tables):
            r = t[i]
            assert key == (int(r["seed"]), int(r["seat"]))
            assert g["ranks"][j] == int(r["rank"]) and g["points"][j] == int(r["points"])
        for d in g["states"]:
            assert key == (d["seed"], d["seat"]) and d["old"] == d["lo"] and d["new"] in (d["lo"], d["hi"])
            assert not (d["south"] and d["leader"]) and (
                d["plan"] != "ready" or not d["threat"] or d["river"]
            )
            assert d["copies"] >= 5 and d["estimate"] >= 8000
            all_states.append(d)
        ix = next((j for j, d in enumerate(g["states"]) if d["old"] != d["new"]), None)
        assert ix == g["first"]
        if ix is None:
            assert tables[0][i] == tables[1][i] and g["entries"][0] == g["entries"][1]
        else:
            diffs.append({**g["states"][ix], **{k: g[k] for k in ("hand", "entries", "ranks", "points")}})
    out = standings(games, first)
    rules = {
        "all": lambda d: True,
        "quiet": lambda d: not d["threat"],
        "threat": lambda d: d["threat"],
        "east": lambda d: not d["south"],
        "south": lambda d: d["south"],
        "ready": lambda d: d["plan"] == "ready",
        "chase": lambda d: d["plan"] == "chase",
        "declare": lambda d: d["plan"] == "declare",
        "dama": lambda d: d["plan"] == "dama",
        "high": lambda d: d["estimate"] >= 12000,
    }
    for label, rule in rules.items():
        group = [d for d in all_states if rule(d)]
        changed = [d for d in diffs if rule(d)]
        stats = {
            "n": len(group),
            "changed": sum(d["old"] != d["new"] for d in group),
            "matches": len(changed),
            "first_gained": sum(d["ranks"][0] != 1 and d["ranks"][1] == 1 for d in changed),
            "first_lost": sum(d["ranks"][0] == 1 and d["ranks"][1] != 1 for d in changed),
            "last_net": sum((d["ranks"][1] == 3) - (d["ranks"][0] == 3) for d in changed),
        }
        for k in ("win", "deal", "gain", "direct", "paid_declared", "paid_other"):
            stats[k] = [sum(d["hand"][i][k] for d in changed) for i in (0, 1)]
        out[label] = stats
    shared = [pair for g in games for pair in g["shared"]]
    out["shared"] = {
        "hands": len(shared),
        **{k: [sum(pair[i][k] for pair in shared) for i in (0, 1)] for k in ("win", "deal", "gain")},
    }
    for k in ("win", "deal", "gain"):
        a, b = out["shared"][k]
        old, new = out["all"][k]
        assert b - a == new - old
    # Preserve full seed clusters and the common denominator. A shared
    # decision may repeat in one hand, so it contributes only once here.
    for k in ("win", "deal"):
        clustered = np.zeros((TEST_SIZE, 2, 2), np.int64)
        for g in games:
            for pair in g["shared"]:
                for side, hand in enumerate(pair):
                    clustered[g["seed"] - first, side] += [1, hand[k]]
        rates = ratios(clustered)
        assert rates["counts"] == [[len(shared), v] for v in out["shared"][k]]
        out["shared"][k + "_pct"] = rates
    return out, diffs


def run(root, workers, check, *, first=TEST_FIRST, models=None, filename="strike.json"):
    if models is None:
        models = policies(root)
    best = list(models)[-1]
    paths = (models[START], models[best])
    f = root / "final"
    saved = f / "decisions.json.gz"
    changes = f / "changes.json.gz"
    report = f / filename
    with ProcessPoolExecutor(workers) as pool:
        if check:
            games = json.loads(gzip.decompress(saved.read_bytes()))
            tasks = [(games[i : i + 24], paths) for i in range(0, len(games), 24)]
            assert sum(pool.map(verify, tasks)) == len(games)
        else:
            games = []
            jobs = [(f / "records", k, best, paths) for k in range(first, first + TEST_SIZE, 8)]
            for i, part in enumerate(pool.map(inspect, jobs), 1):
                games.extend(part)
                if i % 8 == 0:
                    print("matched", len(games), flush=True)
    obj, diffs = summary(f, games, best, first)
    if check:
        assert json.loads(report.read_text()) == obj
        assert json.loads(gzip.decompress(changes.read_bytes())) == diffs
    else:
        report.write_text(json.dumps(obj, indent=2) + "\n")
        for path, items in ((changes, diffs), (saved, games)):
            path.write_bytes(gzip.compress(json.dumps(items).encode(), mtime=0))
    print("matched", len(games), "changed", len(diffs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    run(args.root.resolve(), args.workers, args.verify)
