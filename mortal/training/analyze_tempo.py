"""Cross-check every first divergence and describe hand results and South entries."""

import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from analyze_south import first_change, rank
from arena import Engine
from dama_cases import load_state
from evaluate_tempo import policies
from replay_balance import public_prefix
from selfplay import pack
from south_cases import histories, read_game
from tempo import START, TEST_FIRST, TEST_SIZE
from tempo_cases import choices, route, settlement


def outcome(hands, d):
    seat = d["seat"]
    hand = next(
        h
        for h in hands
        if "ESW".index(h[0]["bakaze"]) * 3 + h[0]["kyoku"] - 1 == d["round"] and h[0]["honba"] == d["honba"]
    )
    i = d["index"]
    assert hand[i]["type"] == "dahai" and hand[i]["actor"] == seat
    threats = {e["actor"] for e in hand[:i] if e["type"] == "reach_accepted"}
    assert bool(threats) == d["threat"]
    paid = [e["actor"] for e in hand if e["type"] == "hora" and e["target"] == seat and e["actor"] != seat]
    immediate = hand[i + 1]["type"] == "hora" and bool(paid)
    if immediate:
        assert not threats.intersection(paid)
    s = settlement(hand, seat)
    return {
        "win": s[4],
        "deal": s[5],
        "gain": s[seat] - d["scores"][seat],
        "direct": int(immediate),
        "paid_declared": int(bool(threats.intersection(paid))),
        "paid_other": int(bool(set(paid) - threats)),
    }


def game_pair(folder, first, seed, seat, best, old, new, details=None):
    a, b = (read_game(folder, first, seed, seat, k) for k in (START, best))
    hands, pts = histories(a)
    other, pts2 = histories(b)
    states = choices(a, seed, seat, old, new)
    for d in states:
        d["old"] = d["lo"]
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
    if details:
        result["losses"] = [details(h, seat) for h in (hands, other)]
    if ix is not None:
        result["hand"] = [outcome(g, states[ix]) for g in (hands, other)]
    return result


def inspect(job, details=None):
    folder, first, best, paths = job
    a, b = (Engine(p, "candidate", True) for p in paths)
    return [
        game_pair(folder, first, k, seat, best, a, b, details)
        for k in range(first, first + 8)
        for seat in range(3)
    ]


def verify(job):
    games, paths = job
    a, b = (Engine(p, "candidate", True) for p in paths)
    for g in games:
        for d in g["states"]:
            seat = d["seat"]
            assert public_prefix(d["prefix"], seat) == d["prefix"]
            obs, mask = load_state(d["prefix"], seat).encode_obs(5, False)
            assert np.flatnonzero(mask).tolist() == d["mask"]
            feeds = {"obs": obs[None], "mask": mask[None]}
            y, z = (e.session.run(None, feeds)[0][0] for e in (a, b))
            assert [y.argmax(), z.argmax()] == [d["old"], d["new"]]
            f = route(pack(obs), mask, y, obs[638, 0])
            assert f and abs(f.pop("margin") - d["margin"]) < 0.0003
            assert all(d[k] == v for k, v in f.items())
    return len(games)


def ratios(counts):
    # Compare the two actual populations. Entry into South may itself change
    # after an earlier intervention, so these are descriptive conditional rates.
    n = counts.shape[0]
    rng = np.random.default_rng(271227)
    sampled = np.concatenate([counts[rng.integers(0, n, size=(100, n))].sum(1) for _ in range(100)])
    sums = counts.sum(0)
    values = sums[:, 1] * 100 / sums[:, 0]
    rates = sampled[:, :, 1] * 100 / sampled[:, :, 0]
    return {
        "counts": sums.tolist(),
        "old": float(values[0]),
        "new": float(values[1]),
        "delta": float(values[1] - values[0]),
        "ci95": np.quantile(rates[:, 1] - rates[:, 0], [0.025, 0.975]).tolist(),
    }


def standings(games, first=TEST_FIRST):
    lead = np.zeros((TEST_SIZE, 2, 2), dtype=np.int64)
    trail = np.zeros_like(lead)
    for g in games:
        for i, (entry, final) in enumerate(zip(g["entries"], g["ranks"], strict=True)):
            if entry:
                target = lead if entry == 1 else trail
                target[g["seed"] - first, i] += [1, int(final == 1)]
    return {"hold": ratios(lead), "comeback": ratios(trail)}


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
            assert not (d["south"] and d["leader"]) and (not d["threat"] or d["river"])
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
        "river": lambda d: d["threat"],
        "east": lambda d: not d["south"],
        "south": lambda d: d["south"],
        "ready": lambda d: d["plan"] == "ready",
        "one": lambda d: d["plan"] == "one",
        "recover": lambda d: d["recover"],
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
    return out, diffs


def run(root, workers, check, *, load=policies, first=TEST_FIRST, prefix="tempo", details=None):
    models = load(root)
    best = list(models)[-1]
    paths = (models[START], models[best])
    f = root / "final"
    saved = f / "decisions.json.gz"
    changes = f / "changes.json.gz"
    report = f / f"{prefix}.json"
    with ProcessPoolExecutor(workers) as pool:
        if check:
            games = json.loads(gzip.decompress(saved.read_bytes()))
            tasks = [(games[i : i + 24], paths) for i in range(0, len(games), 24)]
            assert sum(pool.map(verify, tasks)) == len(games)
        else:
            games = []
            jobs = [(f / "records", k, best, paths) for k in range(first, first + TEST_SIZE, 8)]
            for i, part in enumerate(pool.map(partial(inspect, details=details), jobs), 1):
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
