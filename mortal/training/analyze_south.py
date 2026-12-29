"""Matched South-entry standings, public decisions and first divergences."""

import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from arena import Engine
from dama_cases import load_state
from evaluate_south import policies
from guard import START
from replay_balance import TILES, plain, public_prefix
from south_cases import (
    TEST_FIRST,
    TEST_SIZE,
    choices,
    histories,
    profile,
    read_game,
    route,
)


def rank(scores, seat):
    return 1 + sorted(range(3), key=lambda j: -scores[j]).index(seat)


def first_change(data, other, seat, states):
    changes = [d for d in states if d["old"] != d["new"]]
    split = next((i for i, (u, v) in enumerate(zip(data, other, strict=False)) if plain(u) != plain(v)), None)
    if not changes:
        assert split is None and len(data) == len(other)
        return None
    assert split is not None
    match = changes[0]
    start = max(i for i in range(split) if data[i]["type"] == "start_kyoku")
    end = start + len(match["prefix"])
    assert end <= split <= end + 1 and public_prefix(data[start:end], seat) == match["prefix"]
    for game, action in [(data, match["old"]), (other, match["new"])]:
        index = end + int(game[end]["type"] == "dora")
        e = game[index]
        assert e["actor"] == seat and e["type"] in ("dahai", "reach")
        assert (37 if e["type"] == "reach" else TILES.index(e["pai"])) == action
        if action == 37:
            assert game[index + 1]["pai"] == TILES[match["after"]]
    return states.index(match)


def paired_game(folder, first, seed, seat, best, parent, policy):
    a, b = (read_game(folder, first, seed, seat, k) for k in (START, best))
    old, scores = histories(a)
    new, other = histories(b)
    entry = [next((h[0]["scores"] for h in hands if h[0]["bakaze"] == "S"), None) for hands in (old, new)]
    assert entry[0] == entry[1]
    states = choices(a, seed, seat, parent, policy)
    first_diff = first_change(a, b, seat, states)
    if entry[0] is None:
        assert not states and first_diff is None
    return {
        "seed": seed,
        "seat": seat,
        "entry": entry[0],
        "ranks": [rank(v, seat) for v in (scores, other)],
        "points": [v[seat] for v in (scores, other)],
        "first": first_diff,
        "states": states,
    }


def inspect(job):
    root, first, best, old_path, new_path = job
    old = Engine(old_path, "candidate", True)
    new = Engine(new_path, "candidate", True)
    return [
        paired_game(root / "final/records", first, seed, seat, best, old, new)
        for seed in range(first, first + 8)
        for seat in range(3)
    ]


def verify_public(d, old, new):
    seat = d["seat"]
    assert public_prefix(d["prefix"], seat) == d["prefix"]
    state = load_state(d["prefix"], seat)
    obs, mask = state.encode_obs(5, False)
    assert np.flatnonzero(mask).tolist() == d["mask"]
    inputs = {"obs": obs[None], "mask": mask[None]}
    y, z = (e.session.run(None, inputs)[0][0] for e in (old, new))
    assert [int(y.argmax()), int(z.argmax())] == [d["old"], d["new"]]
    assert route(obs, mask, y) == (d["plan"], d["lo"], d["hi"])
    assert bool(obs[13, 0]) == d["leader"]
    assert abs(float(y[d["hi"]] - y[d["lo"]]) - d["margin"]) < 3e-4
    after = d["hi"]
    if after == 37:
        state.update(json.dumps({"type": "reach", "actor": seat}))
        post, valid = state.encode_obs(5, False)
        inputs = {"obs": post[None], "mask": valid[None]}
        after = int(old.session.run(None, inputs)[0][0].argmax())
        assert int(new.session.run(None, inputs)[0][0].argmax()) == after
    assert d["after"] == after
    assert all(d[k] == v for k, v in profile(obs, after).items())


def replay(job):
    part, old_path, new_path = job
    old = Engine(old_path, "candidate", True)
    new = Engine(new_path, "candidate", True)
    for game in part:
        for d in game["states"]:
            verify_public(d, old, new)
    return len(part)


def segment(games, tag):
    """Bootstrap whole wall triplets, including seats outside a subgroup."""
    totals = np.zeros((TEST_SIZE, 6), dtype=np.int64)
    for g in games:
        if g["entry"] is None:
            continue
        lead = rank(g["entry"], g["seat"]) == 1
        if lead != (tag == "leader"):
            continue
        a, b = g["ranks"]
        totals[g["seed"] - TEST_FIRST] += [1, a == 1, b == 1, a == 3, b == 3, g["first"] is not None]
    counts = totals.sum(0)
    rng = np.random.default_rng(61026)
    draws = np.concatenate(
        [totals[rng.integers(0, TEST_SIZE, size=(100, TEST_SIZE))].sum(1) for _ in range(100)]
    )
    result = {"n": int(counts[0]), "changed": int(counts[-1])}
    for i, k in ((1, "first"), (3, "last")):
        per = 100 * counts[i : i + 2] / counts[0]
        samples = 100 * (draws[:, i + 1] - draws[:, i]) / draws[:, 0]
        result[k] = {
            "counts": counts[i : i + 2].tolist(),
            "old": float(per[0]),
            "new": float(per[1]),
            "delta": float(per[1] - per[0]),
            "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        }
    return result


def breakdown(states):
    groups = {
        "all": states,
        "leader": [d for d in states if d["leader"]],
        "behind": [d for d in states if not d["leader"]],
        "south3": [d for d in states if d["round"] == 5],
        "wide_high": [d for d in states if d["high"] and d["wide"]],
        "narrow_risk": [d for d in states if d["hi"] == 37 and d["risk"] and d["copies"] <= 4],
        "high_narrow_risk": [
            d for d in states if d["hi"] == 37 and d["risk"] and 1 <= d["copies"] <= 4 and d["high"]
        ],
    }
    for kind in ("first", "chase", "contest", "tenpai", "one"):
        groups[kind] = [d for d in states if d["plan"] == kind]
    result = {}
    for k, rows in groups.items():
        more = sum(d["old"] == d["lo"] and d["new"] == d["hi"] for d in rows)
        less = sum(d["old"] == d["hi"] and d["new"] == d["lo"] for d in rows)
        old = sum(d["old"] == d["hi"] for d in rows)
        result[k] = {"n": len(rows), "old": old, "new": old + more - less, "push": more, "pass": less}
    assert not result["wide_high"]["pass"] and not result["narrow_risk"]["push"]
    return result


def summarize(folder, best, games):
    tables = []
    for name in (START, best):
        with (folder / f"{name}.csv").open() as f:
            tables.append(list(csv.DictReader(f)))
    assert len(games) == TEST_SIZE * 3
    diffs = []
    for i, g in enumerate(games):
        key = (g["seed"], g["seat"])
        assert key == (TEST_FIRST + i // 3, i % 3)
        for j, t in enumerate(tables):
            r = t[i]
            assert key == (int(r["seed"]), int(r["seat"]))
            assert g["ranks"][j] == int(r["rank"]) and g["points"][j] == int(r["points"])
        for d in g["states"]:
            assert key == (d["seed"], d["seat"]) and d["prefix"][0]["bakaze"] == "S"
            assert d["old"] in (d["lo"], d["hi"]) and d["new"] in (d["lo"], d["hi"])
        ix = next((j for j, d in enumerate(g["states"]) if d["old"] != d["new"]), None)
        assert g["first"] == ix
        if ix is not None:
            diffs.append({**g["states"][ix], "ranks": g["ranks"], "points": g["points"]})
        else:
            for name in tables[0][i]:
                assert tables[0][i][name] == tables[1][i][name]
    out = {k: segment(games, k) for k in ("leader", "behind")}
    out.update(
        no_south=sum(g["entry"] is None for g in games),
        decisions=breakdown([d for g in games for d in g["states"]]),
        first_changes=breakdown(diffs),
    )
    impacts = {}
    for kind in ("all", "first", "chase", "contest", "tenpai", "one"):
        rows = [d for d in diffs if kind == "all" or d["plan"] == kind]
        impacts[kind] = {
            "n": len(rows),
            "gained": sum(d["ranks"][0] != 1 and d["ranks"][1] == 1 for d in rows),
            "lost": sum(d["ranks"][0] == 1 and d["ranks"][1] != 1 for d in rows),
            "last_net": sum((d["ranks"][1] == 3) - (d["ranks"][0] == 3) for d in rows),
            "points_net": sum(d["points"][1] - d["points"][0] for d in rows),
        }
    out["effects"] = impacts
    return out, diffs


def run(root, workers, verify):
    models = policies(root)
    best = list(models)[-1]
    folder = root / "final"
    saved = folder / "decisions.json.gz"
    changes = folder / "changes.json.gz"
    dest = folder / "south.json"
    paths = (models[START], models[best])
    with ProcessPoolExecutor(workers) as pool:
        if verify:
            games = json.loads(gzip.decompress(saved.read_bytes()))
            tasks = [(games[i : i + 24], *paths) for i in range(0, len(games), 24)]
            assert sum(pool.map(replay, tasks)) == len(games)
        else:
            tasks = [(root, i, best, *paths) for i in range(TEST_FIRST, TEST_FIRST + TEST_SIZE, 8)]
            games = []
            for k, rows in enumerate(pool.map(inspect, tasks), 1):
                games.extend(rows)
                if k % 8 == 0:
                    print("matched", len(games), flush=True)
    stats, diffs = summarize(folder, best, games)
    if verify:
        assert (
            json.loads(dest.read_text()) == stats
            and json.loads(gzip.decompress(changes.read_bytes())) == diffs
        )
    else:
        saved.write_bytes(gzip.compress(json.dumps(games).encode(), mtime=0))
        changes.write_bytes(gzip.compress(json.dumps(diffs).encode(), mtime=0))
        dest.write_text(json.dumps(stats, indent=2) + "\n")
    print("matched", len(games), "changed", len(diffs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    opts = p.parse_args()
    run(opts.root.resolve(), opts.workers, opts.verify)
