"""Audit the first changed decision in each paired game, excluding all hidden tiles."""

import argparse
import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from analyze_south import rank
from arena import Engine
from compare import load
from dama_cases import load_state
from evaluate_shape import STAGES, manifest, policies
from honor_cases import route as honor_route
from replay_balance import TILES, plain, public_prefix
from selfplay import pack
from shape_direct import big_wins
from shape_options import route
from south_cases import histories, read_game
from strike import START
from watch_risk import losses, summarize


def replay(event, models):
    seat = event["seat"]
    history = event["prefix"]
    assert public_prefix(history, seat) == history
    obs, mask = load_state(history, seat).encode_obs(5, False)
    assert event["mask"] == np.flatnonzero(mask).tolist()
    inputs = {"obs": obs[None], "mask": mask[None]}
    a, b = [m.session.run(None, inputs)[0][0] for m in models]
    assert [a.argmax(), b.argmax()] == [event["old"], event["new"]]
    if event["new"] == 39:
        x = pack(obs)
        call = honor_route(x, mask)
        assert event["old"] == 43 and call and not obs[638, 0]
        gap = float(a[39] - a[43])
        assert -3 <= gap < 0
        effective = bool(obs[728, call["tile"]])
        rich = bool(call["dora"] + int(call["double"]) >= 2)
        assert effective or rich or call["shanten"] == 1
        return {
            **call,
            "effective": effective,
            "rich": rich,
            "margin": gap,
            "threat": False,
            "plan": "bonus" if rich else "effective" if effective else "one",
        }
    option = route(pack(obs), mask, a, obs[638, 0])
    assert option and (option["lo"], option["hi"]) == (event["old"], event["new"])
    assert not option["threat"] or option["river"]
    assert not (option["leader"] and option["south"])
    return option


def game(folder, first, seed, seat, best, models):
    logs = [read_game(folder, first, seed, seat, k) for k in (START, best)]
    common = next((i for i, (a, b) in enumerate(zip(*logs, strict=False)) if plain(a) != plain(b)), None)
    hands, points = zip(*(histories(g) for g in logs), strict=True)
    row = {
        "seed": seed,
        "seat": seat,
        "ranks": [rank(s, seat) for s in points],
        "points": [s[seat] for s in points],
        "losses": [losses(h, seat) for h in hands],
        "big_wins": [big_wins(h, seat) for h in hands],
        "change": None,
    }
    if common is None:
        assert len(logs[0]) == len(logs[1]) and points[0] == points[1]
        return row
    old, new = (g[common] for g in logs)
    start = max(i for i in range(common) if logs[0][i]["type"] == "start_kyoku")
    if best.startswith("honor"):
        assert new["type"] == "pon" and new["actor"] == seat and old["type"] != "pon"
        assert logs[0][common - 1]["type"] == "dahai"
        end = common
        mask = new["meta"]["mask_bits"]
        left, right = 43, 39
    else:
        assert old["type"] == new["type"] == "dahai" and old["actor"] == new["actor"] == seat
        assert old["pai"] != new["pai"]
        end = common - int(logs[0][common - 1]["type"] == "dora")
        mask = old["meta"]["mask_bits"]
        left, right = TILES.index(old["pai"]), TILES.index(new["pai"])
    event = {
        "seat": seat,
        "index": common - start,
        "old": left,
        "new": right,
        "prefix": public_prefix(logs[0][start:end], seat),
        "mask": [i for i in range(44) if mask & (1 << i)],
    }
    event.update(replay(event, models))
    row["change"] = event
    return row


def block(task):
    folder, first, best, paths = task
    models = [Engine(p, "candidate", True) for p in paths]
    return [
        game(folder, first, seed, seat, best, models) for seed in range(first, first + 8) for seat in range(3)
    ]


def run(root, workers, verify, label):
    models = policies(root)
    best = next(k for k in models if k.startswith(label))
    stem = "decisions" if label == "shape" else "calls"
    paths = [models[START], models[best]]
    folder = root / "screen"
    result = json.loads((folder / "result.json").read_text())
    assert result["manifest"] == manifest(models, "screen")
    dest = folder / (stem + ".json.gz")
    first, n, _ = STAGES["screen"]
    if verify:
        with gzip.open(dest, "rt") as f:
            games = json.load(f)
        engines = [Engine(p, "candidate", True) for p in paths]
        for g in games:
            if d := g["change"]:
                option = replay(d, engines)
                assert d["seat"] == g["seat"]
                assert all(d[k] == v for k, v in option.items() if k != "margin")
                assert abs(d["margin"] - option["margin"]) < 0.0003
    else:
        jobs = [(folder / "records", s, best, paths) for s in range(first, first + n, 8)]
        games = []
        start = time.monotonic()
        with ProcessPoolExecutor(workers) as pool:
            for i, part in enumerate(pool.map(block, jobs), 1):
                games.extend(part)
                if i % 16 == 0:
                    print("audited", len(games), round(time.monotonic() - start, 1), flush=True)
        dest.write_bytes(gzip.compress(json.dumps(games, separators=(",", ":")).encode(), mtime=0))
    assert len(games) == 3 * n
    tables = [load(folder / (k + ".csv")).reshape(-1) for k in (START, best)]
    for j, table in enumerate(tables):
        for g, row in zip(games, table, strict=True):
            assert (g["seed"], g["seat"], g["ranks"][j], g["points"][j]) == (
                row["seed"],
                row["seat"],
                row["rank"],
                row["points"],
            )
    changed = np.array([g["change"] is not None for g in games])
    for k in tables[0].dtype.names:
        assert np.array_equal(tables[0][k][~changed], tables[1][k][~changed])
    differences = [g["change"] for g in games if g["change"] is not None]
    assert differences

    def subset(group):
        return {
            "matches": len(group),
            "first": sum((g["ranks"][1] == 1) - (g["ranks"][0] == 1) for g in group),
            "points": sum(g["points"][1] - g["points"][0] for g in group),
        }

    changes = {
        "hanchans": len(games),
        "different": int(changed.sum()),
        "same": int((~changed).sum()),
        "threat": sum(d["threat"] for d in differences),
        "plans": {
            plan: subset([g for g in games if g["change"] and g["change"]["plan"] == plan])
            for plan in sorted({d["plan"] for d in differences})
        },
        "risk": summarize(games, tables),
        "big_wins": [sum(g["big_wins"][i] for g in games) for i in range(2)],
    }
    for i, name in enumerate((START, best)):
        assert changes["risk"]["heavy"]["counts"][i][1] == result["offers"][name]["heavy"]
        assert all(0 <= g["big_wins"][i] <= r["wins"] for g, r in zip(games, tables[i], strict=True))
    if verify:
        assert changes == json.loads((folder / (stem + ".json")).read_text())
    else:
        (folder / (stem + ".json")).write_text(json.dumps(changes, indent=2) + "\n")
    print(changes, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", default=3, type=int)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for label in ("shape", "honor"):
        run(a.root.resolve(), a.workers, a.verify, label)
