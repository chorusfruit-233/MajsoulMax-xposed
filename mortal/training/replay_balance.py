"""Replay the first changed decision in every matched parent/challenger game."""

import argparse
import csv
import gzip
import json
from pathlib import Path

from arena import KEY, Engine
from attack_stats import tile_id
from balance import START, eligible
from balance_stats import BalanceStats

TILES = [str(n) + s for s in "mps" for n in range(1, 10)] + list("ESWNPFC") + ["5mr", "5pr", "5sr"]


def plain(e):
    return {k: v for k, v in e.items() if k != "meta"}


def public_prefix(events, seat):
    cleaned = []
    for ev in events:
        e = plain(ev)
        if e["type"] == "start_kyoku":
            e["tehais"] = [t if j == seat else ["?"] * 13 for j, t in enumerate(e["tehais"])]
        elif e["type"] == "tsumo" and e["actor"] != seat:
            e["pai"] = "?"
        cleaned.append(e)
    return cleaned


def decision(prefix, seat, engines):
    from libriichi.state import PlayerState

    state = PlayerState(seat)
    for e in prefix:
        state.update(json.dumps(e))
    obs, mask = state.encode_obs(5, False)
    assert eligible(obs, mask)
    acts = [m.react_batch([obs], [mask], None)[0][0] for m in engines]
    stats = BalanceStats()
    stats.choice(obs, mask, acts[-1])
    one = bool(obs[631, 0])

    def back(a):
        return a < 37 and not (obs[643, tile_id(a)] or obs[644, tile_id(a)])

    assert acts[0] != acts[1] and not back(acts[1])
    if acts[1] == 37:
        label = "add_chase"
        assert stats["strong_offers"]
    elif acts[0] == 37:
        label = "skip_chase"
    elif one and back(acts[0]):
        label = "save_one"
    else:
        label = "other"
    return {
        "actions": acts,
        "kind": label,
        "one": one,
        "can_chase": bool(mask[37]),
        "wide_option": bool(stats["wide_offers"]),
        "high_option": bool(stats["high_offers"]),
        "retreat_before": bool(back(acts[0])),
    }


def extract(data, root, seat, row, i):
    act = plain(data[i])
    assert act["actor"] == seat and act["type"] in ("dahai", "reach")
    expected = 37 if act["type"] == "reach" else TILES.index(act["pai"])
    j = next(j for j in range(i + 1, len(data)) if data[j]["type"] == "end_kyoku")
    end = data[i:j]
    wins = [e for e in end if e["type"] == "hora"]
    next_score = next((e["scores"][seat] for e in data[j:] if e["type"] == "start_kyoku"), row["points"])
    return {
        "action": expected,
        "rank": row["rank"],
        "points": row["points"],
        "hand_delta": next_score - data[root]["scores"][seat],
        "won": any(e["actor"] == seat for e in wins),
        "deal": any(e["target"] == seat and e["actor"] != seat for e in wins),
    }


def record(x, y, rows, engines):
    seed, seat = rows[0]["seed"], rows[0]["seat"]
    assert all(e[0]["seed"] == [seed, KEY] and e[0]["names"][seat] == "candidate" for e in (x, y))
    for i, (a, b) in enumerate(zip(x, y)):
        if plain(a) != plain(b):
            break
    else:
        assert len(x) == len(y) and rows[0] == rows[1]
        return None
    j = next(j for j in range(i - 1, 0, -1) if x[j]["type"] == "start_kyoku")
    prefix = public_prefix(x[j:i], seat)
    info = decision(prefix, seat, engines)
    outcomes = [extract(z, j, seat, r, i) for z, r in zip([x, y], rows, strict=True)]
    assert [e["action"] for e in outcomes] == info["actions"]
    return {"seed": seed, "seat": seat, "prefix": prefix, **info, "outcomes": outcomes}


def summary(records):
    counts = {}
    for k in ("all", "add_chase", "skip_chase", "save_one", "other"):
        sub = [e for e in records if k == "all" or e["kind"] == k]
        counts[k] = {
            "games": len(sub),
            "with_high": sum(e["high_option"] for e in sub),
            "with_wide": sum(e["wide_option"] for e in sub),
            "arms": [
                {
                    "wins": sum(int(v["outcomes"][i]["won"]) for v in sub),
                    "deal_ins": sum(int(v["outcomes"][i]["deal"]) for v in sub),
                    "first": sum(int(v["outcomes"][i]["rank"] == 1) for v in sub),
                    "hand_delta": sum(v["outcomes"][i]["hand_delta"] for v in sub),
                }
                for i in range(2)
            ],
        }
    return counts


def engines(root, name, start=START):
    return [
        Engine(root / "pool" / f"{start}.onnx", "candidate", True),
        Engine(root / "run" / f"{name}.onnx", "candidate", True),
    ]


def batch(folder, name, first, policies, start=START):
    paths = []
    tables = []
    for k in (start, name):
        stem = f"{k}-{first}"
        path = folder / "records" / stem
        if not (path / "complete").is_file():
            raise ValueError(f"Missing records for {stem}")
        paths.append(path)
        with (folder / "batches" / (stem + ".csv")).open() as f:
            tables.append([{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)])
    changes = []
    for rows in zip(*tables, strict=True):
        assert rows[0]["seed"] == rows[1]["seed"] and rows[0]["seat"] == rows[1]["seat"]
        log = f"{rows[0]['seed']}_{KEY}_{'abc'[rows[0]['seat']]}.json.gz"
        games = []
        for path in paths:
            with gzip.open(path / log, "rt") as f:
                games.append([json.loads(s) for s in f])
        item = record(*games, rows, policies)
        if item is not None:
            changes.append(item)
    return changes


def run(root, verify=False):
    folder = root / "final"
    data = json.loads((folder / "result.json").read_text())
    name = data["selected"]
    m = data["manifest"]
    start = data.get("parent", START)
    matches = engines(root, name, start)
    path = folder / "changes.json.gz"
    if verify:
        with gzip.open(path, "rt") as f:
            all_data = json.load(f)
        for d in all_data:
            actual = decision(d["prefix"], d["seat"], matches)
            assert all(d[k] == v for k, v in actual.items())
    else:
        all_data = []
        for first in range(m["first"], m["first"] + m["seeds"], m["batch"]):
            all_data.extend(batch(folder, name, first, matches, start))
        path.write_bytes(gzip.compress(json.dumps(all_data).encode(), mtime=0))
    keyed = {(e["seed"], e["seat"]): e for e in all_data}
    assert len(keyed) == len(all_data)
    tables = []
    for k in (start, name):
        with (folder / (k + ".csv")).open() as f:
            tab = {(int(row["seed"]), int(row["seat"])): row for row in csv.DictReader(f)}
            assert len(tab) == m["seeds"] * 3
            tables.append(tab)
    assert tables[0].keys() == tables[1].keys() and keyed.keys() <= tables[0].keys()
    for key in tables[0]:
        if key not in keyed:
            assert tables[0][key] == tables[1][key]
            continue
        e = keyed[key]
        for i, arm in enumerate(e["outcomes"]):
            assert arm["action"] == e["actions"][i]
            assert all(arm[k] == int(tables[i][key][k]) for k in ("rank", "points"))
    sums = summary(all_data)
    meta = {"total_pairs": m["seeds"] * 3, "selected": name, "categories": sums}
    dest = folder / "changes.json"
    if verify:
        assert json.loads(dest.read_text()) == meta
    else:
        dest.write_text(json.dumps(meta, indent=2) + "\n")
    print("Verified", sums["all"]["games"], "first differences in", meta["total_pairs"], "pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify", action="store_true")
    opts = parser.parse_args()
    run(opts.root.resolve(), opts.verify)
