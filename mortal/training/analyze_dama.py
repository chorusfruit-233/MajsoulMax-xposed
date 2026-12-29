"""Run both policies on the same decisions, then reconcile full-match divergence."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import guard
import numpy as np
from attack_stats import tile_id
from balance import START, WIDE, eligible
from dama_cases import load_state, scan
from replay_balance import engines, public_prefix
from selfplay import pack


def analyze(entry, models, start=START):
    seat, prefix = entry["seat"], entry["prefix"]
    assert prefix == public_prefix(prefix, seat)
    state = load_state(prefix, seat)
    obs, mask = state.encode_obs(5, False)
    assert eligible(obs, mask) and mask[37]
    assert np.flatnonzero(mask).tolist() == entry["mask"]
    discard = entry["discard"]
    tile = tile_id(discard)
    assert obs[645, tile] and mask[discard]
    state.update(json.dumps({"type": "reach", "actor": seat}))
    post, legal = state.encode_obs(5, False)
    actions = []
    for model in models:
        y = model.session.run(None, {"obs": obs[None], "mask": mask[None]})[0][0]
        p = model.session.run(None, {"obs": post[None], "mask": legal[None]})[0][0]
        assert np.isfinite(y[mask]).all() and mask[y.argmax()]
        assert int(y[:37].argmax()) == discard
        assert int(p.argmax()) == entry["after"] and legal[p.argmax()]
        actions.append(int(y.argmax()))
    assert actions[0] == (37 if entry["reach"] else discard)
    assert actions[1] in (37, discard)
    copies = round(4 * (obs[659 + tile] * (1 - obs[609])).sum())
    a, v, p = np.rint(obs[[658, 763, 746]] * 255)
    high = p[tile] >= 8 and a[0] * v[tile] * 30000 >= 8000 * 255 * p[tile]
    assert high == entry["high"]
    target = bool(high and discard == entry["after"] and copies >= 1)
    assert target or actions[0] == actions[1]
    extra = {}
    if start == guard.START:
        extra = guard.signals(pack(obs), discard)
        assert copies == extra["copies"]
        if actions[0] != actions[1]:
            assert guard.eligible({**entry, **extra}) and actions == [37, discard]
    river = obs[532 if obs[625, 0] else 539]
    own = obs[0] > 0
    return {
        **extra,
        "actions": actions,
        "target": target,
        "copies": copies,
        "river": bool(river[tile]),
        "safe_types": int(((river > 0) & own).sum()),
        "rank": int(obs[13:16, 0].argmax()) + 1,
        "gap": round(100000 * (obs[7, 0] - max(obs[9, 0], obs[11, 0]))),
    }


def describe(items):
    tests = {
        "all": lambda d: True,
        "wide": lambda d: d["copies"] >= WIDE,
        "narrow": lambda d: d["copies"] < WIDE,
        "river": lambda d: d["river"],
        "other": lambda d: not d["river"],
        "reserves": lambda d: d["safe_types"] > int(d["river"]),
        "few": lambda d: d["safe_types"] <= int(d["river"]),
        "leader": lambda d: d["rank"] == 1,
        "behind": lambda d: d["rank"] != 1,
        "second": lambda d: d["rank"] == 2,
        "third": lambda d: d["rank"] == 3,
        "east": lambda d: d["round"] < 3,
        "late": lambda d: d["round"] >= 3,
        "last": lambda d: d["round"] >= 5,
        "late_lead": lambda d: d["round"] >= 3 and d["rank"] == 1,
        "late_behind": lambda d: d["round"] >= 3 and d["rank"] != 1,
        "late_far": lambda d: d["round"] >= 3 and d["gap"] < -8000,
        "valuable": lambda d: d["estimate"] >= 12000,
    }
    if items and "exposed" in items[0]:
        tests.update(
            {
                "enabled": guard.eligible,
                "protected": lambda d: not guard.eligible(d),
                "high_risk": lambda d: guard.eligible(d) and d["risk"],
                "lower_risk": lambda d: guard.eligible(d) and not d["risk"],
                "known": lambda d: d["copies"] < WIDE and not d["exposed"],
                "very_short": lambda d: guard.eligible(d) and d["copies"] <= 2,
                "three_four": lambda d: guard.eligible(d) and d["copies"] >= 3,
                "guard_lead": lambda d: guard.eligible(d) and d["rank"] == 1,
                "guard_behind": lambda d: guard.eligible(d) and d["rank"] != 1,
            }
        )
    target = [d for d in items if d["target"]]
    groups = {}
    for name, test in tests.items():
        rows = [d for d in target if test(d)]
        old = sum(d["actions"][0] == 37 for d in rows)
        new = sum(d["actions"][1] == 37 for d in rows)
        added = sum(a != 37 and b == 37 for a, b in (d["actions"] for d in rows))
        groups[name] = {"n": len(rows), "old": old, "new": new, "added": added, "skipped": added + old - new}
    first = {}
    for e in target:
        if e["actions"][0] != e["actions"][1]:
            first.setdefault((e["seed"], e["seat"]), e)
    hands = {(e["seed"], e["seat"], e["round"], e["honba"]) for e in target}
    counts = {
        "legal": len(items),
        "eligible_hands": len(hands),
        "eligible_games": len({e[:2] for e in hands}),
        "changed_games": len(first),
        "groups": groups,
    }
    return counts, first


def process(job, *, start=START):
    folder, name, first, saved = job
    models = engines(folder, name, start)
    if saved is None:
        rows = scan((folder / "final/records", folder / "pool" / f"{start}.onnx", first), start=start)
        for d in rows:
            del d["obs"]
            d.update(analyze(d, models, start))
    else:
        rows = saved
        for d in rows:
            assert first <= d["seed"] < first + 8
            assert all(d[k] == v for k, v in analyze(d, models, start).items())
    return rows


def run(root, workers, verify):
    folder = root / "final"
    result = json.loads((folder / "result.json").read_text())
    name, m = result["selected"], result["manifest"]
    path = folder / "decisions.json.gz"
    starts = list(range(m["first"], m["first"] + m["seeds"], 8))
    saved = {}
    if verify:
        saved = {i: [] for i in starts}
        with gzip.open(path, "rt") as f:
            for d in json.load(f):
                saved[d["seed"] // 8 * 8].append(d)
    items = []
    with ProcessPoolExecutor(workers) as pool:
        jobs = [(root, name, i, saved.get(i)) for i in starts]
        for block in pool.map(partial(process, start=result.get("parent", START)), jobs):
            items.extend(block)
    counts, first = describe(items)
    with gzip.open(folder / "changes.json.gz", "rt") as f:
        changes = json.load(f)
    assert len(changes) == len(first)
    for e in changes:
        key = e["seed"], e["seat"]
        d = first.pop(key)
        assert d["actions"] == e["actions"] and d["prefix"] == e["prefix"]
        assert e["kind"] in ("add_chase", "skip_chase")
    assert not first
    dest = folder / "decisions.json"
    if verify:
        assert counts == json.loads(dest.read_text())
    else:
        path.write_bytes(gzip.compress(json.dumps(items).encode(), mtime=0))
        dest.write_text(json.dumps(counts, indent=2) + "\n")
    print("Matched", len(changes), "first differences.", counts["groups"]["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    run(a.root.resolve(), a.workers, a.verify)
