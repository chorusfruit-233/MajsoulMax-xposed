"""Check the optional sanma win policy using the paired deployment matches.

The default runs record the model's choice at *every* win offer before
forcing the simulated player to accept. A deterministic run cannot depart
from the default path unless such an offer would have been declined.
Replay every affected block in full using unconstrained model choices and
one unchanged block per model as a control. Count the resulting games once.
"""

import argparse
import gzip
import json
import os
import tempfile
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from arena import play
from compare import load, measures, totals
from evaluate_joint import BASE
from evaluate_shape import BATCH, STAGES, manifest, policies


def flagged(c):
    return c.get("would_decline_ron", 0) + c.get("would_decline_tsumo", 0)


def replay_ids(blocks):
    flagged_ids = [i for i, b in enumerate(blocks) if flagged(b)]
    controls = [i for i, b in enumerate(blocks) if not flagged(b)]
    return sorted(flagged_ids + controls[:1])


def replay(meta, path, start):
    import libriichi.arena

    assert getattr(libriichi.arena, "three_riichi_abort", True) == meta["three_riichi_abort"]
    assert getattr(libriichi.arena, "end_points", 30000) == meta["points"]
    with tempfile.TemporaryDirectory() as d, open(os.devnull, "w") as sink, redirect_stdout(sink):
        args = SimpleNamespace(
            baseline=BASE,
            candidate=path,
            learned_agari=True,
            shape=True,
            details=True,
            defense=True,
            out=Path(d) / "games.csv",
            batch=BATCH,
            start=start,
            seeds=BATCH,
        )
        counts = play(args)
        return {"offers": counts, "csv": args.out.read_text()}


def replace_batch(table, prior, rerun):
    counts = Counter(rerun["offers"])
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d) / "games.csv"
        tmp.write_text(rerun["csv"])
        replacement = load(tmp)
    for k in ("ron", "tsumo"):
        assert 0 <= counts["declined_" + k] == counts["would_decline_" + k] <= counts[k]
    assert replacement.dtype == table.dtype and replacement.shape == table.shape
    assert np.array_equal(replacement["seed"], table["seed"])
    assert np.array_equal(replacement["seat"], table["seat"])
    assert counts["all_deals"] == replacement["deal_ins"].sum()
    assert 0 <= counts["heavy"] <= counts["all_deals"]
    if not flagged(prior):
        np.testing.assert_array_equal(replacement, table)
        assert dict(counts) == prior
    else:
        assert flagged(counts) > 0
    table[:] = replacement
    return counts


def run(root, stage, verify=False):
    paths = policies(root)
    folder = root / stage
    main = json.loads((folder / "result.json").read_text())
    meta = manifest(paths, stage)
    assert meta == main["manifest"] and meta["win_rule"] == "accept"
    with gzip.open(folder / "blocks.json.gz", "rt") as f:
        raw = json.load(f)
    saved = folder / "optional.json"
    previous = json.loads(saved.read_text()) if verify else {}
    result = {}
    for name, path in paths.items():
        if name == "baseline":
            continue  # the reference model was not trained to decide wins
        blocks = raw[name]
        table = load(folder / (name + ".csv"))
        assert len(table) == meta["seeds"] == BATCH * len(blocks)
        original = table.copy()
        reruns = {}
        counts = Counter()
        targets = set(replay_ids(blocks))
        for i, prior in enumerate(blocks):
            assert not prior["declined_ron"] and not prior["declined_tsumo"]
            if i not in targets:
                assert not flagged(prior)
                counts.update(prior)
                continue
            start = meta["first"] + BATCH * i
            run = previous[name]["reruns"][str(start)] if verify else replay(meta, path, start)
            reruns[str(start)] = run
            updated = replace_batch(table[BATCH * i : BATCH * (i + 1)], prior, run)
            counts.update(updated)
        t = {k: int(v.sum()) for k, v in totals(table).items()}
        accepted = counts["ron"] + counts["tsumo"] - flagged(counts)
        aborted = counts["all_riichi_offers"] if meta["three_riichi_abort"] else 0
        assert 0 <= accepted - t["wins"] <= aborted
        result[name] = {
            "sha256": meta["sha256"][name],
            "offers": {k: counts[k] for k in ("ron", "tsumo", "declined_ron", "declined_tsumo")},
            "flagged_blocks": sum(bool(flagged(c)) for c in blocks),
            "changed_games": int((table != original).sum()),
            "changed_ranks": int((table["rank"] != original["rank"]).sum()),
            "counts": t,
            "metrics": {**measures(t), "heavy_pct": 100 * counts["heavy"] / t["hands"]},
            "reruns": reruns,
        }
    if verify:
        assert previous == result
    else:
        saved.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for key, result in run(a.root, a.stage, a.verify).items():
        print(key, result["offers"], result["changed_games"], result["changed_ranks"])
