"""Cross-check every unshuffled training branch against historical settlement."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from arena import KEY
from balance import START
from dama_rollout import cases, selected


def extract(source, root, *, start=START, choose=selected):
    data = cases(root)
    ids = choose(data)
    grouped = defaultdict(list)
    for j in ids:
        e = data[j]
        grouped[e["seed"], e["seat"]].append(j)
    records = {}
    for (seed, seat), subset in grouped.items():
        path = source / f"{start}-{seed // 8 * 8}" / f"{seed}_{KEY}_{'abc'[seat]}.json.gz"
        with gzip.open(path, "rt") as f:
            game = [json.loads(line) for line in f]
        hands = {}
        for ev in game:
            if ev["type"] == "start_kyoku":
                key = ("ESW".index(ev["bakaze"]) * 3 + ev["kyoku"] - 1, ev["honba"])
                assert key not in hands
                hand = []
                hands[key] = hand
            if ev["type"] not in ("start_game", "end_game"):
                hand.append(ev)
        for j in subset:
            e = data[j]
            hand = hands[e["round"], e["honba"]]
            assert (hand[e["index"]]["type"] == "reach") == e["reach"]
            scores = np.array(e["scores"])
            win = hit = accepted = False
            for ev in hand:
                if ev["type"] == "reach_accepted":
                    scores[ev["actor"]] -= 1000
                    accepted |= ev["actor"] == seat
                if ev["type"] in ("ryukyoku", "hora"):
                    scores += np.array(ev.get("deltas") or [0, 0, 0])
                if ev["type"] == "hora":
                    win |= ev["actor"] == seat
                    hit |= ev["target"] == seat and ev["actor"] != seat
            records[j] = [*scores, (105000 - int(scores.sum())) // 1000, int(win), int(hit), int(accepted)]
    np.save(root / "historical.npy", np.array([records[j] for j in ids], np.int32))


def check(root, *, choose=selected):
    items = cases(root)
    data = np.load(root / "branches.npz")
    result = data["results"]
    ids = choose(items)
    np.testing.assert_array_equal(data["ids"], ids)
    choice = np.array([int(items[j]["reach"]) for j in ids])
    reference = np.load(root / "historical.npy")
    np.testing.assert_array_equal(result[np.arange(len(ids)), 0, choice, :7], reference)
    print("Matched", len(ids), "original branches including", int(choice.sum()), "riichi decisions")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--source", type=Path)
    a = p.parse_args()
    if a.source:
        extract(a.source, a.root)
    if (a.root / "branches.npz").exists():
        check(a.root)
