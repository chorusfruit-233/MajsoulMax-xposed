"""Evaluate two local sanma ONNX policies with Mateces' pinned libriichi v5 arena."""

import argparse
import csv
import gzip
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

KEY = 51015
COLUMNS = ("seed", "seat", "rank", "points", "hands", "wins", "deal_ins", "riichi", "north")


class Engine:
    engine_type = "mortal"
    is_oracle = False
    version = 5
    # The port's fast discard path can bypass a legal post-riichi North.
    enable_quick_eval = False
    enable_rule_based_agari_guard = False

    def __init__(self, path, name):
        self.name = name
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def react_batch(self, states, masks, invisible):
        if invisible is not None:
            raise ValueError("Unexpected oracle information")
        values = []
        for state, legal in zip(states, masks, strict=True):
            scores = self.session.run(None, {"obs": state[None], "mask": legal[None]})[0][0]
            if not legal.any() or not np.isfinite(scores[legal]).all():
                raise ValueError("Expected a finite score for each available action")
            scores[~legal] = -1e8
            # In the app the game handles win prompts separately. Both agents
            # always take an available win, which was excluded from training.
            if legal[41]:
                scores[41] = 1e6
            values.append(scores.tolist())
        return np.argmax(values, 1).tolist(), values, [m.tolist() for m in masks], [True] * len(states)


def counts(path, seed, names):
    total = 0
    wins, losses, riichi, north = ([0] * 3 for _ in range(4))
    with gzip.open(path, "rt") as log:
        header = json.loads(next(log))
        if header["seed"] != [seed, KEY] or header["names"] != list(names):
            raise ValueError("Replay does not match result")
        for line in log:
            event = json.loads(line)
            kind = event["type"]
            if kind == "start_kyoku":
                total += 1
                charged = set()
            elif kind == "hora":
                who, target = event["actor"], event["target"]
                wins[who] += 1
                # A double ron has two winners but only one deal-in.
                if who != target and target not in charged:
                    losses[target] += 1
                    charged.add(target)
            elif kind == "reach":
                riichi[event["actor"]] += 1
            elif kind == "nukidora":
                north[event["actor"]] += 1
    return [[total, wins[i], losses[i], riichi[i], north[i]] for i in range(3)]


def play(args):
    from libriichi.arena import OneVsTwo, ThreeWay

    old = Engine(args.baseline, "baseline")
    new = Engine(args.candidate, "candidate") if args.candidate else None
    for path in [args.baseline, args.candidate]:
        if path:
            print(path.name, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    start = time.monotonic()
    with args.out.open("x", newline="") as output, tempfile.TemporaryDirectory() as folder:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(COLUMNS)
        arena = (OneVsTwo if new else ThreeWay)(disable_progress_bar=True, log_dir=folder)
        for offset in range(0, args.seeds, args.batch):
            size = min(args.batch, args.seeds - offset)
            first = offset + args.start
            if new:
                games = arena.py_vs_py_detailed(new, old, (first, KEY), size)
            else:
                # All agents are identical. A single control gives the result
                # for each seat without playing the same game three times.
                games = arena.py_vs_py_vs_py(old, old, old, (first, KEY), size)
            rows = []
            for i, game in enumerate(games):
                if new:
                    seed, key, split, names, scores, ranks, seat = game
                    if seat != split or names[seat] != new.name or names.count(old.name) != 2:
                        raise ValueError("Unexpected challenger assignment")
                    suffix = "abc"[seat]
                    seats = [seat]
                else:
                    seed, key, names, scores, ranks, _ = game
                    suffix = f"{i:04}"
                    seats = range(3)
                if key != KEY or sorted(ranks) != [0, 1, 2] or sum(scores) != 105000:
                    raise ValueError(f"Invalid game result: {game}")
                log = Path(folder) / f"{seed}_{key}_{suffix}.json.gz"
                stats = counts(log, seed, names)
                log.unlink()
                for seat in seats:
                    rows.append([seed, seat, ranks[seat] + 1, scores[seat], *stats[seat]])
            expected = [(s, p) for s in range(first, first + size) for p in range(3)]
            if [(r[0], r[1]) for r in rows] != expected:
                raise ValueError("Missing games or unbalanced seats")
            writer.writerows(rows)
            output.flush()
            print(offset + size, "seeds in", round(time.monotonic() - start, 1), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--candidate", type=Path, help="Omit for the all-baseline control")
    parser.add_argument("--start", type=int, default=10000)
    parser.add_argument("--seeds", type=int, default=768)
    parser.add_argument("--batch", type=int, default=8)
    play(parser.parse_args())
