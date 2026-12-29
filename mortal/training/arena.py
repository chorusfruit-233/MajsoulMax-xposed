"""Evaluate two local sanma ONNX policies with Mateces' pinned libriichi v5 arena."""

import argparse
import csv
import gzip
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from compare import DEFENSE

KEY = 51015
COLUMNS = ("seed", "seat", "rank", "points", "hands", "wins", "deal_ins", "riichi", "north")


RIICHI_NORTH = "drawn_only"


def legal_actions(state, mask):
    """Mirror the game offer for sanma North after an accepted riichi.

    The pinned port also offers a held North, which changes the frozen hand.
    In riichi the unique permitted discard identifies the actual draw. The
    port keeps North in slot 30, and nuki in slot 38. Never add permission
    where the wall, replacement limit or client mask removed it.
    """
    if mask[38] and state[637, 0] and not mask[30]:
        mask = mask.copy()
        mask[38] = False
    return mask


class Engine:
    engine_type = "mortal"
    is_oracle = False
    observer = None
    track_win_preference = False
    version = 5
    # The port's fast discard path can bypass a legal post-riichi North.
    enable_quick_eval = False
    enable_rule_based_agari_guard = False

    def __init__(self, path, name, learned_agari=False):
        self.name = name
        self.learned_agari = learned_agari
        self.offers = {"ron": 0, "tsumo": 0, "declined_ron": 0, "declined_tsumo": 0}
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def react_batch(self, states, masks, invisible):
        if invisible is not None:
            raise ValueError("Unexpected oracle information")
        values = []
        effective = []
        for state, offered in zip(states, masks, strict=True):
            legal = legal_actions(state, offered)
            effective.append(legal.tolist())
            scores = self.session.run(None, {"obs": state[None], "mask": legal[None]})[0][0]
            if not legal.any() or not np.isfinite(scores[legal]).all():
                raise ValueError("Expected a finite score for each available action")
            scores[~legal] = -1e8
            # Original training excluded all wins. Only explicitly trained
            # policies may choose to continue instead of accepting a win.
            if legal[41]:
                kind = "ron" if legal[43] else "tsumo"
                if self.track_win_preference and scores.argmax() != 41:
                    key = "would_decline_" + kind
                    self.offers[key] = self.offers.get(key, 0) + 1
                if not self.learned_agari:
                    scores[41] = 1e6
                self.offers[kind] += 1
                if scores.argmax() != 41:
                    self.offers["declined_" + kind] += 1
            if self.observer is not None:
                self.observer.choice(state, legal, int(scores.argmax()))
            values.append(scores.tolist())
        return np.argmax(values, 1).tolist(), values, effective, [True] * len(states)


def counts(path, seed, names, details=False, defense=False):
    total = 0
    wins, losses, riichi, north, pon, tsumo = ([0] * 3 for _ in range(6))
    exposed, hit, won, paid = ([0] * 3 for _ in range(4))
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
                declared = set()
                riichi_hits = set()
                last_draw = None
            elif kind == "tsumo":
                last_draw = (event["actor"], event["pai"])
            elif kind == "dahai":
                last_draw = None
            elif kind == "reach_accepted":
                # For each seat count an opposing declaration once per hand.
                who = event["actor"]
                if defense:
                    for seat in range(3):
                        if seat != who and not (declared - {seat}):
                            exposed[seat] += 1
                declared.add(who)
            elif kind == "hora":
                who, target = event["actor"], event["target"]
                wins[who] += 1
                if defense:
                    won[who] += event["deltas"][who]
                    if who != target:
                        paid[target] -= event["deltas"][target]
                        if who in declared and target not in riichi_hits:
                            hit[target] += 1
                            riichi_hits.add(target)
                if who == target:
                    tsumo[who] += 1
                # A double ron has two winners but only one deal-in.
                if who != target and target not in charged:
                    losses[target] += 1
                    charged.add(target)
            elif kind == "pon":
                pon[event["actor"]] += 1
            elif kind == "reach":
                riichi[event["actor"]] += 1
            elif kind == "nukidora":
                actor = event["actor"]
                if actor in declared and last_draw != (actor, "N"):
                    raise ValueError("A held North was extracted after riichi")
                north[actor] += 1
                last_draw = None
    rows = [[total, wins[i], losses[i], riichi[i], north[i]] for i in range(3)]
    if details:
        for i, row in enumerate(rows):
            row.extend((pon[i], tsumo[i]))
    if defense:
        for i, row in enumerate(rows):
            row.extend((exposed[i], hit[i], won[i], paid[i]))
    return rows


def play(args):
    from libriichi.arena import OneVsTwo, ThreeWay

    old = Engine(args.baseline, "baseline")
    learned = getattr(args, "learned_agari", False)
    if learned and not args.candidate:
        raise ValueError("Learned win decisions require a candidate")
    new = Engine(args.candidate, "candidate", learned) if args.candidate else None
    measured = new or old
    if getattr(args, "shape", False):
        from shape_stats import ShapeStats

        measured.observer = ShapeStats()
        measured.track_win_preference = bool(new)
    elif getattr(args, "balance", False):
        from balance_stats import BalanceStats

        measured.observer = BalanceStats()
    elif getattr(args, "pressure", False):
        from pressure_stats import PressureStats

        measured.observer = PressureStats()
    elif getattr(args, "attack", False):
        from attack_stats import AttackStats

        measured.observer = AttackStats()
    for path in [args.baseline, args.candidate]:
        if path:
            print(path.name, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    start = time.monotonic()
    with args.out.open("x", newline="") as output, tempfile.TemporaryDirectory() as folder:
        writer = csv.writer(output, lineterminator="\n")
        details = getattr(args, "details", False)
        defense = getattr(args, "defense", False)
        writer.writerow(COLUMNS + (("pon", "tsumo") if details else ()) + (DEFENSE if defense else ()))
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
                stats = counts(log, seed, names, details, defense)
                if measured.observer is not None:
                    measured.observer.game(log, seats)
                if getattr(args, "records", None) is not None:
                    shutil.copyfile(log, args.records / log.name)
                log.unlink()
                for seat in seats:
                    rows.append([seed, seat, ranks[seat] + 1, scores[seat], *stats[seat]])
            expected = [(s, p) for s in range(first, first + size) for p in range(3)]
            if [(r[0], r[1]) for r in rows] != expected:
                raise ValueError("Missing games or unbalanced seats")
            writer.writerows(rows)
            output.flush()
            print(offset + size, "seeds in", round(time.monotonic() - start, 1), "s", flush=True)

    return {**measured.offers, **(measured.observer or {})}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--candidate", type=Path, help="Omit for the all-baseline control")
    parser.add_argument("--start", type=int, default=10000)
    parser.add_argument("--seeds", type=int, default=768)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--learned-agari", action="store_true", help="Use the candidate's win decisions")
    print(json.dumps(play(parser.parse_args())))
