"""League games for the sanma PPO continuation. The three-way arena permutes seats."""

import gzip
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from arena import KEY, Engine
from evaluate_joint import BASE
from selfplay import Player

TRAIN_FIRST = 400000
SCREEN_FIRST = 500000
FINAL_FIRST = 600000
UPDATES = 16
GROUP = 16
BLOCK = GROUP * 4
SNAPSHOTS = (4, 8, 12, 16)
START = "step24"
ORIGINAL = "baseline"
TRAINER = "learner"
FROZEN = ("joint", "step08", "step16", "step24", "step32")


def lineup(update):
    # The two halves contain three learner seats each for cross fitting.
    h = FROZEN[update % len(FROZEN)]
    other = FROZEN[(update + 2) % len(FROZEN)]
    if update >= 4 and update % 2 == 0:
        other = f"round{(update // 4) * 4:02}"
    return [
        (TRAINER, ORIGINAL, ORIGINAL),
        (TRAINER, TRAINER, other),
        (TRAINER, ORIGINAL, h),
        (TRAINER, TRAINER, ORIGINAL),
    ]


def score(events, final, ranks, learners, *, attack=False, pressure=False):
    starts, won, lost, hit_riichi, ron = [], [], [], [], []
    challenged, fight_wins = [], []
    stats = Counter()
    for ev in events:
        kind = ev["type"]
        if kind == "start_kyoku":
            starts.append(ev["scores"])
            for samples in (won, lost, hit_riichi, ron):
                samples.append([0, 0, 0])
            declared = set()
            challenged.append([0, 0, 0])
            fight_wins.append([0, 0, 0])
        elif kind == "reach_accepted":
            declared.add(ev["actor"])
            for seat in range(3):
                if seat != ev["actor"]:
                    challenged[-1][seat] = 1
        elif kind == "hora":
            actor, target = ev["actor"], ev["target"]
            won[-1][actor] = 1
            fight_wins[-1][actor] = challenged[-1][actor]
            if actor != target:
                lost[-1][target] = 1
                ron[-1][actor] = 1
                if actor in declared:
                    hit_riichi[-1][target] = 1
        elif kind in ("reach", "pon", "nukidora") and ev["actor"] in learners:
            stats[kind] += 1
    points = np.asarray([*starts, final])
    if not starts or starts[0] != [35000] * 3 or sum(final) != 105000 or sorted(ranks) != [0, 1, 2]:
        raise ValueError("Unbalanced game")
    order = np.argsort(np.argsort(-points, axis=1, kind="stable"), axis=1)
    if order[-1].tolist() != list(ranks):
        raise ValueError("Mismatched rank")
    values = (order == 0).astype(float) - 0.9 * (order == 2)
    rewards = np.clip(np.diff(points, axis=0) / 8000, -3, 3) + 0.30 * np.array(won)
    # A double ron is still one deal-in. Charge the extra risk only once.
    rewards -= 0.46 * np.array(lost) + 0.24 * np.array(hit_riichi)
    rewards += 0.58 * np.diff(values, axis=0) + 0.34 * (values[-1] - values[:-1])
    if attack:
        rewards += 0.10 * np.array(won) + 0.35 * np.array(ron)
        stats["ron_wins"] = int(np.sum(np.array(ron)[:, learners]))
    if pressure:
        rewards += 0.18 * np.array(fight_wins) - 0.40 * np.array(hit_riichi)
        stats["challenged"] = int(np.sum(np.array(challenged)[:, learners]))
        stats["fight_wins"] = int(np.sum(np.array(fight_wins)[:, learners]))
    for i in range(len(rewards) - 2, -1, -1):
        rewards[i] += 0.25 * rewards[i + 1]
    stats.update(
        hands=len(starts),
        seat_hands=len(starts) * len(learners),
        wins=int(np.sum(np.array(won)[:, learners])),
        deal_ins=int(np.sum(np.array(lost)[:, learners])),
        to_riichi=int(np.sum(np.array(hit_riichi)[:, learners])),
    )
    for seat in learners:
        stats[f"seat{seat}"] += 1
        stats[f"rank{ranks[seat] + 1}"] += 1
        stats["points"] += final[seat]
    return rewards, stats


def collect(job):
    return rollout(job, TRAIN_FIRST, TRAIN_FIRST + BLOCK * UPDATES)


def rollout(job, begin, end, *, attack=False, select=None):
    from libriichi.arena import ThreeWay

    model, pool, roles, first, temp, path = job
    if not begin <= first < first + GROUP <= end:
        raise ValueError("Invalid training seeds")
    active = Engine(model, "active", True).session
    bots = []
    for n, name in enumerate(roles):
        if name == TRAINER:
            bot = Player(active, n, first, GROUP, temp, select=select)
        else:
            bot = Engine(pool[name], str(n), name != ORIGINAL)
        bots.append(bot)
    rewards = {}
    stats = Counter(games=GROUP, learner_seats=GROUP * roles.count(TRAINER))
    with tempfile.TemporaryDirectory() as folder:
        games = ThreeWay(disable_progress_bar=True, log_dir=folder).py_vs_py_vs_py(*bots, (first, KEY), GROUP)
        if len(games) != GROUP:
            raise ValueError("Incomplete game batch")
        for i, (seed, key, names, final, ranks, assignment) in enumerate(games):
            if (seed, key) != (first + i, KEY) or names != list(map(str, assignment)):
                raise ValueError("Seat mapping error")
            seats = [j for j, n in enumerate(assignment) if roles[n] == TRAINER]
            with gzip.open(Path(folder) / f"{seed}_{key}_{i:04}.json.gz", "rt") as log:
                header = json.loads(next(log))
                if header["names"] != names or header["seed"] != [seed, key]:
                    raise ValueError("Unexpected replay")
                ret, counters = score(
                    map(json.loads, log), final, ranks, seats, attack=attack, pressure=select is not None
                )
            stats.update(counters)
            for seat in seats:
                rewards[i, assignment[seat]] = ret[:, seat]
    rows = []
    for n, bot in enumerate(bots):
        if roles[n] != TRAINER:
            continue
        for game, hand, x, m, a, logp, t, best in bot.played:
            rows.append((x, m, a, logp, t, rewards[game, n][hand]))
            stats["explored"] += int(a != best)
            if select is not None:
                stats["discard_options"] += int(m[:37].any())
                stats["push_reach"] += int(a == 37)
                stats["push_pon"] += int(a == 39)
            if m[41]:
                stats["ron" if m[43] else "tsumo"] += 1
                stats["declines"] += int(a != 41)
            if m[39] and not m[41]:
                stats["pon_choices"] += 1
            if attack and m[37] and not m[41]:
                stats["reach_choices"] += 1
    stats["actions"] = len(rows)
    fields = ("obs", "mask", "action", "logp", "temp", "returns")
    np.savez(path, **{k: np.asarray(v) for k, v in zip(fields, zip(*rows, strict=True), strict=True)})
    return dict(stats)


def jobs(root, i):
    folder = root / "run"
    pool = {k: root / "pool" / (k + ".onnx") for k in FROZEN}
    pool[ORIGINAL] = BASE
    pool.update({f"round{j:02}": folder / f"round{j:02}.onnx" for j in SNAPSHOTS if j <= i})
    model = pool[START] if i == 0 else folder / f"round{i:02}.onnx"
    temp = 0.75 if i < 8 else 0.60
    return [
        (model, pool, r, TRAIN_FIRST + i * BLOCK + j * GROUP, temp, folder / f"part{j}.npz")
        for j, r in enumerate(lineup(i))
    ]
