"""On-policy sanma rollouts. Training requires the separate trajectory_arena build."""

import gzip
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
from arena import KEY, Engine
from dataset import CHANNELS

TRAIN_FIRST = 100000
SCREEN_FIRST = 200000
FINAL_FIRST = 300000


def pack(obs):
    required = obs[659:727].reshape(2, 34, 34)
    live = (required * (1 - obs[609])).sum(2) * (12 / 255)
    x = np.concatenate((obs[CHANNELS], live))
    return np.clip(np.rint(x * 255), 0, 255).astype(np.uint8)


def probabilities(scores, legal, temp):
    if not legal.any() or not np.isfinite(scores[legal]).all() or temp <= 0:
        raise ValueError("invalid decision")
    p = np.where(legal, scores, -np.inf)
    p = np.exp((p - np.max(p)) / temp)
    return p / p.sum()


class Player(Engine):
    def __init__(self, session, number, start, size, temperature, *, select=None):
        self.select = select
        self.session = session
        self.name = str(number)
        self.temperature = temperature
        self.rng = [np.random.default_rng([start + i, number, 6155]) for i in range(size)]
        self.played = []
        self.slots = None

    def record_slots(self, slots):
        self.slots = slots

    def react_batch(self, states, masks, invisible):
        if self.slots is None or invisible is not None:
            raise ValueError("Expected a training arena without hidden observations")
        actions, values = [], []
        for obs, mask, (game, hand, kan) in zip(states, masks, self.slots, strict=True):
            q = self.session.run(None, {"obs": obs[None], "mask": mask[None]})[0][0]
            best = int(np.argmax(np.where(mask, q, -np.inf)))
            # The port pre-fetches a choice of kan tile even when no kan is
            # ultimately made. A pending three-riichi abort also ignores input.
            aborted = obs[625, 0] and obs[626, 0] and obs[637, 0]
            if kan or aborted or mask.sum() < 2 or (self.select is not None and not self.select(obs, mask)):
                action = best
            else:
                temp = self.temperature if not mask[41] else 1.0
                p = probabilities(q, mask, temp)
                action = int(
                    np.searchsorted(
                        p.cumsum(dtype=np.float64) / p.sum(dtype=np.float64),
                        self.rng[game].random(),
                        side="right",
                    )
                )
                if not mask[action] or p[action] <= 0:
                    raise ValueError("Invalid masked draw")
                self.played.append(
                    (game, hand, pack(obs), mask.copy(), action, np.log(p[action]), temp, best)
                )
            actions.append(action)
            values.append(q.tolist())
        self.slots = None
        return actions, values, [m.tolist() for m in masks], [False] * len(actions)


def read_game(events, final, ranks):
    scores, wins, deal, riichi, pon = [], [], [], 0, 0
    for ev in events:
        kind = ev["type"]
        if kind == "start_kyoku":
            scores.append(ev["scores"])
            wins.append([0] * 3)
            deal.append([0] * 3)
        elif kind == "hora":
            who, target = ev["actor"], ev["target"]
            wins[-1][who] = 1
            if who != target:
                deal[-1][target] = 1
        elif kind == "reach":
            riichi += 1
        elif kind == "pon":
            pon += 1
    scores = np.asarray([*scores, final])
    if scores[0].tolist() != [35000] * 3 or sum(final) != 105000 or sorted(ranks) != [0, 1, 2]:
        raise ValueError("Inconsistent scores")
    order = np.argsort(np.argsort(-scores, axis=1, kind="stable"), axis=1)
    if list(order[-1]) != list(ranks):
        raise ValueError("Bad rank")
    # Next-hand scores include deposits, repeat bonuses and all winners.
    # Only the terminal state credits unclaimed riichi sticks.
    delta = np.diff(scores, axis=0)
    utility = (order == 0).astype(float) - 0.7 * (order == 2)
    returns = np.clip(delta / 8000, -3, 3) + 0.26 * np.array(wins) - 0.14 * np.array(deal)
    returns += 0.28 * np.diff(utility, axis=0) + 0.15 * (utility[-1] - utility[:-1])
    for t in range(len(returns) - 2, -1, -1):
        returns[t] += 0.18 * returns[t + 1]
    info = {
        "hands": len(returns),
        "wins": int(np.sum(wins)),
        "deal_ins": int(np.sum(deal)),
        "pon": pon,
        "riichi": riichi,
    }
    return returns, info


def collect(job):
    from libriichi.arena import ThreeWay

    model, start, size, temp, destination = job
    if not TRAIN_FIRST <= start < start + size <= SCREEN_FIRST:
        raise ValueError("Outside training range")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    agents = [Player(session, i, start, size, temp) for i in range(3)]
    counters = Counter(games=size)
    rewards = {}
    with tempfile.TemporaryDirectory() as tmp:
        arena = ThreeWay(disable_progress_bar=True, log_dir=tmp)
        games = arena.py_vs_py_vs_py(*agents, (start, KEY), size)
        if len(games) != size:
            raise ValueError("Incomplete self-play")
        for i, (seed, key, names, scores, ranks, assignment) in enumerate(games):
            if (seed, key) != (start + i, KEY) or names != list(map(str, assignment)):
                raise ValueError("Seat mapping changed")
            with gzip.open(Path(tmp) / f"{seed}_{key}_{i:04}.json.gz", "rt") as f:
                h = json.loads(next(f))
                if h["names"] != names or h["seed"] != [seed, key]:
                    raise ValueError("Unexpected game")
                reward, stats = read_game(map(json.loads, f), scores, ranks)
            counters.update(stats)
            for seat, n in enumerate(assignment):
                rewards[i, n] = reward[:, seat]
    rows = []
    for n, agent in enumerate(agents):
        for game, hand, x, mask, action, lp, temperature, best in agent.played:
            rows.append((x, mask, action, lp, temperature, rewards[game, n][hand]))
            counters["explored"] += int(action != best)
            if mask[41]:
                counters["ron" if mask[43] else "tsumo"] += 1
                counters["declines"] += int(action != 41)
    counters["actions"] = len(rows)
    np.savez(
        destination,
        **{
            k: np.asarray(v)
            for k, v in zip(
                ("obs", "mask", "action", "logp", "temp", "returns"), zip(*rows, strict=True), strict=True
            )
        },
    )
    return dict(counters)
