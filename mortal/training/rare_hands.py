"""Generate public, encoder-checked win offers on infrequent closed sanma hands."""

import argparse
import random
from collections import Counter
from pathlib import Path

import numpy as np
from arena import Engine
from dama_cases import load_state
from replay_balance import TILES

ENDS = (0, 8, 9, 17, 18, 26)
ORPHANS = (*ENDS, *range(27, 34))
SUITED = tuple(range(9, 27))
SANMA = (0, *range(8, 34))
FAMILIES = (
    "kokushi",
    "suuankou",
    "daisangen",
    "shousuushi",
    "daisuushi",
    "tsuuiisou",
    "chinroutou",
    "ryuuiisou",
    "chuuren",
)
AVAIL = {t: (3 if t in (13, 22) else 4) for t in SANMA}


def sample(rng, family, ron):
    """Return a complete fourteen-tile hand and the last tile."""

    def pons(group):
        return [t for t in group for _ in range(3)]

    def triplets(allowed):
        keys = rng.sample(allowed, 5)
        return pons(keys[:4]) + keys[4:] * 2

    def run():
        t = rng.choice([9, 18]) + rng.randrange(7)
        return [t, t + 1, t + 2]

    if family == "kokushi":
        hand = list(ORPHANS) + [rng.choice(ORPHANS)]
    elif family == "suuankou":
        hand = triplets(SANMA)
    elif family == "daisangen":
        hand = pons([31, 32, 33]) + run()
        hand.extend([rng.choice([t for t in SANMA if t not in hand])] * 2)
    elif family == "shousuushi":
        winds = rng.sample(range(27, 31), 4)
        hand = pons(winds[:3]) + run() + winds[3:] * 2
    elif family == "daisuushi":
        hand = pons(range(27, 31)) + [rng.choice(SUITED)] * 2
    elif family == "tsuuiisou":
        hand = list(range(27, 34)) * 2
    elif family == "chinroutou":
        hand = triplets(ENDS)
    elif family == "ryuuiisou":
        hand = triplets((19, 20, 21, 23, 25, 32))
    elif family == "chuuren":
        k = rng.choice((9, 18))
        hand = [k] * 2 + list(range(k, k + 9)) + [k + 8] * 2 + [k + rng.randint(1, 7)]
    else:
        raise ValueError(family)
    draw = hand[-1] if ron and family == "suuankou" else rng.choice(hand)
    return hand, draw


def position(rng, hand, draw, ron, *, turn=None, declared=False):
    """Create a public prefix by replaying visible draws, discards and a legal win offer.

    Hidden tiles are never inputs to the encoder. Skip the wait tiles when
    selecting the player's discards, avoiding self-induced furiten. The
    visible hand and the river must fit inside the 108-tile sanma set.
    """
    assert len(hand) == 14 and draw in hand and all(n <= AVAIL[t] for t, n in Counter(hand).items())
    start = hand.copy()
    start.remove(draw)
    remaining = Counter(AVAIL)
    remaining.subtract(hand)
    pool = list(remaining.elements())
    rng.shuffle(pool)
    marker = pool.pop()
    oya, seat = rng.randrange(3), rng.randrange(3)
    actor = (seat + rng.choice((1, 2))) % 3 if ron else seat
    if turn is None:
        turn = rng.randint(1, 15)
    assert 0 <= turn <= 15
    stop = turn * 3 + (actor - oya) % 3
    if declared:
        assert stop >= (seat - oya) % 3 + 1 and turn >= 1
    scores = rng.sample(range(20, 800), 2)
    while sum(scores) >= 1030:
        scores = rng.sample(range(20, 800), 2)
    scores = [100 * x for x in scores + [1050 - sum(scores)]]
    wind = rng.choice(("E", "S"))
    initial = [["?"] * 13 for _ in range(3)]
    initial[seat] = [TILES[t] for t in sorted(start)]
    events = [
        {
            "type": "start_kyoku",
            "bakaze": wind,
            "kyoku": oya + 1,
            "oya": oya,
            "honba": rng.randrange(4),
            "kyotaku": 0,
            "scores": scores,
            "tehais": initial,
            "dora_marker": TILES[marker],
        }
    ]
    # Compute all waits (including alternate waits for nine gates).
    player = load_state(events, seat)
    waits = {i for i, w in enumerate(player.waits) if w}
    assert draw in waits
    decl = False
    for j in range(stop + 1):
        who = (oya + j) % 3
        if j == stop:
            k = draw
        else:
            try:
                index = next(i for i, t in enumerate(pool) if t not in waits)
            except StopIteration:
                return None
            k = pool.pop(index)
        events.append({"type": "tsumo", "actor": who, "pai": TILES[k] if who == seat else "?"})
        if j == stop and not ron:
            break
        announce = who == seat and declared and not decl
        if announce:
            events.append({"type": "reach", "actor": who})
        events.append({"type": "dahai", "actor": who, "pai": TILES[k], "tsumogiri": True})
        if announce:
            events.append({"type": "reach_accepted", "actor": who})
            decl = True
    assert decl == declared
    return seat, events


def observation(data, ron):
    seat, events = data
    x, m = load_state(events, seat).encode_obs(5, False)
    assert m[41] and bool(m[43]) == ron and bool(x[655, 0])
    assert int(x[:4].sum()) == 14 - int(ron)
    assert int(x[639].sum()) == int(ron)
    return x, m


def pilot(model, size):
    net = Engine(model, "rare", True)
    for i, family in enumerate(FAMILIES):
        for ron in (False, True):
            rng = random.Random(973111 + i * 200 + int(ron))
            count = Counter()
            min_gap = 1e8
            done = 0
            while done < size:
                hand, draw = sample(rng, family, ron)
                case = position(rng, hand, draw, ron)
                if not case:
                    continue
                x, m = observation(case, ron)
                q = net.session.run(None, {"obs": x[None], "mask": m[None]})[0][0]
                count[int(q.argmax())] += 1
                min_gap = min(min_gap, float(q[41] - np.max(np.delete(q, 41))))
                done += 1
            print(
                family, "ron" if ron else "tsumo", done, count[41], round(min_gap, 3), dict(count), flush=True
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--size", type=int, default=100)
    a = p.parse_args()
    pilot(a.model, a.size)
