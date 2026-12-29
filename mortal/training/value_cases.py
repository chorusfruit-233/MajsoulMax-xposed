"""Mine additional watch04 dama decisions, then generate paired validation outcomes."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import strike_rollout
from dama_cases import load_state
from selfplay import pack
from south_cases import histories, read_game, select
from strike import START, check_pool
from tempo_cases import settlement

DEV_FIRST, DEV_SIZE = 2800000, 1024
DEV_OFFSET = 310000000


def collect(root, source):
    check_pool(root / "pool")
    games = json.loads(gzip.decompress((source / "decisions.json.gz").read_bytes()))
    assert [(g["seed"], g["seat"]) for g in games] == [
        (seed, s) for seed in range(DEV_FIRST, DEV_FIRST + DEV_SIZE) for s in range(3)
    ]
    rows = []
    x = []
    history = []
    for game in games:
        # Use only the parent trajectory and its public states, discarding
        # every field about the previous challenger's choices and outcomes.
        opportunities = [d for d in game["states"] if d["hi"] == 37]
        if not opportunities:
            continue
        k, seat = game["seed"], game["seat"]
        hands, end = histories(read_game(source / "records", k - k % 8, k, seat, START))
        for record in opportunities:
            d = {key: v for key, v in record.items() if key != "new"}
            assert d["old"] == d["lo"] == d["quiet"] == d["after"] and d["plan"] in ("declare", "chase")
            j = next(
                i
                for i, h in enumerate(hands)
                if "ESW".index(h[0]["bakaze"]) * 3 + h[0]["kyoku"] - 1 == d["round"]
                and h[0]["honba"] == d["honba"]
            )
            obs, mask = load_state(d["prefix"], seat).encode_obs(5, False)
            assert np.flatnonzero(mask).tolist() == d["mask"]
            rows.append(d)
            x.append(pack(obs))
            history.append([*settlement(hands[j], seat), *end, len(hands) - j])
    np.save(root / "cases.npy", np.stack(x))
    np.save(root / "historical.npy", np.asarray(history, np.int32))
    (root / "cases.json.gz").write_bytes(gzip.compress(json.dumps(rows).encode(), mtime=0))
    print("opportunities", len(rows), "hands", len(select(rows)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("job", choices=["collect", "branches", "matches"])
    p.add_argument("--source", type=Path)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.job == "collect":
        collect(args.root, args.source)
    else:
        strike_rollout.OFFSET = DEV_OFFSET
        strike_rollout.run(args.root, args.workers, args.job)
