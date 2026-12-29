"""Choose one other discard per public one-shanten position, before reading outcomes."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from dataset import CHANNELS
from shape_cases import SOURCES
from south_cases import MAP, select
from strike import check_pool

MAX_GAP = 3.0
SPLIT = SOURCES[-1]


def route(x, mask, y, kan=False):
    """Use the same integer bins and tie breaks as ShapeNet, including red fives."""

    def r(i):
        return x[CHANNELS.index(i)].astype(np.int32)

    if kan or mask[37:].any() or mask[:37].sum() < 2 or not r(631)[0] or r(637)[0] or r(646)[0] or r(629)[0]:
        return None
    a, b = bool(r(625)[0]), bool(r(626)[0])
    if a and b or (r(23)[28] and r(13)[0]) or r(520)[0] < 64 or r(571).any() or r(591).any():
        return None
    old = int(y.argmax())
    t = MAP[old]
    keep, ready = r(643) > 0, r(644) > 0
    if ready[t]:
        return None
    live = np.rint(x[-2].astype(float) / 3).astype(np.int32)
    ten, p, ev = r(729), r(746), r(763)
    dt, dp, de = ten - ten[t], p - p[t], ev - ev[t]
    speed = (dp >= 3) & (de >= -24) & (dt >= -8)
    earlier = (dt >= 10) & (dp >= 0) & (de >= -10)
    value = (de >= 16) & (dp >= -1) & (dt >= -8) & (live >= live[t] - 2)
    good = (keep | ready) & (live > 0) & (~ready | (r(645) > 0))
    if a or b:
        good &= r(532 if a else 539) > 0
    options = mask[:37] & (good & (speed | earlier | value))[MAP] & (y[:37] >= y[old] - MAX_GAP)
    if not options.any():
        return None
    alt = int(np.where(options, (8 * p + ev + ten + live)[MAP], -1).argmax())
    u = MAP[alt]
    plan = "reach_tenpai" if ready[u] else "speed" if speed[u] else "earlier" if earlier[u] else "value"
    return {
        "lo": old,
        "hi": alt,
        "plan": plan,
        "threat": a or b,
        "leader": bool(r(13)[0]),
        "south": bool(r(23)[28]),
        "copies": [int(live[t]), int(live[u])],
        "ten": [int(ten[t]), int(ten[u])],
        "prob": [int(p[t]), int(p[u])],
        "ev": [int(ev[t]), int(ev[u])],
        "margin": float(y[alt] - y[old]),
        "recover": bool(not keep[t]),
        "river": bool((a or b) and r(532 if a else 539)[u]),
    }


def assemble(root):
    check_pool(root / "pool")
    rows, obs, records = [], [], []
    for first in SOURCES:
        for seed in range(first, first + 1024, 8):
            with np.load(root / "store" / f"{seed}.npz", allow_pickle=False) as data:
                meta = json.loads(data["rows"].tobytes())
                for d, x, y, end in zip(meta, data["x"], data["y"], data["history"], strict=True):
                    plan = route(x, y > -1e8, y)
                    if not plan:
                        continue
                    assert d["old"] == plan["lo"] and (not plan["threat"] or plan["river"])
                    d.update(plan)
                    rows.append(d)
                    obs.append(x.copy())
                    records.append(end.copy())
        print(first, len(rows), len(select(rows)), flush=True)
    np.save(root / "cases.npy", np.stack(obs))
    np.save(root / "historical.npy", np.stack(records))
    (root / "cases.json.gz").write_bytes(
        gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), compresslevel=4, mtime=0)
    )
    ids = select(rows)
    for train in (True, False):
        group = [rows[i] for i in ids if (rows[i]["seed"] < SPLIT) == train]
        print(
            "train" if train else "dev",
            len(group),
            Counter(d["plan"] for d in group),
            "threat",
            sum(d["threat"] for d in group),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    assemble(p.parse_args().root.resolve())
