"""Check that both variants can only change an eligible dama to riichi."""

import argparse
import json
from pathlib import Path

from check_strike import validate
from value_guard import guard_policies
from value_net import GuardedValueNet, ValueNet, init
from value_study import select_epoch


def check(root, path):
    guard_policies(root)
    info = json.loads((root / "run/guard.json").read_text())
    extra = (info["name"], GuardedValueNet, info["checkpoint"], info["sha256"])
    results = validate(
        root,
        path,
        make_net=init,
        choose=select_epoch,
        cls=ValueNet,
        prefix="value",
        supplemental=extra,
        only_promote=True,
    )
    assert results[info["name"]]["all"]["changes"] <= results[info["checkpoint"]]["all"]["changes"]
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("holdout", type=Path)
    args = p.parse_args()
    print(json.dumps(check(args.root, args.holdout), indent=2))
