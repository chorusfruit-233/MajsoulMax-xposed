"""Exercise both the Watch gate and the ONNX exports."""

import argparse
import json
from pathlib import Path

from check_tempo import validate
from watch import select_epoch
from watch_net import WatchNet, init

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("holdout", type=Path)
    a = p.parse_args()
    checks = validate(a.root, a.holdout, make_net=init, choose=select_epoch, cls=WatchNet, prefix="watch")
    print(json.dumps(checks, indent=2))
