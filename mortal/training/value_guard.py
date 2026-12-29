"""Lock a second test using the selected weights with stricter action conditions."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from evaluate_dama import evaluate
from evaluate_selfplay import BATCH, digest
from evaluate_value import policies
from strike import REFERENCE, START
from train import export_onnx
from train_strike import stats
from train_value import examples
from value_net import GuardedValueNet, ValueNet
from value_study import TEST_FIRST, TEST_SIZE


@torch.no_grad()
def export(root):
    torch.set_num_threads(1)
    models = policies(root)
    main = list(models)[-1]
    chk = models[main].with_suffix(".pt")
    name = main.replace("value", "guard")
    dest = chk.with_name(name + ".onnx")
    state = torch.load(chk, map_location="cpu", weights_only=True)
    parent = ValueNet().eval()
    parent.load_state_dict(state)
    model = GuardedValueNet().eval()
    model.load_state_dict(state)
    z, gap, _, diffs = examples(model, root, True)
    alt = (gap + model.bonus(z)[:, 0] > 0).numpy()
    assert np.all(~alt | ((gap + parent.bonus(z)[:, 0] > 0).numpy()))
    dev = stats(np.ones(len(z), bool), alt, diffs)
    export_onnx(model, dest)
    info = {"name": name, "checkpoint": main, "weights": digest(chk), "sha256": digest(dest), "dev": dev}
    (root / "run/guard.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


def guard_policies(root):
    models = policies(root)
    name, primary = models.popitem()
    info = json.loads((root / "run/guard.json").read_text())
    alt = name.replace("value", "guard")
    path = root / "run" / (alt + ".onnx")
    assert info["checkpoint"] == name and info["name"] == alt
    assert digest(primary.with_suffix(".pt")) == info["weights"] and digest(path) == info["sha256"]
    return {**models, alt: path}


def compare(root, workers):
    models = guard_policies(root)
    # The two frozen controls are identical, including seat/wall ordering.
    # Reuse complete controls after checking the primary evaluation manifest.
    primary = root / "final"
    meta = json.loads((primary / "manifest.json").read_text())
    assert meta["first"] == TEST_FIRST and meta["seeds"] == TEST_SIZE
    batches = root / "guarded/final/batches"
    batches.mkdir(parents=True, exist_ok=True)
    for k in (START, REFERENCE):
        assert meta["sha256"][k] == digest(models[k])
        for i in range(TEST_FIRST, TEST_FIRST + TEST_SIZE, BATCH):
            stem = f"{k}-{i}"
            for ext in (".csv", ".json"):
                shutil.copyfile(primary / "batches" / (stem + ext), batches / (stem + ext))
            src = primary / "records" / stem
            assert (src / "complete").exists()
            dst = batches.parent / "records" / stem
            dst.parent.mkdir(exist_ok=True)
            if not dst.exists():
                dst.symlink_to(src, target_is_directory=True)
    evaluate(root / "guarded", models, TEST_FIRST, TEST_SIZE, workers)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("job", choices=["export", "compare"])
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.job == "export":
        export(args.root.resolve())
    else:
        compare(args.root.resolve(), args.workers)
