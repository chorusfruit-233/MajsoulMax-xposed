"""Validate self-play snapshots and compare deterministic play on corrected held-out games."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from evaluate_joint import BASE
from evaluate_selfplay import CHECKPOINTS
from holdout_joint import measures
from train import C, Export, Policy, rows, warm_start
from train_selfplay import init


@torch.no_grad()
def validate(root, data, *, league=False, attack=False):
    torch.set_num_threads(1)
    torch.manual_seed(21017)
    if attack:
        from attack import SNAPSHOTS
        from train_attack import init as attack_init

        net = attack_init(root / "pool")
        start, prefix, folder, indices = "previous", "attack", root / "run", SNAPSHOTS
    elif league:
        from league import SNAPSHOTS
        from train_league import init as league_init

        net = league_init(root / "pool")
        start, prefix, folder, indices = "previous", "round", root / "run", SNAPSHOTS
    else:
        net = init(root / "joint.onnx")
        start, prefix, folder, indices = "joint", "step", root / "ppo", CHECKPOINTS
    record = json.loads((folder / "train.json").read_text())
    classic = Policy().eval()
    warm_start(classic, BASE)
    holdout = rows(data, range(3))
    labels = holdout[:, 0].long()
    legal = holdout[:, 1:45].bool()
    if len(labels) != 47128 or int(legal[:, 41].sum()) != 1151:
        raise ValueError("Expected the corrected held-out split")
    results = {}
    starting_choices = None
    for name in ["baseline", start, *[f"{prefix}{step:02}" for step in indices]]:
        model, checks = classic, {}
        if name == start:
            model = net
        elif name != "baseline":
            step = int(name.removeprefix(prefix))
            path = folder / (name + ".onnx")
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["history"][step - 1]["sha256"]:
                raise ValueError("Checkpoint has changed")
            model = type(net)()
            model.load_state_dict(torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True))
            model.eval()
            delta = {k: float((v - net.state_dict()[k]).norm()) for k, v in model.named_parameters()}
            if min(delta.values()) <= 0:
                raise ValueError("A parameter group was untouched")
            onnx.checker.check_model(str(path))
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            for i in range(96):
                obs = torch.rand(1, 780, 34)
                mask = torch.rand(1, 44) > 0.6
                mask[0, 41] = i % 3 != 0
                mask[0, 43] = i % 3 == 1
                mask[0, 9] = True
                y = sess.run(None, {"obs": obs.numpy(), "mask": mask.numpy()})[0]
                ref = Export(model)(obs, mask).numpy()
                np.testing.assert_allclose(y, ref, atol=1e-4, rtol=1e-4)
                assert y.argmax() == ref.argmax() and mask[0, y.argmax()]
            checks = {"ort_tests": 96, "parameter_l2_changes": delta}
        pred = torch.cat(
            [
                model(b[:, 45:].reshape(len(b), -1, 34).float() / 255, b[:, 1:45].bool()).argmax(1)
                for b in holdout.split(1024)
            ]
        )
        if name == "baseline":
            pred[legal[:, 41]] = 41
        if name == start:
            starting_choices = pred
        table = measures(labels, legal, pred)
        if attack:
            reach = legal[:, 37] & ~legal[:, 41]
            yaku = holdout[:, 45:].reshape(len(labels), -1, 34)[:, C(645)].bool()
            options = reach & yaku.any(1)
            checks["reach"] = {
                "choices": int(reach.sum()),
                "human": int((reach & (labels == 37)).sum()),
                "model": int((reach & (pred == 37)).sum()),
                "dama_options": int(options.sum()),
                "human_over_dama": int((options & (labels == 37)).sum()),
                "reach_over_dama": int((options & (pred == 37)).sum()),
            }
        if starting_choices is not None:
            checks["different_actions"] = int((pred != starting_choices).sum())
            checks["changed_acceptance"] = int(
                (legal[:, 41] & ((pred == 41) != (starting_choices == 41))).sum()
            )
            if league or attack:
                pon = legal[:, 39] & ~legal[:, 41]
                checks["pon_to_other"] = int((pon & (starting_choices == 39) & (pred != 39)).sum())
                checks["other_to_pon"] = int((pon & (starting_choices != 39) & (pred == 39)).sum())
        results[name] = {**checks, **table}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("corrected_data", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--league", action="store_true")
    mode.add_argument("--attack", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(validate(args.root, args.corrected_data, league=args.league, attack=args.attack), indent=2)
    )
