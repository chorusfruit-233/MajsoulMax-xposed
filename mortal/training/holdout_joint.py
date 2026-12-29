"""Compare the three sanma policies on untouched games, separating decisions with a legal win."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from evaluate_joint import BASE, HEAD
from train import Export, Policy, rows, warm_start
from train_joint import check_shard
from train_wins import WinPolicy, make_head


def old_with_win_head(base):
    head = make_head()
    tensors = {
        v.name.removeprefix("policy.head."): torch.from_numpy(onnx.numpy_helper.to_array(v).copy())
        for v in onnx.load(HEAD).graph.initializer
        if v.name.startswith("policy.head.")
    }
    head.load_state_dict(tensors)
    model = WinPolicy(base, head).eval()
    session = ort.InferenceSession(str(HEAD), providers=["CPUExecutionProvider"])
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(6155)
        for i in range(16):
            obs = torch.rand(1, 780, 34)
            mask = torch.rand(1, 44) > 0.5
            mask[0, 41] = bool(i % 2)
            result = session.run(None, {"obs": obs.numpy(), "mask": mask.numpy()})[0]
            np.testing.assert_allclose(Export(model)(obs, mask).numpy(), result, rtol=1e-4, atol=1e-4)
    return model


def measures(y, mask, pred):
    if not mask.gather(1, pred[:, None]).all():
        raise ValueError("Illegal prediction")
    wins = mask[:, 41]
    choices = {
        "all": y >= 0,
        "ordinary": ~wins,
        "discard": ~wins & (y < 37),
        "riichi_offered": ~wins & mask[:, 37],
        "north_offered": ~wins & mask[:, 38],
        "pon_offered": ~wins & mask[:, 39],
        "kan_offered": ~wins & mask[:, 40],
        "call_or_pass": ~wins & mask[:, 43],
    }
    report = {
        name: {"choices": int(subset.sum()), "matches": int((subset & (y == pred)).sum())}
        for name, subset in choices.items()
    }
    pon = choices["pon_offered"]
    report["pon_offered"].update(
        human_pon=int((pon & (y == 39)).sum()),
        model_pon=int((pon & (pred == 39)).sum()),
        both_pon=int((pon & (y == 39) & (pred == 39)).sum()),
    )
    for name, subset in [("ron", wins & mask[:, 43]), ("tsumo", wins & ~mask[:, 43])]:
        report[name] = {
            "choices": int(subset.sum()),
            "human_declines": int((subset & (y != 41)).sum()),
            "model_declines": int((subset & (pred != 41)).sum()),
            "both_decline": int((subset & (y != 41) & (pred != 41)).sum()),
            "binary_matches": int((subset & ((y == 41) == (pred == 41))).sum()),
            "exact_action_matches": int((subset & (pred == y)).sum()),
        }
    return report


@torch.no_grad()
def evaluate(data, candidate):
    torch.set_num_threads(1)
    for path in (BASE, HEAD, candidate):
        onnx.checker.check_model(path)
    base, joint = Policy().eval(), Policy().eval()
    warm_start(base, BASE)
    warm_start(joint, candidate)
    models = {"baseline": base, "head": old_with_win_head(base), "joint": joint}
    holdout = rows(data, range(3))
    check_shard(holdout)
    y = holdout[:, 0].long()
    mask = holdout[:, 1:45].bool()
    outputs = {}
    report = {}
    for name, net in models.items():
        pred = torch.cat(
            [
                net(batch[:, 45:].reshape(len(batch), -1, 34).float() / 255, batch[:, 1:45].bool()).argmax(1)
                for batch in holdout.split(1024)
            ]
        )
        if name == "baseline":
            pred[mask[:, 41]] = 41
        report[name] = measures(y, mask, pred)
        outputs[name] = pred
    if not torch.equal(outputs["baseline"][~mask[:, 41]], outputs["head"][~mask[:, 41]]):
        raise ValueError("The reference policies disagree outside win offers")
    report["ordinary_changes"] = int(((outputs["joint"] != outputs["baseline"]) & ~mask[:, 41]).sum())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("joint", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.data, args.joint), indent=2))
