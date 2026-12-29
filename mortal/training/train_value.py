"""Train the return of riichi versus dama on identical discards and unseen futures."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from evaluate_selfplay import ORIGINAL_SHA, digest
from strike import FIXED, SNAPSHOTS, SOURCE, STOP
from strike_rollout import SCENARIOS, check
from train import export_onnx
from train_strike import inputs, stats, targets
from value_cases import DEV_FIRST, DEV_SIZE
from value_net import init
from value_study import select_epoch

SEED, BATCH, SCALE = 301228, 64, 26.0


def paired(rows, hands, matches):
    goal, diffs = targets(rows, hands, matches)
    seats = np.array([d["seat"] for d in rows])
    end = np.take_along_axis(matches[:, :, :3], seats[:, None, None], axis=2)[:, :, 0]
    diffs["final"] = end[:, 1] - end[:, 0]
    # All simulator outputs are ordered parent, alternative. Reverse the
    # targets for parent riichis so every label means riichi minus dama.
    sign = torch.tensor([1.0 if d["hi"] == 37 else -1.0 for d in rows])
    pts = torch.tensor(diffs["final"] / 10000, dtype=torch.float32)
    return sign[:, None] * torch.cat([goal, pts[:, None]], 1), diffs


def examples(net, folder, dev):
    data, ids, hands, matches = check(folder)
    first, end = (DEV_FIRST, DEV_FIRST + DEV_SIZE) if dev else (SOURCE, STOP)
    assert all(first <= d["seed"] < end for d in data)
    selected = np.array([37 in (data[i]["lo"], data[i]["hi"]) for i in ids])
    idx = ids[selected]
    z, _, hi, gap = [a[idx] for a in inputs(net, folder, data)]
    rows = [data[i] for i in idx]
    assert all(r["after"] == r["quiet"] and {r["lo"], r["hi"]} == {37, r["after"]} for r in rows)
    if dev:
        assert (hi == 37).all()
    goal, diffs = paired(rows, hands[selected], matches[selected])
    return z, gap, goal, diffs


def run(root):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    net = init(root / "pool")
    out = root / "run"
    out.mkdir(exist_ok=True, parents=True)
    z, gap, goal, diffs = examples(net, root / "trainset", False)
    dz, dgap, _, dev_diffs = examples(net, root, True)
    original = {k: v.clone() for k, v in net.base.state_dict().items()}
    net.mu.copy_(z.mean(0))
    net.sd.copy_(z.std(0).clamp_min(0.07))
    net.scale.fill_(SCALE)
    optimizer = torch.optim.AdamW(net.head.parameters(), lr=0.005, weight_decay=0.08)
    # One terminal placement per fork is noisier than 16 paired hand scores.
    weights = torch.tensor([0.85, 1.25, 1.15, 0.5, 1.0, 1.0, 0.7, 0.20])
    sample = 1 + 0.25 * z[:, 0] + 0.40 * z[:, 3]
    sample = sample / sample.mean()
    files = ("cases.npy", "cases.json.gz", "historical.npy", "branches.npz", "matches.npz")
    log = {
        "seed": SEED,
        "batch": BATCH,
        "scale": SCALE,
        "split": DEV_FIRST,
        "scenarios": SCENARIOS,
        "positions": len(z),
        "dev_positions": len(dz),
        "fixed": {**FIXED, "baseline": ORIGINAL_SHA},
        "inputs": {prefix + k: digest(root / (prefix + k)) for prefix in ("", "trainset/") for k in files},
        "head_parameters": sum(p.numel() for p in net.head.parameters()),
        "mean_targets": goal.mean(0).tolist(),
        "history": [],
    }
    for step in range(1, SNAPSHOTS[-1] + 1):
        lr = (0.005, 0.0025, 0.00125)[(step - 1) // 4]
        optimizer.param_groups[0]["lr"] = lr
        for ix in torch.randperm(len(z)).split(BATCH):
            pred = net.predict(z[ix])
            loss = (((pred - goal[ix]).square() + 0.40 * pred.square()) * weights * sample[ix, None]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.head.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():

            def metrics(inputs, margin, delta):
                # A tie is always won by a lower-indexed discard over riichi.
                changed = ((margin + net.bonus(inputs)[:, 0] > 0) & (inputs[:, 3] > 0)).numpy()
                return stats(np.ones(len(inputs), dtype=bool), changed, delta)

            row = {
                "step": step,
                "lr": lr,
                "loss": float((net.predict(z) - goal).square().mean()),
                "train": metrics(z, gap, diffs),
                "dev": metrics(dz, dgap, dev_diffs),
            }
        if step in SNAPSHOTS:
            path = out / f"value{step:02}.onnx"
            with torch.random.fork_rng(devices=[]):
                export_onnx(net, path)
            torch.save(net.state_dict(), path.with_suffix(".pt"))
            row["sha256"] = digest(path)
        log["history"].append(row)
        print("step", step, "dev", row["dev"], flush=True)
    assert all(torch.equal(net.base.state_dict()[k], v) for k, v in original.items())
    log["selected"] = f"value{select_epoch(log['history']):02}"
    torch.save(
        {"model": net.state_dict(), "optimizer": optimizer.state_dict(), "rng": torch.get_rng_state()},
        out / "current.pt",
    )
    tmp = out / "train.tmp"
    tmp.write_text(json.dumps(log, indent=2) + "\n")
    tmp.replace(out / "train.json")
    print("selected", log["selected"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root.resolve())
