"""Mixed-opponent PPO continuation of the selected self-play checkpoint."""

import argparse
import copy
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import league
import numpy as np
import onnxruntime as ort
import torch
from evaluate_joint import BASE
from evaluate_selfplay import ORIGINAL_SHA, digest
from league import BLOCK, FROZEN, START, UPDATES
from train import Export, Policy, export_onnx, warm_start
from train_selfplay import BATCH, PASSES, PlayerNet, step

SEED = 271220
EXPECTED = dict(
    zip(
        FROZEN,
        (
            "242126858aa83797a8b2aac3800dddd67e2a2ef783df32da6799769f58492661",
            "37d7fadb022eb850224851cfffc53b27083db00c30dfa4c02f259946845feb7a",
            "1826517f830e3aa6ec7d62d1d413d631d46a79da31fd6fe42e26724aa71f81a0",
            "7a9fa51b834a15431cc123e8f174b68121e60c31ab94d11681d58fb8037bcde0",
            "a701f3e13fbcd566bd1a5b972f8354f2ae2e9d77aa8ee735928bb0851a576a59",
        ),
        strict=True,
    )
)


def init(pool):
    if digest(BASE) != ORIGINAL_SHA or any(digest(pool / (k + ".onnx")) != v for k, v in EXPECTED.items()):
        raise ValueError("Opponent pool mismatch")
    net = PlayerNet().eval()
    net.load_state_dict(torch.load(pool / (START + ".pt"), map_location="cpu", weights_only=True))
    verify_initial(net, pool / (START + ".onnx"))
    return net


def verify_initial(net, path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        for i in range(16):
            obs = torch.rand(1, 780, 34)
            mask = torch.rand(1, 44) > 0.4
            mask[0, 41] = bool(i % 2)
            ref = session.run(None, {"obs": obs.numpy(), "mask": mask.numpy()})[0]
            np.testing.assert_allclose(Export(net)(obs, mask).numpy(), ref, atol=1e-4, rtol=1e-4)


def schedule(i):
    if not 0 <= i < UPDATES:
        raise ValueError("Invalid update")
    return (1.0, 0.42) if i < 8 else ((0.65, 0.24) if i < 12 else (0.4, 0.10))


def run(root, *, attack_mode=False):
    if attack_mode:
        import attack as task_spec
        from train_attack import init as initialize
        from train_attack import schedule as rates

        seed, fixed, prefix = 271221, task_spec.FIXED, "attack"
        fast = ("residual", "attack")
    else:
        task_spec, initialize, rates = league, init, schedule
        seed, fixed, prefix = SEED, EXPECTED, "round"
        fast = ("residual",)
    out = root / "run"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    net = initialize(root / "pool")
    anchor = copy.deepcopy(net).requires_grad_(False)
    teacher = Policy().eval()
    warm_start(teacher, BASE)
    teacher.requires_grad_(False)
    opt = torch.optim.AdamW(
        [
            {"params": [p for k, p in net.named_parameters() if k not in fast]},
            {"params": [getattr(net, k) for k in fast]},
        ],
        weight_decay=0.0,
    )
    history = []
    summary = {
        "first": task_spec.TRAIN_FIRST,
        "seed": seed,
        "passes": PASSES,
        "batch": BATCH,
        "start_sha256": fixed[task_spec.START],
        "fixed": {**fixed, "baseline": ORIGINAL_SHA},
        "history": history,
    }
    current = out / "current.pt"
    if current.is_file():
        state = torch.load(current, map_location="cpu", weights_only=True)
        prev = state["summary"]
        if summary["fixed"] != prev["fixed"] or summary["seed"] != prev["seed"]:
            raise ValueError("Choose a new output root")
        history.extend(prev["history"])
        if digest(out / f"{prefix}{len(history):02}.onnx") != history[-1]["sha256"]:
            raise ValueError("Incomplete checkpoint")
        net.load_state_dict(state["state"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
    with ProcessPoolExecutor(4) as pool:
        for i in range(len(history), task_spec.UPDATES):
            ts = time.time()
            rate, pon_rate = rates(i)
            opt.param_groups[0]["lr"] = (0.00024 if attack_mode else 0.00019) * rate
            opt.param_groups[1]["lr"] = (0.019 if attack_mode else 0.030) * rate
            task = task_spec.jobs(root, i)
            counters = list(pool.map(task_spec.collect, task))
            total = Counter()
            for part in counters:
                total.update(part)
            if total["games"] != BLOCK or total["learner_seats"] != 96:
                raise ValueError("Missing learner trajectories")
            print("rollout", i + 1, total["actions"], round(time.time() - ts, 2), flush=True)
            files = [j[-1] for j in task]
            metrics = step(
                net, anchor, opt, files, teacher=teacher, pon_rate=pon_rate, attack_mode=attack_mode
            )
            output = out / f"{prefix}{i + 1:02}.onnx"
            with torch.random.fork_rng(devices=[]):
                export_onnx(net, output)
            entry = {
                "step": i + 1,
                "first": task[0][3],
                "temperature": task[0][4],
                "rate": rate,
                ("guide_scale" if attack_mode else "pon_rate"): pon_rate,
                "lineups": [j[2] for j in task],
                "batches": counters,
                **total,
                **metrics,
                "sha256": digest(output),
            }
            history.append(entry)
            summary["weight_changes"] = {
                k: float((v.detach() - anchor.state_dict()[k]).norm()) for k, v in net.named_parameters()
            }
            if i + 1 in task_spec.SNAPSHOTS:
                torch.save(net.state_dict(), output.with_suffix(".pt"))
            torch.save(
                {
                    "state": net.state_dict(),
                    "optimizer": opt.state_dict(),
                    "rng": torch.get_rng_state(),
                    "summary": summary,
                },
                out / "next.pt",
            )
            (out / "next.pt").replace(current)
            (out / "train.json").write_text(json.dumps(summary, indent=2) + "\n")
            for f in files:
                f.unlink()
            print(
                "update",
                i + 1,
                "seconds",
                round(time.time() - ts, 1),
                "pon/100",
                round(100 * total["pon"] / total["seat_hands"], 1),
                "riichi/100",
                round(100 * total["reach"] / total["seat_hands"], 1),
                "kl",
                round(metrics["update_kl"], 5),
                "pon bias",
                round(metrics["residual"][11], 3),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root.resolve())
