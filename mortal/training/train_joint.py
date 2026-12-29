"""Train all sanma actions from random initialization on the corrected joint shards."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from train import Policy, export_onnx, rows

SEED = 6155
TRAIN = range(3, 60)
BATCH = 1024
RATES = (0.003, 0.003, 0.003, 0.00075, 0.00075, 0.0009, 0.0009, 0.0009, 0.000225, 0.000225)


def check_shard(batch):
    mask = batch[:, 1:45].bool()
    labels = batch[:, 0].long()
    win = mask[:, 41]
    if not win.any() or win.all() or not mask[win, 43].any() or mask[win, 43].all():
        raise ValueError("Use --joint shards with ordinary, ron and tsumo examples")
    if (mask.sum(1) < 2).any() or not mask.gather(1, labels[:, None]).all():
        raise ValueError("Forced or illegal target in training data")


@torch.no_grad()
def prepare_group(policy, data, group):
    raw = rows(data, group)
    check_shard(raw)
    prepared = None
    for start in range(0, len(raw), BATCH):
        block = raw[start : start + BATCH]
        x = block[:, 45:].reshape(len(block), -1, 34).float().div_(255)
        inputs = (*policy.prepare_tiles(x), block[:, 1:45].bool(), block[:, 0].long())
        if prepared is None:
            prepared = tuple(t.new_empty((len(raw), *t.shape[1:])) for t in inputs)
        for dest, src in zip(prepared, inputs, strict=True):
            dest[start : start + len(block)] = src
    return prepared


def update_stats(totals, mask, y, pred):
    win = mask[:, 41]
    for name, subset in (("ordinary", ~win), ("ron", win & mask[:, 43]), ("tsumo", win & ~mask[:, 43])):
        record = totals.setdefault(name, {"choices": 0, "matched": 0, "declines": 0, "predicted_declines": 0})
        record["choices"] += int(subset.sum())
        record["matched"] += int(((pred == y) & subset).sum())
        if name != "ordinary":
            record["declines"] += int((subset & (y != 41)).sum())
            record["predicted_declines"] += int((subset & (pred != 41)).sum())


def run(args):
    bundled = Path(__file__).resolve().parents[1]
    if args.out.suffix != ".onnx" or args.out.resolve() in (
        bundled / "sanma.onnx",
        bundled / "training/reference/sanma.onnx",
        bundled / "training/reference/sanma-win.onnx",
    ):
        raise ValueError("Choose a separate ONNX file to preserve the app and reference policies")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(1 if args.stream else args.threads)
    policy = Policy().train()
    initial = {k: v.detach().clone() for k, v in policy.named_parameters()}
    report = {
        "seed": SEED,
        "initialization": "random",
        "trainable_parameters": sum(t.numel() for t in initial.values()),
        "epochs": [],
    }
    print(json.dumps(report), flush=True)
    cache = {}
    groups = [tuple(TRAIN[i : i + 4]) for i in range(0, len(TRAIN), 4)]
    for epoch, lr in enumerate(RATES, 1):
        # Match the two five-epoch AdamW schedules used for the shipped
        # policy. Only optimizer moments reset. No weights are imported.
        if epoch in (1, 6):
            optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.003)
        optimizer.param_groups[0]["lr"] = lr
        if epoch == 2:
            torch.set_num_threads(args.threads)
        stats = {}
        loss_sum = count = 0
        start = time.monotonic()
        order = range(len(groups)) if epoch == 1 else torch.randperm(len(groups)).tolist()
        for j in order:
            group = groups[j]
            if args.stream and epoch == 1:
                for i in group:
                    while not (args.data / f"{i}.bin").is_file():
                        time.sleep(2)
            inputs = cache.get(j)
            if inputs is None:
                inputs = prepare_group(policy, args.data, group)
                if args.cache_inputs:
                    cache[j] = inputs
            for idx in torch.randperm(len(inputs[0])).split(BATCH):
                features, calls, mask, y = (v.index_select(0, idx) for v in inputs)
                logits = policy.score_tiles(features, calls, mask)
                loss = F.cross_entropy(logits, y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 2, error_if_nonfinite=True)
                optimizer.step()
                loss_sum += loss.item() * len(idx)
                count += len(idx)
                update_stats(stats, mask, y, logits.detach().argmax(1))
            if epoch == 1:
                print("first pass", group[-1], count, round(time.monotonic() - start, 2), flush=True)
            del inputs
        record = {"epoch": epoch, "lr": lr, "examples": count, "loss": loss_sum / count, "groups": stats}
        report["epochs"].append(record)
        print(json.dumps(record), "seconds", round(time.monotonic() - start, 2), flush=True)
        args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        torch.save(policy.state_dict(), args.out.with_suffix(".pt"))
    cache.clear()
    movement = {name: float((p.detach() - initial[name]).norm()) for name, p in policy.named_parameters()}
    if not all(v > 0 for v in movement.values()):
        raise ValueError("An entire parameter tensor was unchanged")
    report["parameter_l2_changes"] = movement
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    export_onnx(policy, args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--stream", action="store_true", help="Start during dataset.py, with one first-pass thread"
    )
    parser.add_argument(
        "--cache-inputs", action="store_true", help="Cache constant inputs in RAM (about 10 GB)"
    )
    run(parser.parse_args())
