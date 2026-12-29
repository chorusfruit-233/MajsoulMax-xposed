"""Disjoint sanma attack experiment, including fixed evaluation seeds."""

from evaluate_joint import BASE
from evaluate_selfplay import ORIGINAL_SHA, digest
from league import BLOCK, GROUP, ORIGINAL, TRAINER, rollout

TRAIN_FIRST = 700000
SCREEN_FIRST, SCREEN_SIZE = 800000, 96
FINAL_FIRST, FINAL_SIZE = 900000, 512
SNAPSHOTS = (4, 8, 12)
UPDATES = SNAPSHOTS[-1]
START = "round04"
PT_SHA = "47bc692a69640f4a8c90d48dbaffbb5c8f3df5bfecfd4c6ff1f2c414f0114c89"
FIXED = {
    "round04": "10d67677b2ca4538add82ecd8d2034965f27d53733c1023f265505e0013e7ba0",
    "round16": "d501656b33fde34690b8a33e39afa17c3a3836766e78d7166ca93697c42e890e",
    "step24": "7a9fa51b834a15431cc123e8f174b68121e60c31ab94d11681d58fb8037bcde0",
}


def check_pool(pool):
    if digest(BASE) != ORIGINAL_SHA or digest(pool / (START + ".pt")) != PT_SHA:
        raise ValueError("Unexpected initial weights")
    for name, sha in FIXED.items():
        if digest(pool / (name + ".onnx")) != sha:
            raise ValueError("Changed opponent")


def lineup(i):
    if not 0 <= i < UPDATES:
        raise ValueError("Outside the training schedule")
    older = list(FIXED)[i % 3]
    recent = f"attack{i // 4 * 4:02}" if i >= 4 and i % 2 == 0 else list(FIXED)[(i + 1) % 3]
    return [
        (TRAINER, ORIGINAL, ORIGINAL),
        (TRAINER, TRAINER, recent),
        (TRAINER, ORIGINAL, older),
        (TRAINER, TRAINER, ORIGINAL),
    ]


def jobs(root, i):
    folder = root / "run"
    pool = {name: root / "pool" / (name + ".onnx") for name in FIXED}
    pool[ORIGINAL] = BASE
    pool.update({f"attack{j:02}": folder / f"attack{j:02}.onnx" for j in SNAPSHOTS if j <= i})
    current = pool[START] if i == 0 else folder / f"attack{i:02}.onnx"
    temp = 0.70 if i < 8 else 0.58
    return [
        (current, pool, r, TRAIN_FIRST + i * BLOCK + j * GROUP, temp, folder / f"part{j}.npz")
        for j, r in enumerate(lineup(i))
    ]


def collect(job):
    return rollout(job, TRAIN_FIRST, TRAIN_FIRST + UPDATES * BLOCK, attack=True)
