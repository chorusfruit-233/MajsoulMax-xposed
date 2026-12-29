"""Gated rollouts for sanma decisions after an opponent's accepted riichi."""

from evaluate_joint import BASE
from evaluate_selfplay import ORIGINAL_SHA, digest
from league import BLOCK, GROUP, ORIGINAL, TRAINER, rollout

TRAIN_FIRST = 1100000
SCREEN_FIRST, SCREEN_SIZE = 1200000, 96
TEST_FIRST, TEST_SIZE = 1300000, 1024
SNAPSHOTS = (4, 8, 12)
UPDATES = SNAPSHOTS[-1]
START = "attack08"
PT_SHA = "41c2b6ebe8b2be4c51a02c8b48723ee5656449f41bbbbb6a37f22bf9108f9f4c"
FIXED = {
    START: "add3d1f235d3694d075f671553c54929231db72a1e5153028a472aac5e6013b0",
    "attack12": "3e6704b8291ce76ca455dbfacc95faf93699cf987b1697971e7dfc8724f5d3d1",
    "round04": "10d67677b2ca4538add82ecd8d2034965f27d53733c1023f265505e0013e7ba0",
}


def check_pool(pool):
    if digest(BASE) != ORIGINAL_SHA or digest(pool / (START + ".pt")) != PT_SHA:
        raise ValueError("Unexpected starting weights")
    for name, sha in FIXED.items():
        if digest(pool / (name + ".onnx")) != sha:
            raise ValueError("Changed opponent")


def eligible(obs, mask):
    return bool(
        (obs[625, 0] or obs[626, 0])
        and not (obs[637, 0] or obs[638, 0] or obs[646, 0] or mask[41])
        and mask.sum() >= 2
    )


def jobs(root, i):
    if not 0 <= i < UPDATES:
        raise ValueError("Outside training range")
    folder = root / "run"
    pool = {k: root / "pool" / (k + ".onnx") for k in FIXED}
    pool[ORIGINAL] = BASE
    pool.update({f"push{j:02}": folder / f"push{j:02}.onnx" for j in SNAPSHOTS if j <= i})
    old = list(FIXED)[i % 3]
    recent = f"push{i // 4 * 4:02}" if i >= 4 and i % 2 == 0 else list(FIXED)[(i + 1) % 3]
    tables = [
        (TRAINER, ORIGINAL, ORIGINAL),
        (TRAINER, TRAINER, recent),
        (TRAINER, ORIGINAL, old),
        (TRAINER, TRAINER, ORIGINAL),
    ]
    model = pool[START] if i == 0 else folder / f"push{i:02}.onnx"
    temp = 1.00 if i < 8 else 0.78
    return [
        (model, pool, roles, TRAIN_FIRST + i * BLOCK + j * GROUP, temp, folder / f"part{j}.npz")
        for j, roles in enumerate(tables)
    ]


def collect(job):
    return rollout(job, TRAIN_FIRST, TRAIN_FIRST + UPDATES * BLOCK, attack=True, select=eligible)
