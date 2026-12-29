"""Focused continuation of the sanma riichi policy on fresh walls."""

from evaluate_joint import BASE
from evaluate_selfplay import ORIGINAL_SHA, digest
from league import BLOCK, GROUP, ORIGINAL, TRAINER, rollout
from pressure import FIXED as EARLIER
from pressure import eligible as under_pressure

TRAIN_FIRST = 1400000
SCREEN_FIRST, SCREEN_SIZE = 1500000, 128
TEST_FIRST, TEST_SIZE = 1600000, 1024
SNAPSHOTS = (4, 8, 12)
UPDATES = SNAPSHOTS[-1]
REFERENCE, START = "attack08", "push08"
PT_SHA = "cfc424c8b732804bf64f8745787904d6adc88cbf96b9f4c8713097da32529793"
FIXED = {
    START: "72ae8b7ffed4c2ad68ce9e26ed784a392733c8c3565738d82f0e4ce127820e24",
    REFERENCE: EARLIER[REFERENCE],
    "round04": EARLIER["round04"],
}
VALUE = 8000
WIDE = 5


def check_pool(pool):
    if digest(BASE) != ORIGINAL_SHA or digest(pool / (START + ".pt")) != PT_SHA:
        raise ValueError("Unexpected starting weights")
    for name, sha in FIXED.items():
        if digest(pool / (name + ".onnx")) != sha:
            raise ValueError("Changed opponent")


def eligible(obs, mask):
    # Only a discard or a chase, facing exactly one accepted riichi.
    return bool(
        under_pressure(obs, mask)
        and not (obs[625, 0] and obs[626, 0])
        and (obs[630, 0] or obs[631, 0])
        and mask[:37].any()
        and not mask[38:].any()
    )


def jobs(root, i):
    if not 0 <= i < UPDATES:
        raise ValueError("Outside training range")
    folder = root / "run"
    pool = {k: root / "pool" / (k + ".onnx") for k in FIXED}
    pool[ORIGINAL] = BASE
    pool.update({f"mix{j:02}": folder / f"mix{j:02}.onnx" for j in SNAPSHOTS if j <= i})
    old = list(FIXED)[i % 3]
    recent = f"mix{i // 4 * 4:02}" if i >= 4 and i % 2 == 0 else list(FIXED)[(i + 1) % 3]
    tables = [
        (TRAINER, ORIGINAL, ORIGINAL),
        (TRAINER, TRAINER, recent),
        (TRAINER, ORIGINAL, old),
        (TRAINER, TRAINER, ORIGINAL),
    ]
    model = pool[START] if i == 0 else folder / f"mix{i:02}.onnx"
    temp = 0.94 if i < 8 else 0.74
    return [
        (model, pool, roles, TRAIN_FIRST + i * BLOCK + j * GROUP, temp, folder / f"part{j}.npz")
        for j, roles in enumerate(tables)
    ]


def collect(job):
    return rollout(job, TRAIN_FIRST, TRAIN_FIRST + UPDATES * BLOCK, attack=True, select=eligible)
