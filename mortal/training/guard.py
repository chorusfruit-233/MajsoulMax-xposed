"""A frozen high-value riichi policy with a narrow wait continuation."""

from evaluate_joint import BASE
from evaluate_selfplay import ORIGINAL_SHA, digest

START, REFERENCE = "dama04", "attack08"
PT_SHA = "a796391aaa73ae46328ffe837f8632d42af85f1b33c6814cf4e1fe3c2fa494ed"
FIXED = {
    REFERENCE: "add3d1f235d3694d075f671553c54929231db72a1e5153028a472aac5e6013b0",
    START: "ad4c84d300bd035b6ebf64f6af9259f2f87796ca91b2c1fb1feba98e1aaf6e6c",
}
SOURCE, SPLIT, STOP = 1800000, 1800768, 1801024
TEST_FIRST, TEST_SIZE = 2000000, 1024
SNAPSHOTS = (4, 8, 12)


def check_pool(pool):
    if digest(BASE) != ORIGINAL_SHA or digest(pool / (START + ".pt")) != PT_SHA:
        raise ValueError("Unexpected starting weights")
    for name, sha in FIXED.items():
        if digest(pool / (name + ".onnx")) != sha:
            raise ValueError("Changed reference")


def signals(row, discard):
    """Classify the public discard using the exact v5 8-bit bins."""
    from attack_stats import tile_id
    from dataset import CHANNELS

    t = tile_id(discard)
    read = CHANNELS.index
    a = bool(row[read(625), 0])
    river = row[read(532 if a else 539)]
    mark = row[read(324 if a else 519)].max()
    last = max(row[read(517 if a else 322), t], row[read(129), t])
    copies = round(int(row[-2, t]) / 3)
    seen = round(int(row[read(609), t]) * 4 / 255)
    suited = 9 <= t < 27
    suji = suited and any(river[k] for k in (t - 3, t + 3) if k // 9 == t // 9)
    direct = bool(river[t])
    passed = bool(mark and last > mark)
    exposed = not (direct or passed)
    # Explicitly a descriptive risk proxy, not a claim of certain danger.
    risky = exposed and ((suited and not suji and seen <= 2) or (not suited and seen <= 1))
    return {"copies": copies, "river": direct, "passed": passed, "exposed": exposed, "risk": risky}


def eligible(entry):
    return (
        entry["high"]
        and entry["discard"] == entry["after"]
        and 1 <= entry["copies"] <= 4
        and entry["exposed"]
    )


def selected(items):
    return [j for j, e in enumerate(items) if eligible(e)]


def rank_candidates(history):
    # Paired estimates on development walls only. The risk-adjusted
    # utility includes the predicted effect on subsequent placement.
    shots = [v for v in history if v["step"] in SNAPSHOTS]
    if [v["step"] for v in shots] != list(SNAPSHOTS):
        raise ValueError("Missing guard checkpoints")
    return max(shots, key=lambda v: (v["dev"]["gain"], -v["dev"]["deal_delta"], -v["step"]))["step"]
