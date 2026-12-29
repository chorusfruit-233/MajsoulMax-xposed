"""Fixed inputs for high-value, wide-wait sanma decisions after watch04."""

from evaluate_joint import BASE
from evaluate_selfplay import ORIGINAL_SHA, digest

START, REFERENCE = "watch04", "attack08"
PT_SHA = "c712c6b061163475e5e50a739d59f6819ddb358b29df9132fa16b6f8ff502853"
FIXED = {
    START: "38fd256c5dee4d11667b1917fd008a11d3b8839fe12d5212f219b21c5b4e6dc3",
    REFERENCE: "add3d1f235d3694d075f671553c54929231db72a1e5153028a472aac5e6013b0",
}
SOURCE, SPLIT, STOP = 2600000, 2600768, 2601024
TEST_FIRST, TEST_SIZE = 2800000, 1024
SNAPSHOTS = (4, 8, 12)


def check_pool(pool):
    if digest(BASE) != ORIGINAL_SHA or digest(pool / (START + ".pt")) != PT_SHA:
        raise ValueError("Changed parent checkpoint or baseline")
    if any(digest(pool / (k + ".onnx")) != v for k, v in FIXED.items()):
        raise ValueError("Changed control policies")


def priority(v):
    safe = v["deal"] <= 0 and v["heavy"] <= 0
    positive = v["wins"] > 0 and v["first"] > 0
    # Match outcomes have one pair per state, hand outcomes have sixteen.
    gain = (
        v["wins"]
        - 1.5 * v["deal"]
        - 0.9 * v["heavy"]
        + 0.35 * v["points"] / 10000
        + 0.2 * v["rank_gain"]
        + 6 * v["first"]
        - 2 * v["last"]
    )
    return safe, positive, gain


def select_epoch(history):
    rows = [r for r in history if r["step"] in SNAPSHOTS]
    if [r["step"] for r in rows] != list(SNAPSHOTS):
        raise ValueError("Incomplete checkpoints")
    return max(rows, key=lambda r: (*priority(r["dev"]), -r["step"]))["step"]
