"""Reproducible low-risk offensive continuation of the frozen South policy."""

from evaluate_joint import BASE
from evaluate_selfplay import ORIGINAL_SHA, digest

START, REFERENCE = "south08", "attack08"
PT_SHA = "cc6c396749bdda2b77ba59962353aea02e4d3936f4ff3350cff04640febbb185"
FIXED = {
    START: "5c436c0d219b0939d5dc5698df92b72523d03a93a649e9adbfdf991ee59ef3bf",
    REFERENCE: "add3d1f235d3694d075f671553c54929231db72a1e5153028a472aac5e6013b0",
}
SOURCE, SPLIT, STOP = 2200000, 2200768, 2201024
TEST_FIRST, TEST_SIZE = 2400000, 1024
SNAPSHOTS = (4, 8, 12)


def check_pool(pool):
    if digest(BASE) != ORIGINAL_SHA or digest(pool / (START + ".pt")) != PT_SHA:
        raise ValueError("Changed starting weights or baseline")
    if any(digest(pool / (k + ".onnx")) != v for k, v in FIXED.items()):
        raise ValueError("Unexpected control model")


def select_epoch(history):
    """Prefer more wins with no extra deal-ins, rank by net return if tied."""
    rows = [r for r in history if r["step"] in SNAPSHOTS]
    if [r["step"] for r in rows] != list(SNAPSHOTS):
        raise ValueError("Incomplete checkpoints")

    def key(row):
        v = row["dev"]
        ok = v["deal"] <= 0 and v["wins"] > 0 and v["points"] >= 0
        gain = v["wins"] - 1.5 * v["deal"] + 0.18 * v["points"] / 10000 + 0.15 * v["rank_gain"]
        return ok, gain, v["wins"], -row["step"]

    return max(rows, key=key)["step"]
