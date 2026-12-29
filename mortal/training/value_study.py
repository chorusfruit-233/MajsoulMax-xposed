"""Locked evaluation and development priorities for the riichi value experiment."""

from strike import SNAPSHOTS
from value_cases import DEV_FIRST, DEV_SIZE

TEST_FIRST, TEST_SIZE = 3000000, 1024
assert DEV_FIRST + DEV_SIZE <= TEST_FIRST


def priority(dev):
    # Prefer checkpoints meeting both defensive limits, then improved
    # points without sacrificing firsts, then higher net placement utility.
    safe = dev["deal"] <= 0 and dev["heavy"] <= 0
    gain = dev["points"] > 0 and dev["first"] >= 0 and dev["last"] <= 0
    u = (
        0.85 * dev["wins"]
        - 1.8 * dev["deal"]
        - dev["heavy"]
        + 1.10 * dev["points"] / 10000
        + 0.25 * dev["rank_gain"]
        + 16 * (0.9 * dev["first"] - 0.5 * dev["last"] + 0.10 * dev["final"] / 10000)
    )
    return safe, gain, u


def select_epoch(history):
    rows = [r for r in history if r["step"] in SNAPSHOTS]
    if [r["step"] for r in rows] != list(SNAPSHOTS):
        raise ValueError("Incomplete training checkpoints")
    return max(rows, key=lambda r: (*priority(r["dev"]), -r["step"]))["step"]
