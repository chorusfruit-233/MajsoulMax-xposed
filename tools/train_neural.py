"""Rebuild the on-device value network from synthetic mahjong rollouts.

Run with Go from helper/go.mod, numpy 2.3.5 and scikit-learn 1.8.0.
No account, game client, network service or recorded hands are used.
"""
import os
import subprocess
import struct
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

HELPER = Path(__file__).resolve().parents[1] / "helper"


def generate(work, seed):
    rows, paths = (50000, 64) if seed <= 4 else (10000, 256)
    data = work / f"{seed}.bin"
    subprocess.run([work / "generate", "-test.run=^TestGenerateTraining$"], cwd=HELPER,
                   env=dict(os.environ, DATA=str(data), SEED=str(seed), ROWS=str(rows),
                            PATHS=str(paths)), check=True)
    return np.fromfile(data, dtype="<f4").reshape(rows, 33)


def train(work):
    subprocess.run(["go", "test", "-c", "-tags", "train", "-o", work / "generate", "."],
                   cwd=HELPER, check=True)
    with ThreadPoolExecutor(4) as pool:
        *batches, test = pool.map(lambda seed: generate(work, seed), range(1, 6))
    # Split by generator seed so two discards from one hand cannot leak
    # into the held-out set. Feature 0 is shanten, feature 1 is the horizon.
    data = np.concatenate(batches)
    scale = StandardScaler()
    x = scale.fit_transform(data[:, :-1])
    model = MLPRegressor(hidden_layer_sizes=(32, 16), activation="relu",
                         batch_size=512, learning_rate_init=0.002, max_iter=100,
                         early_stopping=True, n_iter_no_change=8, random_state=6155)
    model.fit(x, data[:, -1])
    pred = model.predict(scale.transform(test[:, :-1])).clip(0, np.minimum(test[:, 0], test[:, 1]))
    y = test[:, -1]
    # Reference for the same regression target, using only shanten,
    # player count and horizon. This is not a comparison of win rates.
    means = {}
    for group in np.unique(data[:, :3], axis=0):
        means[tuple(group)] = data[(data[:, :3] == group).all(1), -1].mean()
    average = data[:, -1].mean()
    baseline = np.array([means.get(tuple(row[:3]), average) for row in test])
    mae = np.abs(pred-y).mean()
    ref = np.abs(baseline-y).mean()
    print(f"epochs={model.n_iter_}, held-out MAE={mae:.5f}, group mean MAE={ref:.5f}")
    for players in (3, 4):
        m = test[:, 2] == players
        print(f"{players} players: {m.sum()} hands, MAE={np.abs(pred[m]-y[m]).mean():.5f}")
    if not np.isfinite(pred).all() or mae >= ref:
        raise ValueError("Failed validation")
    # Output-major layers. The dimensions are fixed in helper/neural.go.
    arrays = [scale.mean_, 1 / scale.scale_]
    for weights, bias in zip(model.coefs_, model.intercepts_):
        arrays.extend((weights.T.ravel(), bias))
    payload = np.concatenate(arrays).astype("<f4")
    if not np.isfinite(payload).all():
        raise ValueError("Non-finite model")
    data = b"MSV1" + payload.tobytes()
    (HELPER / "value.bin").write_bytes(data + struct.pack("<I", zlib.crc32(data)))
    print("First validation case", test[0, :-1].tolist(), float(pred[0]))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        train(Path(tmp))
