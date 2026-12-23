# Mortal on Android

The APK includes [haor/Mortal-S42](https://huggingface.co/haor/Mortal-S42), an independently trained four-player policy. The [ONNX export by xzhe121](https://huggingface.co/xzhe121/Mortal-S42-onnx) contains 10,835,631 parameters. The upstream Mortal author has [explained the availability of the original weights](https://gist.github.com/Equim-chan/cf3f01735d5d98f1e7be02e94b288c56).

For three players the app uses [Mateces/mortal-sanma](https://github.com/Mateces/mortal-sanma/tree/bf69bc320d6072bbeae2abfdc57bf876a5bab2e3) and [a dedicated local policy](sanma.onnx) trained for this app. The port supplies the state machine and encoder. Its pinned v5 source uses 780 channels, including sanma-specific features. The policy learns from human decisions and has no measured rank or win rate.

## Build from source

Install the Android prerequisites in the [project README](../README.en-US.md), Python 3, and Rust 1.91.1. Run these commands from the repository root.

```sh
rustup target add aarch64-linux-android armv7-linux-androideabi
./gradlew buildMortal
./gradlew testDebugUnitTest assembleDebug
python3 tools/verify_apk.py app/build/outputs/apk/debug/app-debug.apk
```

Gradle runs [prepare.py](prepare.py) to download the [Mortal sources](https://github.com/Equim-chan/Mortal/tree/0cff2b52982be5b1163aa9a62fb01f03ce91e0d2), the [sanma port](https://github.com/Mateces/mortal-sanma/tree/bf69bc320d6072bbeae2abfdc57bf876a5bab2e3) and [S42 model](https://huggingface.co/xzhe121/Mortal-S42-onnx/resolve/main/model.onnx). All downloads are checked against pinned SHA-256 digests before use. To build with those downloads cached, place them in `app/build/generated/mortal/` as `Mortal.tar.gz`, `Sanma.tar.gz` and `assets/mortal/s42.onnx`. The generated Cargo source trees are in the `encoder/` and `sanma/` subdirectories. Cargo uses this directory's manifest and locked dependencies. Android builds use the NDK linker and Linux tests load a host build.

## Components

- [prepare.py](prepare.py) selects the necessary upstream algorithms, tables, and state modules. It removes Python bindings while preserving the v4 four-player and v5 three-player observation and action mask code. [lib.rs](lib.rs) exposes both encoders via JNI. It verifies the reconstructed hand before returning input for the policy.
- [helper/mortal.go](../helper/mortal.go) reconstructs mjai actions from the accepted local round. [Mortal.kt](../app/src/main/java/io/github/chorusfruit/majsoulmax/Mortal.kt) runs ONNX Runtime on the CPU with a 1012 × 34 observation and a 46-action mask for four players or 780 × 34 and 44 for three. The sanma encoder uses North extraction in place of the three chi slots. Each decision is limited to the intersection of the encoder mask and game offers. It requests a second decision for a riichi discard. An incomplete history, unsupported rules, or mismatched hand cause fallback. Decisions are advisory only.
- The independent lightweight model in `helper/value.bin` is trained by `tools/train_neural.py`. It makes no changes to Mortal-S42.

## Reproduce the sanma policy

Normal builds use the checked-in ONNX file. The following optional steps use Python 3.12, zstd, stable Rust 1.91.1 and a CPU build of PyTorch. Run them from the project root. Use a separate working directory with at least 6 GB free.

```sh
work=$(mktemp -d)
python3 -m venv "$work/venv"
. "$work/venv/bin/activate"
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==2.3.5 onnx==1.19.1 onnxruntime==1.23.2
git clone https://github.com/Mateces/mortal-sanma "$work/port"
git -C "$work/port" checkout bf69bc320d6072bbeae2abfdc57bf876a5bab2e3
git clone https://github.com/Mateces/tenhou-sanma-to-mjai "$work/converter"
git -C "$work/converter" checkout e0bd7bffe24227f97600c710cffa4490117b634a
PYTHONPATH="$work/converter" python3 mortal/training/games.py "$work/port/test-data" > "$work/games.jsonl"
python3 mortal/training/dataset.py "$work/build" "$work/games.jsonl" "$work/data"
python3 mortal/training/train.py "$work/data" "$work/sanma.onnx" --threads 3 --stream
```

The MIT-licensed [converter](https://github.com/Mateces/tenhou-sanma-to-mjai) is a training-time dependency. The scripts remove the player-name event, replay each seat independently with the pinned Rust state machine, and save only features, legal actions and the next choice. The app includes no training records. The first three groups of 50 games in filename order are held out. No game occurs in both sets. Positions with forced moves, an available win or an invalid target are excluded.

The 23,400-parameter network uses shared per-tile layers, adjacent suited tiles, public state, live acceptance counts and pooled context to score discards and special actions. Training minimizes masked cross-entropy for five epochs using AdamW and seed 6155. The export script compares ONNX Runtime with PyTorch. Floating-point results can vary across platforms.

The training set contains 878,791 choices from 2,850 games. The remaining 150 games supply 44,862 validation choices, including 38,075 discards. The model's first choice matched the recorded action 32,766 times (73.04%). Among recorded discards, 26,585 matched (69.82%). In 4,079 positions offering North extraction, 3,631 first choices matched the recorded action, including decisions to keep North. These numbers measure imitation accuracy. Differences between Tenhou and Mahjong Soul rules, opponents and scoring can affect how well decisions transfer.

## Licensing

The modified encoders and sanma policy are distributed under [AGPL-3.0-or-later](../app/src/main/assets/licenses/mortal-agpl.txt) with the corresponding source and build steps above. The project retains its GPLv3 license, with the combination covered by section 13. The unmodified S42 weights are [Apache-2.0](../app/src/main/assets/licenses/s42-LICENSE.txt) with the [upstream notice](../app/src/main/assets/licenses/s42-NOTICE.txt). ONNX Runtime is [MIT-licensed](../app/src/main/assets/licenses/onnxruntime.txt). The deployed app supplies inference locally and requires no additional model download.
