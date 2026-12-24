# Mortal on Android

The APK includes [haor/Mortal-S42](https://huggingface.co/haor/Mortal-S42), an independently trained four-player policy. The [ONNX export by xzhe121](https://huggingface.co/xzhe121/Mortal-S42-onnx) contains 10,835,631 parameters. The upstream Mortal author has [explained the availability of the original weights](https://gist.github.com/Equim-chan/cf3f01735d5d98f1e7be02e94b288c56).

For three players the app uses [Mateces/mortal-sanma](https://github.com/Mateces/mortal-sanma/tree/bf69bc320d6072bbeae2abfdc57bf876a5bab2e3) and [a dedicated local policy](sanma.onnx) trained for this app. The port supplies the state machine and encoder. Its pinned v5 source uses 780 channels, including sanma-specific features. Version 1.0.0-test.15 bundles the ten-epoch policy. It learns from human decisions and runs on the device. Offline simulations do not establish a live rank or win rate.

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
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python3 mortal/training/train.py "$work/data" "$work/five.onnx" --threads 3 --stream
python3 mortal/training/train.py "$work/data" "$work/ten.onnx" --threads 3 --epochs 5 \
  --init "$work/five.onnx" --lr 0.0009
python3 mortal/training/holdout.py "$work/data" "$work/five.onnx" "$work/ten.onnx"
```

The MIT-licensed [converter](https://github.com/Mateces/tenhou-sanma-to-mjai) is a training-time dependency. The scripts remove the player-name event, replay each seat independently with the pinned Rust state machine, and save only features, legal actions and the next choice. The first three groups of 50 games in filename order are held out. No game occurs in both sets. Positions with forced moves, an available win or an invalid target are excluded. The app contains no training records.

The 23,400-parameter network uses shared per-tile layers, adjacent suited tiles, public state, live acceptance counts and pooled context to score discards and special actions. Training minimizes masked cross-entropy with AdamW and seed 6155. The first five epochs produced the test.14 policy. A second five-epoch run initialized from that ONNX file uses a fresh optimizer with learning rate 0.0009, reduced to one quarter for its last two epochs. The training script also accepts a matching PyTorch state dictionary as `--init`. It checks ONNX scores against PyTorch. Floating-point results can vary across platforms.

The training split contains 878,791 choices from 2,850 games. On the 150 held-out games the ten-epoch policy matched 32,944 of 44,862 choices (73.43%) and 26,760 of 38,075 recorded discards (70.28%). In 4,079 positions offering North extraction it matched 3,644 actions, including choices to keep North. These figures measure imitation accuracy. Tenhou and Mahjong Soul differ in rules and opponents.

## Verify the shipped policy

The commands below compare the exact release files without retraining. Run them in the same environment after preparing the dataset. The test.14 commit must be present in the local Git history.

```sh
git show f8c4f8dc9415d4fff4d68ca13da9c5fa68d1fd6b:mortal/sanma.onnx > "$work/test14.onnx"
echo "b870e3aba57b7c216a83accdd40756f58e3bc7cbe1d0d6266528b9b976120ab0  $work/test14.onnx" | sha256sum -c -
echo "c9b100c5d56beca8faba56cb42b8efdaa6d72ac98e93d0516a0284e81fa78f17  mortal/sanma.onnx" | sha256sum -c -
python3 mortal/training/holdout.py "$work/data" "$work/test14.onnx" mortal/sanma.onnx

# Build the Linux evaluation arena in a separate directory.
python3 mortal/training/cached_arena.py "$work/port" "$work/cache"
export PYTHONPATH="$work/cache" RAYON_NUM_THREADS=3
SANMA_TEST14="$work/test14.onnx" python3 -m unittest discover -s mortal/training
python3 mortal/training/arena.py "$work/test14.onnx" "$work/control.csv"
python3 mortal/training/arena.py "$work/test14.onnx" "$work/candidate.csv" --candidate mortal/sanma.onnx
python3 mortal/training/compare.py "$work/control.csv" "$work/candidate.csv" > "$work/summary.json"
```

The default evaluation uses 768 seeds starting at 10000 with key 51015. Each seed produces one all-baseline hanchan and three hanchans with the candidate replacing one seat at a time. The two other seats always use the baseline. The control CSV contains the three seats of one game per seed. Candidate rows describe the challenger in three separate games. The arena generates walls by seed, round and honba. Calls and dealer repeats can change the subsequent course and length of each game. Both policies use public observations, the arena's legal actions and greedy decisions, and always accept an available win.

First-place and last-place rates use hanchans. Win and deal-in rates use individual hands, including draws and dealer repeats. A double ron counts as one deal-in for the discarder. The reported changes are candidate minus baseline. Percentage changes are in percentage points. The 95% intervals use 10,000 paired bootstrap draws with replacement over whole seed groups, preserving all seats and recomputing the denominators each time. These are offline results under the pinned port's rules. They do not establish a live Mahjong Soul win rate.

## Compare experimental policies

Use the same pinned 3,000 games and Python environment described above. Use the bundled ten-epoch model as the starting point. The experimental checkpoints below are excluded from the APK. These experiments preserve the app's three-player input and output shapes. Only the training and evaluation scripts use the optional dependencies.

1. Add 26 features per tile for suit neighbors, opponents' rivers, suji, genbutsu, calls, declarations and game context. Start the extra input weights at zero so the extended policy has exactly the old policy's scores before training. Train three epochs to produce `shape`.
2. From that checkpoint, train three more epochs to produce `points`. Weight the existing choice loss by `exp(clip(net hand points / 10000, -1, 1))` and normalize within each batch. At training time only, sum recorded payment deltas for that player and deduct accepted riichi deposits. Validate every action and mask against the original data. Inference sees no future information. This is weighted imitation and does not identify the causal effect of an action on the hand result.
3. Average the learned parameters of the two related checkpoints with equal weights to produce `blend`. This uses one forward pass on the device.

```sh
mkdir -p "$work/run"
python3 mortal/training/outcomes.py "$work/returns-build" "$work/games.jsonl" "$work/data" "$work/points"
python3 mortal/training/strength.py "$work/data" mortal/sanma.onnx "$work/run/shape.onnx"
python3 mortal/training/strength.py "$work/data" mortal/sanma.onnx "$work/run/points.onnx" \
  --resume "$work/run/shape.pt" --lr 0.0008 --outcomes "$work/points"
python3 mortal/training/blend.py "$work/run/shape.pt" "$work/run/points.pt" "$work/run/blend.onnx"
for model in shape points blend
do
  python3 mortal/training/holdout.py "$work/data" mortal/sanma.onnx "$work/run/$model.onnx"
done

python3 mortal/training/tournament.py screen "$work/run" "$work/test14.onnx" mortal/sanma.onnx
python3 mortal/training/tournament.py final "$work/run" "$work/test14.onnx" mortal/sanma.onnx
python3 mortal/training/direct.py "$work/run" "$work/test14.onnx" mortal/sanma.onnx
```

Use a new directory for a new experiment. The tournament records hashes, uses one Rayon thread per worker, and can resume complete seed batches.

**Evaluation rules.** The Linux build memoizes single-player EV tables by complete input. It also balances liability payments for a yakuman self-draw under the simulator's full-payment rule. At seed 20296, key 51015, the ten-epoch model in seat 2 won a dealer daisangen on two honba. The pinned simulator deducted 48,600 from the liable player and credited only 32,600 to the winner. The corrected build credits 48,600 with no other changes to that replay. It leaves ordinary self-draw payments and ron unchanged. Every accepted hanchan must end with exactly 105,000 points in total. The correction affects evaluation only.

**Selection.** Compare all five policies using seeds 10000–10255, then retain the best of the three newly trained candidates. Rank by lower mean finish, breaking ties by higher first-place rate. Compare the selected new policy, the original and the ten-epoch continuation on fresh seeds 20000–20767. The original occupies both opposing seats in every challenger match. One all-original game supplies the three control seats on each seed. This amounts to 3,328 screening and 5,376 confirmatory hanchans. Never pool the two stages. The screen uses a subset of the previous experiment's seeds. Final intervals are paired by wall group and are marginal, without a multiple-comparison correction.

**Direct matches.** As a separate robustness check, seat all three finalists together for 256 fresh seeds (30000–30255). Play all six permutations on every seed, for 1,536 hanchans. Require all six distinct orders and balanced scores. Report results separately and keep the same rank criterion. Intervals resample 256 complete groups with replacement 10,000 times. This check changes the opponent mix and does not participate in candidate selection.

### Offline selection results

The validation set contains 44,862 recorded choices. Agreement was 73.04% for test.14, 73.43% for the ten-epoch continuation and 74.09% for the selected points-weighted model. The points-weighted policy led the screen, but the ten-epoch continuation ranked first in the independent fixed-opponent evaluation.

| Policy | Mean finish | First | Last | Hand win | Deal-in |
|---|---:|---:|---:|---:|---:|
| Ten epochs | 1.9883 | 34.29% | 33.12% | 29.54% | 15.07% |
| Points-weighted | 1.9931 | 32.99% | 32.29% | 29.40% | 14.89% |
| test.14 | 2.0000 | 33.33% | 33.33% | 29.87% | 15.73% |

The paired 95% interval for the change in mean finish between the points-weighted and ten-epoch policies was [−0.0256, +0.0347]. The ten-epoch model's first-place rate exceeded test.14 by 0.95 percentage points with a 95% interval of [−0.44, +2.39]. Neither comparison establishes an advantage.

In the separate 1,536 direct matches, the points-weighted model placed first on average (1.9694, first-place rate 35.55%), followed by the ten-epoch model (1.9915, 33.98%) and test.14 (2.0391, 30.47%). The points-weighted model's mean finish difference from the ten-epoch model had a 95% interval of [−0.0827, +0.0352]. The two formats do not establish a consistent winner.

### Why test.15 uses the ten-epoch policy

A second fixed-opponent comparison used the shape and blended opponents on seeds 40000–40767, with key 51015. For each seed the two candidates took turns playing the same seats against the same opponents. The mean finishes were 1.9926 for ten epochs and 2.0052 for points-weighted. The two fixed-opponent samples were weighted equally, ranking by lower mean finish and then higher first-place rate. Screening, direct matches and replays of the direct-match walls were excluded.

| Policy | Hanchans | Mean finish | First | Last | Hand win | Deal-in |
|---|---:|---:|---:|---:|---:|---:|
| Ten epochs (shipped) | 4,608 | 1.9905 | 34.16% | 33.20% | 29.64% | 15.30% |
| Points-weighted | 4,608 | 1.9991 | 32.77% | 32.68% | 29.55% | 14.83% |

The shipped policy had 64 more firsts and 24 more lasts. With 20,000 paired bootstrap replicates stratified by the two opponent groups, the points-weighted minus shipped mean finish difference was +0.0087 (95% interval −0.0132 to +0.0306). This leaves the long-run ordering uncertain. All opponents belong to the same policy family.

## Licensing

The modified encoders and sanma policy are distributed under [AGPL-3.0-or-later](../app/src/main/assets/licenses/mortal-agpl.txt) with the corresponding source and build steps above. The project retains its GPLv3 license, with the combination covered by section 13. The unmodified S42 weights are [Apache-2.0](../app/src/main/assets/licenses/s42-LICENSE.txt) with the [upstream notice](../app/src/main/assets/licenses/s42-NOTICE.txt). ONNX Runtime is [MIT-licensed](../app/src/main/assets/licenses/onnxruntime.txt). The deployed app supplies inference locally and requires no additional model download.
