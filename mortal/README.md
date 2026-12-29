# Mortal on Android

The APK includes [haor/Mortal-S42](https://huggingface.co/haor/Mortal-S42), an independently trained four-player policy. The [ONNX export by xzhe121](https://huggingface.co/xzhe121/Mortal-S42-onnx) contains 10,835,631 parameters. The upstream Mortal author has [explained the availability of the original weights](https://gist.github.com/Equim-chan/cf3f01735d5d98f1e7be02e94b288c56).

For three players the app uses [Mateces/mortal-sanma](https://github.com/Mateces/mortal-sanma/tree/bf69bc320d6072bbeae2abfdc57bf876a5bab2e3) and [a dedicated local policy](sanma.onnx) trained for this app. The port supplies the state machine and encoder. Its pinned v5 source uses 780 channels, including sanma-specific features. Version 1.0.0-test.20 uses one joint model trained from corrected records and self-play. See [Sanma in test.20](#sanma-in-test20). Offline simulations do not establish a live rank or win rate.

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
- [helper/mortal.go](../helper/mortal.go) reconstructs mjai actions from the accepted local round. [Mortal.kt](../app/src/main/java/io/github/chorusfruit/majsoulmax/Mortal.kt) runs ONNX Runtime on the CPU with a 1012 × 34 observation and a 46-action mask for four players or 780 × 34 and 44 for three. The sanma encoder uses North extraction in place of the three chi slots. Each decision is limited to the intersection of the encoder mask and game offers. S42 compares the win logit with all other legal actions. A missing or contradictory win offer in the reconstructed state falls back to the game prompt. In sanma the default is to display the game’s prompt. Enabling the experimental setting passes a win offer to the same local policy used for discards. Both player counts use a second decision for a riichi discard. An incomplete history, unsupported rules, or mismatched hand cause fallback. Decisions are advisory only.
- The independent lightweight model in `helper/value.bin` is trained by `tools/train_neural.py`. It makes no changes to Mortal-S42.

## Sanma in test.20

The [app model](sanma.onnx) accepts 780 × 34 public v5 features and a 44-action mask. The separate win file is no longer packaged. Test.20 adds a learned adjustment for nine families of closed yakuman. Ordinary moves and the four-player model are unchanged from test.19. [Training, model selection and checks](training/SHAPE.md) describe the new release and how to reproduce it. The [ten-epoch policy](training/reference/sanma.onnx) and [experimental win policy](training/reference/sanma-win.onnx) remain fixed training references for the historical experiments below.

The following sections are a chronological record through test.18. Mentions of the shipped policy and earlier deployment decisions refer to the version in that experiment. Use the [test.20 results](training/SHAPE.md) for the model currently in the app.

## Reproduce the historical ten-epoch sanma policy

Normal builds use the checked-in ONNX file. The following optional steps use Python 3.12, zstd, stable Rust 1.91.1 and a CPU build of PyTorch. Run them from the project root. Use a separate working directory with at least 6 GB free.

```sh
work=$(mktemp -d)
python3 -m venv "$work/venv"
. "$work/venv/bin/activate"
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==2.3.5 onnx==1.19.1 onnxruntime==1.23.2 zstandard==0.25.0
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

## Verify the historical test.14 and test.15 policies

The commands below compare the exact release files without retraining. Run them in the same environment after preparing the dataset. The test.14 commit must be present in the local Git history.

```sh
git show f8c4f8dc9415d4fff4d68ca13da9c5fa68d1fd6b:mortal/sanma.onnx > "$work/test14.onnx"
echo "b870e3aba57b7c216a83accdd40756f58e3bc7cbe1d0d6266528b9b976120ab0  $work/test14.onnx" | sha256sum -c -
echo "c9b100c5d56beca8faba56cb42b8efdaa6d72ac98e93d0516a0284e81fa78f17  mortal/training/reference/sanma.onnx" | sha256sum -c -
python3 mortal/training/holdout.py "$work/data" "$work/test14.onnx" mortal/training/reference/sanma.onnx

# Build the Linux evaluation arena in a separate directory.
python3 mortal/training/cached_arena.py "$work/port" "$work/cache"
export PYTHONPATH="$work/cache" RAYON_NUM_THREADS=3
SANMA_TEST14="$work/test14.onnx" python3 -m unittest discover -s mortal/training
python3 mortal/training/arena.py "$work/test14.onnx" "$work/control.csv"
python3 mortal/training/arena.py "$work/test14.onnx" "$work/candidate.csv" --candidate mortal/training/reference/sanma.onnx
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
python3 mortal/training/strength.py "$work/data" mortal/training/reference/sanma.onnx "$work/run/shape.onnx"
python3 mortal/training/strength.py "$work/data" mortal/training/reference/sanma.onnx "$work/run/points.onnx" \
  --resume "$work/run/shape.pt" --lr 0.0008 --outcomes "$work/points"
python3 mortal/training/blend.py "$work/run/shape.pt" "$work/run/points.pt" "$work/run/blend.onnx"
for model in shape points blend
do
  python3 mortal/training/holdout.py "$work/data" mortal/training/reference/sanma.onnx "$work/run/$model.onnx"
done

python3 mortal/training/tournament.py screen "$work/run" "$work/test14.onnx" mortal/training/reference/sanma.onnx
python3 mortal/training/tournament.py final "$work/run" "$work/test14.onnx" mortal/training/reference/sanma.onnx
python3 mortal/training/direct.py "$work/run" "$work/test14.onnx" mortal/training/reference/sanma.onnx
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

## Sanma win decisions

In test.17, **三麻和牌判断（实验）** is optional and off by default. With it off, the app keeps the game's win prompt. With it on, the [experimental policy](training/reference/sanma-win.onnx) compares ron or tsumo with the strongest legal continuation. The original ten-epoch weights stay frozen. This isolates the effect of declining a win. All non-win logits are unchanged. The app never presses a button.

The historical converter used for the original weights divides the Tenhou round number by three. That shifts later rounds, e.g. South 1 becomes South 2. The additional examples use [win_games.py](training/win_games.py) to read XML in order, with four round slots per wind and an explicit check against the recorded dealer. The old conversion remains available for reproducing the original weights. All 3,000 games replayed. The extractor checks both winners of a double ron, skips ambiguous decisions and uses only legal choices. All 11,671 recorded self-draw wins and 11,330 of 11,361 ron wins matched. The other 31 were wins on another player's North extraction, which the pinned port cannot encode. The app preserves the game prompt in that case.

[train_wins.py](training/train_wins.py) uses 22 decision-time features, two ReLU layers of width 32 and 16 and unweighted binary cross-entropy for continuing play. The win score is the highest other legal score minus the predicted log odds of continuing. No future scores or ura indicators enter the features. The inner split uses 2,500 games for training and 350 for selecting the epoch with the lowest loss out of 60. The head was refit for 24 epochs on all 2,850 games with seed 6155. There were 10,839 ron decisions (74 declines) and 11,183 tsumo decisions (89 declines). The first 150 games in filename order stayed outside fitting and selection.

| Held-out decisions | Offered | Human declined | Model declined | Both declined |
| --- | ---: | ---: | ---: | ---: |
| Ron | 569 | 4 | 2 | 1 |
| Tsumo | 582 | 5 | 1 | 0 |

The head matched 1,141 of 1,151 binary choices. Always taking a win matched 1,142. Declines are rare. Matching the human choice is a separate measurement from winning a hand or placing first.

With the dependencies, source checkout and Linux arena from the earlier sections, run the following commands from the repository root. Use separate output directories for ordinary and win-only samples.

```sh
export PYTHONPATH="$work/cache" RAYON_NUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python3 mortal/training/win_games.py "$work/port/test-data" > "$work/ordered.jsonl"
python3 mortal/training/dataset.py "$work/build" "$work/ordered.jsonl" "$work/wins" --wins-only
python3 mortal/training/train_wins.py "$work/wins" mortal/training/reference/sanma.onnx "$work/sanma-win.onnx"
python3 mortal/training/arena.py mortal/training/reference/sanma.onnx "$work/base-wins.csv" --start 70000 --seeds 1024
python3 mortal/training/arena.py mortal/training/reference/sanma.onnx "$work/new-wins.csv" --start 70000 --seeds 1024 \
  --candidate mortal/training/reference/sanma-win.onnx --learned-agari
python3 mortal/training/compare.py "$work/base-wins.csv" "$work/new-wins.csv"
```

The evaluation uses the packaged weights, key 51015 and seeds 70000 through 71023 in batches of eight. There is one all-baseline control and one challenger game for each seat per seed. The original policy always accepts wins in the simulator. The candidate can decline. Both opponents stay on the original policy. The paired intervals use 10,000 bootstrap resamples of complete seed groups. These are offline results under the port's rules.

| Offline measure | Accept all wins | Learned decisions | Change | 95% paired interval |
| --- | ---: | ---: | ---: | ---: |
| Hand win rate | 29.6856% | 29.6452% | −0.0405 pp | −0.0665 to −0.0187 pp |
| First-place rate | 33.3333% | 33.3333% | 0 pp | 0 to 0 pp |
| Mean finish | 2.0000 | 2.0000 | 0 | 0 to 0 |
| Deal-in rate | 15.5036% | 15.5139% | +0.0103 pp | 0 to +0.0236 pp |
| Mean final points | 35,000.00 | 34,965.23 | −34.77 | −62.70 to −13.38 |

The challenger declined 11 of 4,102 ron offers and 7 of 3,681 self-draw offers. It won 7,762 of 26,183 seat-hands, versus 7,772 of 26,181 in the all-accept control. All 3,072 paired seat finishes were identical. The identical finishes force the measured rank intervals to zero in this sample. Differences in future games remain possible. Replaying the 12 seeds with different final scores reproduced all 18 declines. They occurred in South 3 while the model was in last place. After declining ron the model passed 11 times. After declining tsumo it discarded six times and declared riichi once. The challenger ended with fewer points in all 12 changed comparisons. There was no demonstrated placement gain to offset the small loss of hand wins. Leave the experimental option off for normal use.

## Joint training on corrected sanma replays

The joint experiment uses the same 23,400-parameter policy as the ten-epoch baseline. [train_joint.py](training/train_joint.py) initializes the entire network randomly with seed 6155. There is no pretrained input or frozen layer. Discards, riichi, North, pon, kan, ron, tsumo and passing compete under the legal action mask. Both win types map to action 41. A pass is legal for ron, whereas declining tsumo requires a legal follow-up action. All recorded choices, including declines, receive the same weight in the masked cross-entropy.

[win_games.py](training/win_games.py) reads all 3,000 XML games directly with the corrected wind and dealer. Use `--joint` on those replays. It handles double ron, omits responses hidden by higher-priority wins and excludes forced or unencodable decisions. In particular the pinned port cannot represent the 31 wins on North extraction. No old ordinary shards enter this experiment. The first 150 games remain held out. No replay is shared between splits.

The ten epochs are fixed before evaluation. AdamW uses weight decay 0.003, gradient norm clipping at 2 and batches of up to 1,024 examples. It resets optimizer moments after epoch five while retaining the newly learned parameters. The learning rate is 0.003 for three epochs, 0.00075 for two, 0.0009 for three and 0.000225 for two. The optional in-memory cache stores only deterministic feature transformations. All learned layers stay in the gradient path. Budget about 10 GB of extra RAM for `--cache-inputs`, or omit it to compute features again each epoch.

Prepare the Python dependencies and pinned source checkout from **Reproduce the historical ten-epoch sanma policy**, and the Linux arena from **Verify the historical test.14 and test.15 policies**. Then run these commands from the repository root. Use a new experiment folder. The optional `--stream` flag allows training to start while the extractor is writing its shards. It uses a single thread on the first epoch. The reference run used this flag and four threads for the remaining epochs.

```sh
export PYTHONPATH="$work/cache" RAYON_NUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
run="$work/joint"
mkdir -p "$run"
python3 mortal/training/win_games.py "$work/port/test-data" > "$run/ordered.jsonl"
python3 mortal/training/dataset.py "$work/build" "$run/ordered.jsonl" "$run/data" --joint
python3 mortal/training/train_joint.py "$run/data" "$run/joint.onnx" --stream --cache-inputs --threads 4
python3 mortal/training/holdout_joint.py "$run/data" "$run/joint.onnx" > "$run/holdout.json"
python3 mortal/training/evaluate_joint.py "$run/arena" --joint "$run/joint.onnx" --workers 4
```

[evaluate_joint.py](training/evaluate_joint.py) uses 1,024 new seeds from 80000 through 81023 with key 51015. For each seed there is one control hanchan where all three seats use the original ten-epoch model and always take wins. The test.17 win-head model and the new joint model each play three additional hanchans, one per seat against the same two original opponents. Both challengers use their actual win scores. These seven games per seed give 7,168 simulated hanchans and 3,072 seat outcomes per policy. The simulator's always-accept control represents a strategy. The app itself only gives advice.

Use the same seeds and seat ordering in each arm. Pairing is by starting seed and seat, since calls, subsequent draws and dealer repeats can diverge. The paired 95% intervals in `result.json` resample whole seeds 10,000 times, keeping the three seats together. First place uses hanchans as the denominator. Hand win and deal-in rates use seat-hands including draws. These offline simulations do not measure Mahjong Soul performance against human players.

### Joint training results

Each epoch used 922,261 decisions, with 900,239 ordinary choices, 10,839 ron offers and 11,183 tsumo offers. Only 74 ron and 89 tsumo offers were declined in the training data. All 14 parameter tensors changed. The standalone ONNX SHA-256 is `242126858aa83797a8b2aac3800dddd67e2a2ef783df32da6799769f58492661`.

On the 47,128 held-out decisions, exact action agreement rose from 73.24% to 75.64%. Agreement on the 45,977 ordinary decisions rose from 72.59% to 75.05%. Correcting the replay order restored many missing pon labels, increasing the training count from 8,298 to 22,867. On 2,887 ordinary decisions where pon was legal, exact agreement rose from 79.04% to 91.34%. The joint policy accepted all 1,151 held-out win opportunities, missing the four ron and five tsumo declines recorded in the replays.

| Policy | Hand wins | Hand win rate | Deal-in rate | First places | First rate | Mean rank | Mean points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original, always take wins | 7,784 / 26,409 | 29.475% | 15.154% | 1,024 | 33.333% | 2.0000 | 35,000.0 |
| test.17 win head | 7,775 / 26,411 | 29.438% | 15.160% | 1,024 | 33.333% | 2.0000 | 34,981.3 |
| Joint from scratch | 7,634 / 26,027 | 29.331% | 16.249% | 902 | 29.362% | 2.0768 | 32,690.6 |

The first-place difference from either reference was −3.971 percentage points (paired 95% interval −5.404 to −2.441). The hand win rate difference was −0.144 points against the original (−0.631 to +0.345) and −0.107 against the win head (−0.599 to +0.381). Relative to the original the deal-in rate increased by 1.095 points (+0.595 to +1.596). Mean rank worsened by 0.0768 (+0.0505 to +0.1022). The original control always has exactly one first, second and third per seed because all three seats are counted.

The joint policy called pon 69.23 times per 100 hands versus 20.47 in the control. Riichi frequency fell from 31.19% to 21.06%. It declined no ron and one tsumo. A follow-up replay with the same weights and forced wins changed the final score of that game from 9,100 to 4,600 without changing the third-place finish. The evaluation combines replay corrections and training on win opportunities, so it cannot isolate their individual effects. This candidate remains separate from the app weights.

## Sanma self-play reinforcement learning

The experiment starts with the corrected joint model above. The original bundled `sanma.onnx` is a fixed opponent and contributes no training examples or parameters. [train_selfplay.py](training/train_selfplay.py) checks the starting ONNX digest, restores the network and adds 16 trainable logit coefficients initialized to zero. All 23,400 original parameters participate in the updates. The extra terms combine public v5 features for discards, riichi, North, pon and kan. The original neural heads still score all actions including ron and tsumo. Neither the self-play agents nor the evaluated challengers use a rule forcing wins.

### Generating experience

[trajectory_arena.py](training/trajectory_arena.py) instruments a **separate** build of the pinned arena. It tags each batched observation with the game slot, hand counter and secondary kan selection flag. These identifiers are used for reward alignment only. The evaluation build contains no training hooks. The actors have no access to opponents' concealed hands, future tiles or results. [selfplay.py](training/selfplay.py) checks game identifiers, seat assignments, rankings and point conservation. A repeated dealer hand has a new counter. Secondary kan choices and forced actions use greedy play and do not become independent policy samples. A pending three-riichi draw can cause the simulator to request a decision that it will never settle. The trainer omits these requests.

At each of 32 updates all three seats sample from the same current policy in 64 new hanchans. Training uses seeds 100000 through 102047 and key 51015. Temperature is 0.75 for updates 1–16, 0.60 for 17–32 and 1.0 for all win offers. The policy can pass on ron or select another legal action on tsumo. Samples from the first 128 training seeds were also used in a pipeline check before training. They enter the actual optimizer once per scheduled pass.

For each hand, compute point changes from consecutive start scores, or the final score for the last hand. This includes riichi deposits and unclaimed sticks awarded at game end. Use placement utility +1 for first, 0 for second and −0.7 for third. The shaped reward is the sum of the following terms.

- Net point change divided by 8,000, clipped to [−3, 3].
- +0.26 on a hand win and −0.14 on a deal-in. A double ron counts once for the discarder.
- 0.28 times the change in placement utility across this hand.
- 0.15 times the difference between final placement utility and placement utility at the start of this hand.

The return adds 0.18 times the next hand's return. A ridge regression baseline predicts returns from current public observations and legal actions. Each half of the games supplies the baseline for the other half, keeping all players and hands from the same game together. Advantages are scaled by their standard deviation and clipped at ±4. This value fit is only used during training.

The clipped PPO objective uses a probability ratio interval of [0.82, 1.18], with a 0.035 penalty on KL divergence from the fixed starting policy at the same temperature. Each new batch gets three shuffled passes with minibatches of at most 1,024 decisions. The AdamW learning rates for the network and extra coefficients start at 0.00011 and 0.017, respectively. Multipliers are 1, 0.55 and 0.30 for the first 16, next eight and last eight updates. The gradient norm limit is 1. The trainer checks recorded ONNX action log probabilities against the current PyTorch weights before every update, with a tolerance of 0.001. It saves an optimizer and RNG checkpoint for resumption. The simulator, optimizer and value fit stay off the device.

### Reproducing training and evaluation

Use the environment in **Reproduce the historical ten-epoch sanma policy** and the corrected data directory from **Joint training on corrected sanma replays**. Make a new experiment directory and copy the exact joint ONNX from that run or the experiment bundle. The training copy must have its own build target. The optional shanten cache from the experiment bundle memoizes a pure calculation. The commands below can also run without it.

```sh
experiment="$work/selfplay"
mkdir -p "$experiment"
cp "$run/joint.onnx" "$experiment/joint.onnx"
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python3 mortal/training/cached_arena.py "$work/port" "$work/ppo-train"
python3 mortal/training/trajectory_arena.py "$work/ppo-train"
PYTHONPATH="$work/ppo-train" python3 mortal/training/train_selfplay.py "$experiment/joint.onnx" "$experiment/ppo"
export PYTHONPATH="$work/cache"
python3 mortal/training/evaluate_selfplay.py "$experiment" screen
python3 mortal/training/evaluate_selfplay.py "$experiment" final
python3 mortal/training/check_selfplay.py "$experiment" "$run/data" > "$experiment/holdout.json"
```

[evaluate_selfplay.py](training/evaluate_selfplay.py) uses deterministic legal argmax and fresh seed ranges. It screens steps 8, 16, 24 and 32 on seeds 200000–200127, prioritizing first-place rate and breaking ties by lower mean rank, higher points, then earlier step. The joint starting point is reported separately. The single selected checkpoint then faces the two fixed original opponents on seeds 300000–301023. Each seed has one original-only control game with all three seats counted and three more games per challenger, rotating the challenger through each seat. Both stages use key 51015. The original control always accepts wins. We use the same comparison code and 10,000 paired seed resamples as in the joint experiment. The two alternative policies each play the original opponents. Their paired comparison estimates the effect of switching the challenger in this setup.

### Self-play results

The 32 updates covered 2,048 hanchans, 17,413 hands and 669,414 policy decisions. Sampling differed from greedy play on 105,520 decisions. All 14 original parameter tensors and the new coefficient vector changed. The largest absolute difference between a recorded action log probability and its pre-update reconstruction was 0.00000334. All four exported candidates passed the native Linux interface checks and 96 PyTorch versus ONNX comparisons each.

The 2,048-hanchan screen gave 115, 109, 120 and 117 firsts out of 384 seat outcomes for steps 8, 16, 24 and 32. Step 24 therefore advanced to the independent evaluation. Its ONNX SHA-256 is `7a9fa51b834a15431cc123e8f174b68121e60c31ab94d11681d58fb8037bcde0`.

| Independent evaluation | Firsts / 3,072 | First rate | Hand wins | Hand win rate | Deal-in rate | Mean rank | Mean points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 1,024 | 33.333% | 7,826 / 26,241 | 29.824% | 15.308% | 2.0000 | 35,000.0 |
| Corrected joint before PPO | 898 | 29.232% | 7,575 / 26,158 | 28.959% | 16.630% | 2.0859 | 32,422.6 |
| PPO step 24 | 923 | 30.046% | 7,529 / 26,086 | 28.862% | 16.672% | 2.0736 | 32,829.6 |

Over 7,168 independent evaluation hanchans, step 24 trailed the original by 3.288 percentage points in first-place rate (paired 95% interval −4.818 to −1.758) and 0.961 points in hand win rate (−1.492 to −0.429). The deal-in rate increased by 1.364 points (+0.852 to +1.874). Relative to the corrected joint starting policy, the first-place difference was +0.814 points (−0.749 to +2.311) and the hand win difference was −0.096 points (−0.539 to +0.320). The data do not establish an improvement over the starting policy. The app keeps its original weights.

Step 24 accepted every win in the independent evaluation. The simulator settled 3,883 ron and 3,646 tsumo wins. Compared with the starting policy, riichi frequency rose from 20.75% to 26.20% and pon frequency changed from 70.03 to 70.79 calls per 100 hands. The original called pon 20.77 times per 100 hands. [check_selfplay.py](training/check_selfplay.py) found 2,716 changed choices on the 47,128 corrected held-out examples. All 1,151 held-out wins were still accepted, including nine that the recorded players declined. This single training run and opponent pool cannot establish the effects of individual actions or predict human-table performance.

## Sanma PPO with mixed opponents

[train_league.py](training/train_league.py) continues from the **selected step 24** of the self-play experiment. It checks the pool's ONNX hashes and verifies the PyTorch checkpoint against the step 24 ONNX before training. The optimizer is new. All 23,416 parameters are updated. No opponent weights are averaged into the learner. This experiment changes the opponent distribution, rewards and regularization together. It cannot isolate their individual effects.

### Opponent schedule and training

[league.py](training/league.py) schedules 16 updates, each containing four groups of 16 complete hanchans. The seed range is 400000–401023 with key 51015. The three-way simulator permutes player assignments. The current learner samples legal actions. Frozen players take greedy actions. The original opponent always accepts a win. Only the current policy produces training samples or receives gradients.

| Players at one table | Hanchans per update | Learner seat results per update |
| --- | ---: | ---: |
| Learner and two original opponents | 16 | 16 |
| Two independent learners and a historical opponent | 16 | 32 |
| Learner, original opponent and historical opponent | 16 | 16 |
| Two independent learners and an original opponent | 16 | 32 |

The history pool rotates through the corrected joint policy and self-play steps 8, 16, 24 and 32. Starting with the fifth update, every second update in the two-learner historical group uses the most recent **completed** four-update snapshot. There are 1,024 training hanchans with 1,536 learner seats. The first two groups and the last two groups form the two value-estimation folds, with 48 learner seats each. Each seat within a given game stays in the same fold.

The return includes clipped hand point changes in units of 8,000, +0.30 on wins, −0.46 on dealing in and an additional −0.24 if the hand was lost to a player whose riichi had been accepted. A double ron can trigger each penalty at most once. Placement utility is +1 for first, 0 for second and −0.9 for third. The reward adds 0.58 times the hand's change in utility and 0.34 times the change from this hand's initial placement to final placement. Each return includes 0.25 times the next hand's return.

For a legal pon opportunity with **no** legal win, replace the usual anchor penalty with forward KL from the original model's soft action probabilities to the learner's. Both use the same observation, mask and temperature. PPO still uses the learner's sampled action and return on these rows. This term does not impose a call quota. For every other decision, including ron and tsumo, use the previous self-play objective with step 24 as the fixed anchor. The exported model runs alone.

PPO uses the previous clipping interval and cross-fitted value baseline. Three passes per update use minibatches of up to 1,024 examples. Initial learning rates are 0.00019 for the network and 0.030 for the 16 coefficients. Gradient norm is clipped at 1.

| Updates | Rate multiplier | Temperature for non-win choices | Pon guidance coefficient |
| --- | ---: | ---: | ---: |
| 1–8 | 1.00 | 0.75 | 0.42 |
| 9–12 | 0.65 | 0.60 | 0.24 |
| 13–16 | 0.40 | 0.60 | 0.10 |

Win offers use temperature 1 during training. Every round compares the recorded sampled log probabilities with the current network before optimization and checks the exported ONNX against PyTorch. The training-only scene indices never enter the model input.

### Reproduce the experiment

Prepare the Python dependencies, two simulator builds and corrected validation data as described under **Sanma self-play reinforcement learning**. The complete experiment bundle supplies the exact `pool/` directory, including step 24 in both PyTorch and ONNX formats. From the project root, use a new experiment directory.

```sh
league="$work/league"
mkdir -p "$league"
cp -R ../experiment/pool "$league/"
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
PYTHONPATH="$work/ppo-train" python3 mortal/training/train_league.py "$league"
export PYTHONPATH="$work/cache"
python3 mortal/training/evaluate_league.py "$league" screen
python3 mortal/training/evaluate_league.py "$league" final
python3 mortal/training/check_selfplay.py --league "$league" "$run/data" > "$league/holdout.json"
```

[evaluate_league.py](training/evaluate_league.py) compares rounds 4, 8, 12 and 16 on 96 fresh seeds (500000–500095). Selection prioritizes more first places, then lower mean rank, more points and the earlier checkpoint. The single selected policy goes to the independent 512-seed test (600000–600511). Neither evaluation samples actions. The original-only control game supplies all three seat outcomes. Each challenger plays one hanchan per seat against two original opponents. This gives 1,536 screening hanchans and 3,584 independent test hanchans. As before, each interval uses 10,000 paired bootstrap resamples of whole starting seeds, keeping the seats together.

Detailed results include hands with at least one opposing accepted riichi, deal-ins to such players, gross points received from wins, and points charged on deal-ins. Two simultaneous winners can create two payments but only one deal-in. These hand-level counters are separate from net score changes, which also include riichi deposits, exhaustive draws and other payments. The paired rate of dealing into riichi uses **all** seat-hands. The descriptive conditional rate uses only hands with an opposing accepted riichi, including games where the observed player had already declared.

### Mixed-opponent results

Training covered 1,024 hanchans and 8,580 hands. The learner supplied 159,898 decisions across 1,536 seats. On the screening walls, rounds 4, 8, 12 and 16 finished first 103, 96, 101, 100 times respectively out of 288 seat outcomes each. Round **4** advanced. Its ONNX SHA-256 is `10d67677b2ca4538add82ecd8d2034965f27d53733c1023f265505e0013e7ba0`.

The table below uses the independent 512-seed test only. Each policy has 1,536 seat outcomes. The original plays all seats in the control games, so exactly one third finish first. Both challengers play against two originals on matched starting walls. They do not play against each other directly.

| Policy | Firsts | First | Mean rank | Mean points | Win | Deal-in | Deal-in to riichi | Pon per 100 hands | Riichi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 512 | 33.33% | 2.0000 | 35,000.0 | 29.45% | 14.68% | 6.95% | 21.11 | 31.40% |
| Self-play 24 | 470 | 30.60% | 2.0658 | 32,825.7 | 28.72% | 15.97% | 8.08% | 69.62 | 27.00% |
| Mixed 4 | 487 | 31.71% | 2.0449 | 34,207.7 | 28.22% | 14.88% | 7.05% | 25.08 | 37.97% |

The entries below give mixed minus reference in percentage points with two-sided 95% paired intervals. First and last use seat outcomes. Win, deal-in and deal-in to riichi use all hands played by the measured seats.

| Reference | First | Win | Deal-in | Deal-in to riichi | Last |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | -1.63 [-3.58, +0.33] | -1.23 [-1.88, -0.59] | +0.20 [-0.44, +0.86] | +0.10 [-0.35, +0.55] | +2.86 [+0.78, +4.88] |
| Self-play 24 | +1.11 [-1.56, +3.78] | -0.50 [-1.28, +0.27] | -1.09 [-1.78, -0.41] | -1.03 [-1.55, -0.53] | -0.98 [-3.65, +1.82] |

Round 4 declined 0 of 1,847 ron opportunities and 0 of 1,911 tsumo opportunities. The simulator emitted 3 accepted tsumo prompts that did not settle. Only settlements count as wins. Across the same 47,128 held-out actions, the selected policy changed 2,232 actions compared with step 24. It chose pon 596 times out of 2,887 offers without a legal win, versus 1,258 for step 24. Action agreement measures imitation and is separate from the arena results.

Keep the original policy for general play. Round 4 finished first 17 more times than step 24 and 25 fewer times than the original. Both first-place intervals include zero. Relative to step 24, mean final points rose by 1,382 (95% paired interval +278 to +2,490) and the deal-in rate fell. Relative to the original, round 4 won fewer hands, finished last more often and had a worse mean rank. Its ron rate was 0.90 percentage points lower (95% interval −1.47 to −0.32). No win offer was declined on the test walls, so these results provide no evidence of beneficial strategic passes.

The intervals describe variation across these starting walls with fixed weights and opponents. They do not capture training randomness or performance against human players. No bundled weight or runtime setting was changed. The test.17 app uses an additional policy only when a win is legal, whereas the experiment evaluates the candidate on every turn.

## Sanma PPO for riichi, wait quality and pon

[train_attack.py](training/train_attack.py) continues from the selected mixed-opponent round 4. It checks the previous PyTorch and ONNX digests, restores the learned parameters and verifies the outputs before the first update. The policy adds twelve zero-initialized coefficients, giving 23,428 trainable parameters. All parameter groups are optimized. The exported graph retains the v5 observation, legal mask and 44 action scores. It makes decisions on all turns, including ron and tsumo.

### Policy and training

The new terms couple legal tenpai discards with the number of unseen waiting tiles, the encoder's unconditional ron flag, and its estimated value. Riichi scoring can use the best available wait width, whether a discard permits dama with yaku, other players' accepted riichi and estimated hand value. Pon scoring can use expected value, proximity to tenpai under pressure, and whether the offered tile is dora. The wait count uses publicly visible tiles. It cannot tell which unseen tiles remain in the live wall.

[attack.py](training/attack.py) uses seeds 700000–700767 with key 51015. Each of twelve updates has 64 hanchans. The four lineups from the previous mixed experiment each contribute 16. Frozen history rotates through mixed rounds 4 and 16 and self-play step 24. The second group also uses a completed in-run checkpoint on updates 5, 7, 9 and 11. As before, only learner seats participate in the update. They sample non-win decisions at temperature 0.70 in updates 1–8 and 0.58 in updates 9–12. Win offers use temperature 1.

The previous return retains its point, deal-in, placement and discount terms. A win now adds 0.40, plus 0.35 for ron. Use the realized result for each seat. For a legal ready discard, compute a local advantage adjustment from 0.18 times the unseen copies divided by eight (capped at one) plus 0.11 if the discard allows unconditional ron before declaring riichi. Subtract its mean under the behavior policy conditional on the ready discards. The adjustment only distinguishes discards that reach or retain tenpai. Red and regular fives share tile features. No such adjustment applies to a legal win or to special actions.

Weight the sampled advantage by 1.8 for riichi decisions, 1.5 for pon opportunities, 1.25 for other available tenpai discards and 1 otherwise. The forward KL reference is the original policy for decisions with no legal win, using coefficients 0.85, 0.55, 0.55 and 0.28, respectively. Scale these coefficients by 1, 0.75 and 0.55 for successive four-update blocks. Win offers keep the previous 0.035 penalty against the initial round 4 model. No teacher is required at inference. The same cross-fitted baseline, PPO clipping, batch size and three optimization passes apply. AdamW starts at 0.00024 for the network and 0.019 for the two coefficient vectors, multiplied by 1, 0.70 and 0.45 across blocks.

### Reproduction

Use the Python dependencies, corrected validation data and separate simulator builds from the preceding self-play instructions. From the project root, copy the input pool from the supplied experiment bundle into a fresh directory.

```sh
attack="$work/attack"
mkdir -p "$attack"
cp -R ../experiment/pool "$attack/"
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
PYTHONPATH="$work/ppo-train" python3 mortal/training/train_attack.py "$attack"
export PYTHONPATH="$work/cache"
python3 mortal/training/evaluate_attack.py "$attack" screen
python3 mortal/training/evaluate_attack.py "$attack" final
# The follow-up requires the exact selected ONNX supplied with the bundle.
python3 mortal/training/evaluate_attack.py "$attack" repeat
python3 mortal/training/check_selfplay.py --attack "$attack" "$run/data" > "$attack/holdout.json"
```

[evaluate_attack.py](training/evaluate_attack.py) screens updates 4, 8 and 12 on 96 seeds (800000–800095). First-place rate determines selection. Ties favor better mean rank, higher mean points and an earlier update. Only that checkpoint, the previous mixed model and the original are evaluated on the separate 512 seeds (900000–900511). Each seed requires one all-original game and three games per challenger, one per seat against two original opponents. There are 1,248 screening hanchans and 3,584 independent evaluation hanchans. Policy choices are greedy during evaluation. The original is forced to accept wins, while both trained models decide autonomously.

After inspecting the primary test, we fixed round 8 by its exact ONNX SHA-256 and scheduled one further comparison against the original on 512 additional seeds (1000000–1000511). No training or reselection occurred. This follow-up has 2,048 hanchans and is reported separately. If retraining produces different bytes, use the supplied `experiment` directory to reproduce this comparison or copy its `pool`, `run`, `screen` and `final` folders to a new root and run the repeat command there.

[attack_stats.py](training/attack_stats.py) tracks decisions before the actual game results are known. Dama availability requires a legal riichi option, no immediate win and at least one discard with the encoder's unconditional yaku flag. A direct discard with that flag counts as dama. Draws can present repeated decisions, and other choices such as North extraction remain possible. Settled ron without riichi also includes open hands. Pon-hand counts record the measured player once per hand even with multiple calls. A double ron produces one deal-in per payer.

The main comparison resamples whole paired seed groups 10,000 times. Additional decision counters are available per batch of eight seeds, so the supplementary ratios use 10,000 paired resamples of those batches. All ratios are recomputed with the applicable denominators. These are descriptive comparisons. Later decisions and opportunities depend on earlier play. Intervals cover starting-wall variation for fixed models, with no adjustment for multiple secondary outcomes. Simultaneous changes to the training objective and features prevent attribution to any single change.

### Attack training results

The training run covered 768 hanchans, 6,643 hands and 123,580 sampled decisions. There were 5,006 opportunities to choose between riichi and dama with yaku. The local advantage changed for 3,383 selected discards. On the screening walls, rounds 4, 8 and 12 finished first 98, 102, 99 times respectively out of 288 seat outcomes each. The selected round was **8**, ONNX SHA-256 `add3d1f235d3694d075f671553c54929231db72a1e5153028a472aac5e6013b0`.

The independent test used 1,536 seat outcomes per model. The original controls all seats of the reference games, so its first-place rate is exactly one third.

| Policy | Firsts | First | Mean rank | Mean points | Win | Ron | Tsumo | Deal-in | Riichi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 512 | 33.33% | 2.0000 | 35,000.0 | 29.63% | 15.83% | 13.80% | 15.69% | 31.22% |
| Mixed 4 | 524 | 34.11% | 2.0000 | 34,962.1 | 28.84% | 14.70% | 14.14% | 15.37% | 37.72% |
| Attack 8 | 547 | 35.61% | 1.9648 | 36,048.7 | 30.67% | 15.78% | 14.89% | 15.90% | 33.01% |

Attack minus reference in percentage points with two-sided 95% paired intervals. First and last use seat outcomes. Hand rates include draws.

| Reference | First | Win | Ron | Deal-in | Last |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | +2.28 [+0.26, +4.36] | +1.04 [+0.40, +1.68] | -0.05 [-0.68, +0.57] | +0.21 [-0.40, +0.84] | -1.24 [-3.26, +0.72] |
| Mixed 4 | +1.50 [-1.11, +4.17] | +1.84 [+1.13, +2.56] | +1.09 [+0.48, +1.71] | +0.53 [-0.11, +1.18] | -2.02 [-4.62, +0.52] |

The first three measures below condition on a choice between riichi and at least one yaku-bearing dama discard. Other legal choices can also be available. Mean unseen copies covers ready discards with a populated wait table. The last two rates condition on hands in which the measured player made at least one pon.

| Policy | Riichi / choices | Riichi | Dama | Unseen copies | Pon hands | Won after pon | Dealt in after pon |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 2,174 / 8,331 | 26.10% | 68.92% | 4.84 | 2,155 | 43.62% | 15.68% |
| Mixed 4 | 2,873 / 5,322 | 53.98% | 41.21% | 4.95 | 2,745 | 35.63% | 15.45% |
| Attack 8 | 2,422 / 6,930 | 34.95% | 60.16% | 4.97 | 2,513 | 43.61% | 16.55% |

The selected policy declined 0 of 2,046 ron offers and 0 of 1,933 tsumo offers. There were 3 additional tsumo prompts without a settlement. Across the 47,128 held-out decisions, 3,568 actions changed relative to mixed round 4. The three policies faced the same 2,301 riichi decisions with a yaku-bearing dama alternative. They chose riichi 620, 949 and 712 times in table order.

### Follow-up against the original

A separate repeat using the same frozen ONNX produced 526 first places from 1,536 measured outcomes. Intervals below use paired seeds from this repeat alone. Rate differences use percentage points.

| Metric | Original | Attack 8 | Difference with 95% interval |
| --- | ---: | ---: | ---: |
| First | 33.33% | 34.24% | +0.91 [-1.04, +2.86] |
| Mean rank | 2.0000 | 1.9818 | -0.0182 [-0.0514, +0.0156] |
| Mean points | 35,000.00 | 35,494.76 | +494.76 [-345.52, +1323.69] |
| Win | 29.70% | 29.97% | +0.27 [-0.35, +0.89] |
| Ron | 15.40% | 15.47% | +0.07 [-0.49, +0.64] |
| Tsumo | 14.30% | 14.50% | +0.20 [-0.35, +0.76] |
| Deal-in | 15.21% | 15.10% | -0.10 [-0.72, +0.51] |

Round 8 finished first more often than the original in both samples. The primary 95% interval excluded zero and the follow-up interval included zero. Its advantage over the previous mixed model in first-place rate was also uncertain. In the primary test it won more hands and earned ron more often than the mixed model, but its rate of dealing into an accepted riichi rose by 0.71 percentage points (95% interval +0.24 to +1.19). It accepted all legal win prompts in both tests. Retain round 8 as a candidate. These results do not establish a consistent first-place advantage across samples or the value of declining a win.

The app and bundled weights were left unchanged. These are offline simulator results. The optional test.17 auxiliary policy runs only on win prompts, so substituting that file alone cannot reproduce an all-turn evaluation.

## Sanma decisions under opposing riichi

This continuation starts at [attack round 8](training/train_attack.py) with ONNX SHA-256 `add3d1f235d3694d075f671553c54929231db72a1e5153028a472aac5e6013b0`. The experiment compares it against a frozen copy with an additional trainable head. Both versions use a single exported ONNX, v5 observations and 44 legal action scores. No runtime setting or bundled weight is changed.

### Policy

[pressure.py](training/pressure.py) restricts exploration to multiple legal choices after at least one opponent has an accepted riichi. Exclude win offers, the player's own declared or accepted riichi and auxiliary kan selection. The same gate applies in the exported policy. Opposing declarations that have not been accepted do not trigger the gate. The 23,428 original parameters remain frozen, including the attack coefficients. The new [head](training/train_pressure.py) has 16 inputs, 24 hidden units, 14 outputs and 758 parameters. Its output layer starts at zero. During training only this head is updated.

Inputs include visible discards, recency, pressure from two riichi opponents, the player's shanten, the remaining wall fraction, relative scores, dora, hand value and the number of unseen waiting tiles. For each tile, distinguish discards seen in every active riichi player's river from those seen in just one. Strictly later river entries and suji contribute separate features. Neither is treated as a mandatory discard. A learned offset modifies tile, riichi and pon scores. Red and regular copies get the same offset. The existing policy decides between the updated legal actions. No hand of an opponent or future draw is an input.

### PPO continuation

There are twelve updates, each with four groups of 16 hanchans and 96 learner seats. Training uses seeds 1100000–1100767 and key 51015. The original policy, attack rounds 8 and 12, mixed round 4, completed push/fold snapshots and other learner seats supply the opposition. The four lineups follow the preceding mixed experiment. Only decisions that pass the gate are sampled or used to train. All other actions are greedy. The learner samples at temperature 1 in updates 1–8 and 0.78 in updates 9–12.

Retain the reward of the attack experiment. Add 0.18 for a settled hand win after an opponent's accepted riichi and subtract an additional 0.40 for dealing into an accepted riichi. Count a double ron as one deal-in. Point returns still include the actual loss to both players. Use the same cross-fitted value baseline and clipped PPO surrogate. Each update has four passes with at most 384 examples per minibatch. AdamW uses learning rates 0.009, 0.005 and 0.0025 in consecutive four-update blocks, weight decay 0.002 and gradient norm clipping at 1.

The loss also uses a 0.085 KL penalty against the starting policy and a training-only forward KL term scaled by 0.44, 0.26 and 0.14 across the same blocks. The latter uses a soft target computed from the starting logits and public observations. It increases the relative value of safety on slow or cheap hands while giving credit for retaining tenpai, wait quality and value. Exact coefficients are in `prior` in [train_pressure.py](training/train_pressure.py). These changes were tested together. The experiment does not isolate the causal contribution of any one feature.

### Evaluation and reproduction

Use the two separate arena builds and corrected data described in the preceding self-play instructions. The experiment archive supplies the exact input pool. From the project root, prepare a new directory.

```sh
pressure="$work/pressure"
mkdir -p "$pressure"
cp -R ../experiment/pool "$pressure/"
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
PYTHONPATH="$work/ppo-train" python3 mortal/training/train_pressure.py "$pressure"
export PYTHONPATH="$work/cache"
python3 mortal/training/evaluate_pressure.py "$pressure" screen
python3 mortal/training/evaluate_pressure.py "$pressure" final
python3 mortal/training/check_pressure.py "$pressure" "$run/data" > "$pressure/holdout.json"
```

[evaluate_pressure.py](training/evaluate_pressure.py) screens updates 4, 8 and 12 on 96 seeds (1200000–1200095) against the attack reference. Each of the four policies plays three hanchans per seed. Select the new checkpoint with the most first places, then better mean rank, higher mean points and the earlier update. No model changes follow screening. The independent test uses seeds 1300000–1301023 and key 51015. The reference and selected policy each rotate through every seat against two original opponents. They play 3,072 hanchans each. Each matched comparison has the same initial wall and seat, but later actions and draws can diverge.

Both evaluated policies decide whether to accept a win. The two original opponents always accept. First-place rate is the primary outcome. Use 10,000 paired bootstrap resamples of whole seeds, preserving the three seats. The two 512-seed halves are descriptive slices of the single test. For [additional metrics](training/pressure_stats.py), resample whole paired eight-seed blocks and recompute the denominators. Split exposure by whether the measured player was already locked in at the first opposing accepted riichi. Later chases stay in the initially unlocked group. The direct river metric requires a choice of discards, an actual tile discard and a tile already in every active opposing riichi river. Other discards are not necessarily dangerous.

The archive includes individual seat results, decision counters, the reconstruction scripts, the 150-game holdout audit and a first-divergence replay of the first eight test seeds. Its `audit.py` needs only NumPy and the accompanying source. `replay.py` additionally requires the arena. Intervals describe variation across these starting walls with fixed policies. There is no correction for multiple secondary metrics. Conditional comparisons may reflect changes in the opportunities encountered. Offline results do not establish performance against human players.

### Opposing riichi results

Training produced 22,468 eligible decisions over 6,513 hands, including 1,758 decisions against two accepted riichi declarations. On the screening walls, candidates 4, 8 and 12 finished first 104, 109, 104 times respectively out of 288 hanchans each. Push/fold round **8** advanced. Its ONNX SHA-256 is `72ae8b7ffed4c2ad68ce9e26ed784a392733c8c3565738d82f0e4ce127820e24`.

The results below cover the independent comparison only. Attack 8 finished first 1,052 times and the selected challenger 1,046 times. Differences are challenger minus attack 8. Rate differences use percentage points.

| Metric | Attack 8 | Push/fold 8 | Difference | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| First | 34.24% | 34.05% | -0.20 | -1.07 to +0.72 |
| Last | 32.36% | 31.74% | -0.62 | -1.60 to +0.39 |
| Mean rank | 1.9811 | 1.9769 | -0.0042 | -0.0195 to +0.0111 |
| Mean points | 35,607.6 | 35,762.9 | +155.2 | -202.8 to +506.7 |
| Hand win | 29.95% | 29.84% | -0.11 | -0.35 to +0.13 |
| Ron | 15.52% | 15.31% | -0.20 | -0.39 to -0.02 |
| Tsumo | 14.43% | 14.53% | +0.09 | -0.09 to +0.27 |
| Deal-in | 15.25% | 14.35% | -0.90 | -1.14 to -0.66 |
| Deal-in to riichi per hand | 7.50% | 6.72% | -0.77 | -0.97 to -0.58 |

The following diagnostics use conditional denominators. An unlocked hand starts its exposure before the measured player's own riichi is accepted. Each later chase remains part of that group. River rates use eligible tile discards where a direct river option was available.

| Metric | Attack 8 | Push/fold 8 | Difference | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Win when initially unlocked | 14.87% | 14.21% | -0.66 | -1.01 to -0.30 |
| Deal-in to riichi when initially unlocked | 13.57% | 11.84% | -1.72 | -2.11 to -1.35 |
| Deal-in to riichi when already locked | 19.38% | 19.57% | +0.19 | -0.48 to +0.87 |
| Deal-in to riichi conditional on exposure | 14.34% | 12.86% | -1.49 | -1.83 to -1.14 |
| Direct river discard | 63.03% | 70.02% | +6.99 | +6.54 to +7.45 |
| Direct river discard at 0–1 shanten | 57.42% | 62.70% | +5.28 | +4.73 to +5.81 |
| Direct river discard at 2+ shanten | 71.30% | 80.20% | +8.90 | +8.18 to +9.66 |
| Chase when offered | 30.42% | 20.88% | -9.54 | -10.58 to -8.49 |
| Pon when offered | 4.93% | 2.21% | -2.71 | -3.23 to -2.20 |

The selected checkpoint changed 588 of 7,208 eligible held-out actions and zero of 39,920 ineligible actions. Among 5,087 identical decisions with a direct river option and multiple legal discards where both versions chose a discard, 323 switched to a direct river tile and 8 moved away from one. Of the 323, 81 also switched from preserving or improving shanten to losing progress, including 64 at one shanten. This describes action changes only.

The Linux host check used ten fixtures per policy including one or two opposing declarations, a chase and a legal win under pressure. No on-device Android test was performed.

The challenger gained 105 first places and lost 111. The paired interval for first place includes zero, as do the intervals for mean rank, last place and win rate across all hands. Deal-ins declined both overall and against riichi. When opponents declared first, the challenger also won fewer hands as a proportion of that group. It chased less often and chose more direct river discards. These observations do not establish which decision caused the changes in rank. Retain attack 8 as the first-place reference. A future comparison could test a less defensive response at one shanten and on valuable tenpai hands with good waits.

## Sanma selective attacks after opposing riichi

This continuation starts from **push08** (the previous opposing-riichi policy) and compares with both **attack08** (the original attack round 8) and push08. No model in the app was replaced. The new policy exports to a single v5 ONNX with 44 action scores.

### Learning and safety constraints

[BalanceNet](training/train_balance.py) freezes all 24,186 push08 parameters and adds 403 trainable parameters in a 16–20–3 MLP with a zero-initialized final layer. The [rollout filter](training/balance.py) and exported model require one accepted opposing riichi, zero or one shanten, no self riichi declaration or acceptance and at least two legal options restricted to discards and riichi. Win offers, North extraction, calls, kan selection, slower hands and two accepted opposing riichi retain the starter scores for identical observations. A different earlier action can still change later opportunities.

The three bounded, nonnegative corrections can increase the relative score of the following options.

* For one shanten, give all legal discards that keep or improve shanten a common bonus up to 0.94, scaled by turn and unseen acceptance. This retains their existing safety ordering apart from the separate tenpai bonus.
* For each worthwhile tenpai discard, add up to 1.12 depending on live copies, conditional value, relative EV and whether a silent hand can win by ron. An action that loses progress receives no bonus.
* Give a legal chase up to 2.40 only with a high-value or wide tenpai option. Reduce the opportunity for this bonus in furiten or with a high-value dama option. The follow-up tile choice after declaring riichi uses push08 because the correction excludes declared hands.

A wide wait means at least five unseen winning copies in the first acceptance table. That implies multiple tile types, though not necessarily a conventional two-sided wait. A high-value wait needs a live copy and estimated points conditional on winning of at least 8,000. This proxy uses the v5 maximum EV (plane 658 scaled by 30,000) times relative EV (763) divided by win probability (746). Require at least 8/255 probability before dividing and evaluate thresholds on the same quantized inputs as the export. The bonus for a discard that has both attributes requires them on that same tile. These are single-player estimates from public information. Unseen copies include tiles that may be held by opponents or in the dead wall. The pinned port approximates remaining draws using four-tile cycles even for sanma. The same encoder and estimates were used across all arms.

### Training and selection

Use the separate training and evaluation arena builds described above. Run twelve PPO updates from 768 new hanchans (seeds 1400000–1400767, key 51015), with four groups of 16 per update and 96 learner seats. The opponent pool includes the original, attack08, push08, round04, earlier snapshots and other learner seats. Sample targeted decisions at temperature 0.94 through update 8 and 0.74 thereafter. Use greedy actions elsewhere. Keep the earlier point, rank, win and riichi deal-in rewards. For each targeted decision a centered local bonus with weight 0.15 supplements the cross-fitted advantage. Emphasis increases on high-value or wide tenpai and on opportunities to chase with these hands.

The clipped policy loss uses ratios 0.82–1.18, KL weight 0.09 to push08 and a forward KL target at strengths 0.66, 0.76 and 1.95 for the three corrections. Its loss weight decays through 0.68, 0.39 and 0.18 in four-round blocks. AdamW uses learning rates 0.012, 0.006 and 0.003, weight decay 0.002 and gradient clipping at 1. Use four passes in batches of at most 192. The experiment tests all changes together.

[Screen](training/evaluate_balance.py) updates 4, 8 and 12 against both references on 128 seeds (1500000–1500127). Each arm takes all three seats separately against two original opponents. The practical screening tolerances relative to push08 are 0.30 percentage points for overall deal-in and 0.55 for dealing into an accepted riichi given an opponent reached first. Choose the highest first-place rate within both limits. Break ties by better mean rank, then higher final points and earlier update. If none pass, minimize the larger proportional excess first. The limits approximate one third of the improvements observed in the preceding study. Their use in screening does not establish equivalent safety.

Test the locked winner with both references on 1,024 new seeds (1600000–1601023), 3,072 hanchans per policy. The primary comparison is first-place rate against attack08. There is only one new finalist. For whole-game metrics, resample paired seeds 10,000 times with all three seats together. For [action and exposure counts](training/balance_stats.py), resample 128 matched blocks of eight seeds 10,000 times, recomputing denominators. The exposure split uses first accepted opposing riichi per hand. Initially unlocked hands include subsequent chases. Multiple offers in one hand count separately in decision rates. No multiplicity adjustment was applied to the secondary diagnostics. Conditional opportunities may differ by policy. These offline comparisons do not establish performance against human players.

### Reproduction

Use a fresh output directory. The accompanying experiment archive contains the exact pool, all exports, candidate checkpoints, per-seat results, block counters and public histories up to the first differing move. The corrected held-out data and arena builds are described in the earlier joint training and self-play sections. From the project root run

```sh
balance="$work/balance"
mkdir -p "$balance"
cp -R ../experiment/pool "$balance/"
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
PYTHONPATH="$work/ppo-train" python3 mortal/training/train_balance.py "$balance"
export PYTHONPATH="$work/cache"
python3 mortal/training/evaluate_balance.py "$balance" screen
python3 mortal/training/evaluate_balance.py "$balance" final
python3 mortal/training/replay_balance.py "$balance"
python3 mortal/training/check_balance.py "$balance" "$run/data" > "$balance/holdout.json"
```

The independent [replay check](training/replay_balance.py) compares each push08 game with the finalist on the same seat and wall. It strips other hands, hidden draws and model metadata before reconstructing the first changed choice and re-evaluates both ONNX policies. Run it with `--verify` on the archived experiment directory to check the saved changes without the full game logs. The archive's `audit.py` reconstructs training checks, screening, paired intervals and conditional diagnostics with NumPy.

### Results of the selective continuation

Across 6,617 training hands the learner sampled 10,668 targeted decisions, including 8,095 at one shanten and 2,309 with a high-value or wide tenpai option. These categories overlap. Updates 4, 8 and 12 finished first 136, 134, 133 times respectively in screening (384 hanchans each). Update **4** advanced under the preselected safety and ranking rules. Its ONNX SHA-256 is `fa007c9aded81028a140598dc1a0c140bb934979f70e40f1b27c265e62fa6e1d`.

On independent walls the attack, push/fold and new policies finished first 1,074, 1,074, 1,071 times respectively. The new policy gained 104 first places and lost 107 relative to attack08. Both difference columns include paired 95% intervals. Rate differences are in percentage points.

| Metric | Attack 8 | Push/fold 8 | New 4 | New minus attack | New minus push/fold |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | 34.96% | 34.96% | 34.86% | -0.10 (-1.01 to +0.78) | -0.10 (-0.59 to +0.39) |
| Last | 32.78% | 31.67% | 32.13% | -0.65 (-1.60 to +0.29) | +0.46 (+0.00 to +0.91) |
| Mean rank | 1.9782 | 1.9671 | 1.9727 | -0.0055 (-0.0205 to +0.0094) | +0.0055 (-0.0023 to +0.0133) |
| Final points | 35,702.5 | 36,000.3 | 35,911.7 | +209.2 (-146.7 to +558.4) | -88.7 (-273.9 to +99.5) |
| Hand win | 30.08% | 29.94% | 29.95% | -0.13 (-0.38 to +0.10) | +0.01 (-0.09 to +0.13) |
| Deal-in | 14.99% | 14.24% | 14.47% | -0.52 (-0.75 to -0.29) | +0.23 (+0.11 to +0.35) |
| Deal-in to riichi per hand | 7.59% | 6.86% | 7.03% | -0.56 (-0.75 to -0.38) | +0.17 (+0.07 to +0.27) |
| Deal-in to riichi when initially unlocked | 13.83% | 12.21% | 12.57% | -1.26 (-1.64 to -0.89) | +0.36 (+0.15 to +0.58) |
| Win when initially unlocked | 14.61% | 13.94% | 14.05% | -0.56 (-0.88 to -0.24) | +0.11 (-0.06 to +0.28) |
| Retreat among one-shanten discards | 10.27% | 12.31% | 10.40% | +0.13 (-0.19 to +0.46) | -1.91 (-2.19 to -1.66) |
| Chase with a high-value option | 24.47% | 17.48% | 19.36% | -5.11 (-6.60 to -3.62) | +1.88 (+1.09 to +2.70) |
| Chase with a wide option | 60.34% | 49.33% | 58.87% | -1.47 (-4.19 to +1.41) | +9.54 (+7.41 to +11.69) |
| Chase with either option | 37.98% | 28.95% | 32.89% | -5.09 (-6.66 to -3.53) | +3.94 (+2.95 to +4.95) |
| Chase with both on the same discard | 47.98% | 40.68% | 49.84% | +1.87 (-2.76 to +6.61) | +9.17 (+6.19 to +12.39) |

On identical held-out decisions from 150 games the finalist changed 80 of 3,272 target actions and none of 43,856 excluded actions. The number of one-shanten retreats changed from 257 to 209. On 442 high-value or wide opportunities, chases changed from 128 to 151. Each candidate passed 192 ONNX comparisons and 13 host-side Java/JNI fixtures. No Android device test was performed.

Among 3,072 matched hanchans against push08, 522 first divergences were reproduced from public state. Of these, 101 added a chase, 84 skipped one, 337 switched from losing one-shanten progress to a non-retreating discard and 0 were other discard changes. The remainder had identical recorded seat results. Later actions and draws may differ, so these subsets describe the observed trajectories.

The new policy did not demonstrate a first-place gain over attack08. It lost less shanten and chased more often with valuable or wide waits compared with push08, with little difference in overall hand win rate. Both observed deal-in increases versus push08 fell within the screening tolerances, but their paired 95% upper bounds exceeded the thresholds. In the 101 games where the first divergence added a chase, hand wins rose from 24 to 28 and deal-ins from 12 to 24. Of those changes, 58 replaced a discard with a viable silent ron wait. Those counts are exploratory and sensitive to later decisions. Keep push08 as the reference for further training. A useful follow-up would condition the chase bonus on the alternative discard and the value of staying in dama.

## Sanma high-value chase versus dama

This experiment continues **push08** and compares the locked policy with both push08 and **attack08** (the original round 8). It leaves all bundled weights unchanged.

### Decision and data

[DamaNet](training/dama.py) freezes all 24,186 push08 parameters. A 30-input hidden layer with 16 tanh units and a scalar output adds 513 trainable parameters. Only action 37, riichi, can receive a correction. One opponent must have an accepted riichi. The learner must still be free, with only a discard or declaration available. Wins, North, other calls, multiple threats and post-declaration discards retain the base scores. The best quiet discard must permit non-furiten ron with yaku. The same tile including red identity must also be the preferred discard after declaring. The model reconstructs the post-declaration mask and changed v5 planes for this test. The archived decisions can be replayed using the actual encoder after declaring.

The value threshold is 8,000 estimated points for that discard. It uses the earlier quantized single-player EV and win-probability ratio with a minimum probability bin of 8/255. This is a proxy that can include riichi value and inherits the port's turn-count approximation. A qualifying hand may pay less in dama. Inputs cover unseen winning copies, win chance, tiles left, direct genbutsu, timing of other public discards, suji, visible counts, dora, safe reserves, dealer status, rank, score gaps, match stage, deposits and the original action margin. Unseen copies include opponents' hands and the dead wall.

The [collector](training/dama_cases.py) uses the **previous** push08 simulations on wall IDs 1600000–1601023. Of 3,846 legal quiet choices, 2,020 met the value threshold and 1,837 also preserved the discard. They came from 965 hands on 633 distinct seeds. The first 800 seed IDs supplied 1,390 training decisions from 743 hands. The remaining 224 supplied 447 development decisions from 222 hands. Every hand has one unit of weight, shared by its decisions.

The [training-only arena](training/dama_fork.rs) restores the public history against its source seed. It enforces the same initial discard in both branches. Each decision uses one original wall and 15 deterministic shuffles of the undrawn live wall with fixed opponents' hands and dead wall. Later choices revert to push08 against two original policies. Passing riichi this turn allows a later declaration. There were 29,392 paired continuations. Every unshuffled original choice matched the historical settlement, deposit count, wins, deal-ins and riichi acceptance. Agents receive only their ordinary public inputs. A simulation pair is one local comparison subject to the sampled hidden hands.

### Training and selection

[Training](training/train_dama.py) regresses the average paired advantage of chasing over dama with weighted smooth L1 loss and shrinkage. Hand utility includes the point change divided by 10,000 and clipped to ±4, plus 2.4 times first-place probability, minus 0.85 times last-place probability, plus 0.12 for a win and minus 0.30 for a deal-in. Use the actual placement at a terminal settlement and a score-based estimate with a shrinking temperature for unfinished games. Add 12 times the predicted advantage clipped to ±1.5 to the base riichi score. The correction can move a decision in either direction.

Training used seed 271224, AdamW, 12 epochs and batches of 128. The choice among epochs 4, 8 and 12 used maximum development utility, then smaller deal-in increase, then earlier epoch. The respective utility gains were +0.007664, +0.005627 and +0.003573. Epoch 4 changed the 50 original development chases to 66 by adding 21 and skipping 5. The locked model SHA-256 is `ad4c84d300bd035b6ebf64f6af9259f2f87796ca91b2c1fb1feba98e1aaf6e6c`.

On these same development states, replacing groups of new inputs with training means changed 11 decisions for risk, 10 for wait quality, 17 for placement and 7 for value. Groups share interactions. Replacing risk signals increased the development utility gain to +0.010049. This is a sensitivity diagnostic and does not establish the independent benefit of each group. It did not affect selection.

### Reproduction

From the project root use the pinned Python environment and cached Linux sanma build described above. The companion archive includes the fixed pool, packed public observations, paired outcomes and matched historical settlements, so retraining requires no game download. Use a fresh directory.

```sh
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
tr=mortal/training
dama="$work/dama"
mkdir -p "$dama"
cp -R ../experiment/pool "$dama/"
cp ../experiment/cases.json.gz ../experiment/cases.npy ../experiment/branches.npz ../experiment/historical.npy "$dama/"
export PYTHONPATH="$work/cache"
python3 "$tr/dama_reconcile.py" "$dama"
python3 "$tr/train_dama.py" "$dama"
python3 "$tr/dama_sensitivity.py" "$dama" > "$dama/sensitivity.json"
python3 "$tr/evaluate_dama.py" "$dama"
python3 "$tr/replay_balance.py" "$dama"
python3 "$tr/analyze_dama.py" "$dama"
python3 "$tr/check_dama.py" "$dama" "$run/data" > "$dama/holdout.json"
python3 "$tr/dama_arena.py" "$work/cache" "$work/dama-arena"
PYTHONPATH="$work/dama-arena" python3 "$tr/dama_followup.py" "$dama"
```

To reconstruct the training inputs from the previous experiment, use its full push08 logs from `$balance/final/records` and a separate directory containing a copy of the same pool. The optional `memo.py` in the archive caches shanten by exact arguments in the Linux build. The Android encoder is unchanged.

```sh
src="$work/dama-source"
mkdir -p "$src"
cp -R ../experiment/pool "$src/"
python3 "$tr/dama_cases.py" "$balance/final/records" "$src"
PYTHONPATH="$work/dama-arena" python3 "$tr/dama_rollout.py" "$src"
python3 "$tr/dama_reconcile.py" "$src" --source "$balance/final/records"
```

The archive includes the complete per-seat result tables and public prefixes for both changed and unchanged candidate decisions. Use `--verify` on the archived experiment with [replay_balance.py](training/replay_balance.py), [analyze_dama.py](training/analyze_dama.py) and [dama_followup.py](training/dama_followup.py) to check the stored comparisons. The [sensitivity check](training/dama_sensitivity.py) uses only development states for alternate outputs. Independent retraining reproduced every epoch statistic and all three ONNX files byte for byte on the test host.

### Results of the high-value continuation

The primary endpoint was the first-place rate against attack08. The [evaluation](training/evaluate_dama.py) used 1,024 new seeds starting at 1800000 with key 51015. Each policy played three seat rotations against two fixed original opponents per seed, for 3,072 hanchans per policy and 9,216 total. Each main interval resamples all three seats together for each seed, with 10,000 bootstrap repetitions. The conditional defensive rates resample 128 paired blocks of eight seeds. Differences in rates use percentage points.

| Measure | attack08 | push08 | dama04 | Δ vs attack08 (95% CI) | Δ vs push08 (95% CI) |
|---|---:|---:|---:|---:|---:|
| First place | 33.82% | 33.69% | 33.79% | -0.03 (-0.91 to +0.85) | +0.10 (-0.03 to +0.26) |
| Mean rank | 1.9906 | 1.9821 | 1.9792 | -0.0114 (-0.0257 to +0.0029) | -0.0029 (-0.0062 to +0.0000) |
| Mean final points | 35,382.8 | 35,737.8 | 35,827.3 | +444.4 (+117.7 to +776.2) | +89.5 (+44.4 to +141.0) |
| Last place | 32.88% | 31.90% | 31.71% | -1.17 (-2.05 to -0.26) | -0.20 (-0.39 to +0.00) |
| Hand win | 30.08% | 29.97% | 30.00% | -0.08 (-0.30 to +0.14) | +0.04 (-0.00 to +0.08) |
| Deal-in | 15.01% | 14.16% | 14.13% | -0.88 (-1.11 to -0.66) | -0.03 (-0.08 to +0.01) |
| Deal-in to riichi per hand | 7.36% | 6.65% | 6.64% | -0.72 (-0.91 to -0.53) | -0.01 (-0.04 to +0.01) |
| Deal-in to riichi when initially unlocked | 13.00% | 11.42% | 11.39% | -1.62 (-2.01 to -1.24) | -0.03 (-0.09 to +0.02) |
| Win when initially unlocked | 14.80% | 14.16% | 14.18% | -0.61 (-0.96 to -0.27) | +0.02 (-0.02 to +0.07) |

The first-place difference versus attack08 remains inconclusive. The challenger gained 97 first places and lost 98 on matched walls compared with attack08. The result is specific to this simulator and fixed opponent pair.

On the same 1,905 qualifying public decisions in push08 games, chases changed from 238 to 338 with 106 additions and 6 skips. Repeated decisions in one hand are possible. First divergence replay matched 106 hanchans with 100 added chases and 6 skipped chases. No other action caused a first divergence.

As a local diagnostic each first divergence used 64 additional paired live-wall permutations. The same discard and push08 follow-up policy were used for both arms. The average change in immediate hand settlement was +460.5 points (95% paired seed interval +10.3 to +909.2) before any final award of leftover deposits. These branches are excluded from the full-match estimates. Deal-ins rose by 2.62 percentage points on these changed hands (95% interval +0.79 to +4.63). That conditional increase can coexist with a lower overall rate than attack08 because push08 already made substantial defensive changes.

Among the 100 first divergences that added a chase, the local mean settlement change was +1,046 points with at least five unseen winning copies (51 decisions) and +45 points with one to four (49 decisions). In the latter group the point interval spanned -601 to +686 and deal-ins increased by 3.60 percentage points. The 29 direct genbutsu cases gained an estimated 1,513 points per hand and the other 71 gained 164. These overlapping, exploratory subgroups are small. The six changed decisions in the other direction offer little information about skipping a chase.

A separate 47,128-decision held-out check found 15 changes in 221 eligible states and zero changes in the other 46,907 states, including 1,151 win offers. Each candidate passed 288 ONNX comparisons including 192 bypass cases. The Linux Java and JNI host tests covered 13 fixtures per policy. Android hardware was not tested.

## Sanma high-value narrow waits under riichi

This continuation freezes the 24,699 parameters of **dama04**, the previous high-value decision model. The original comparison is **attack08**. [GuardNet](training/guard_net.py) learns a one-sided correction with 283 parameters (24 inputs, 10 tanh units, three outputs). It can reduce the score of action 37 by at most 1.8. Discard scores, accepted wins, North, calls and all other actions keep the original scores. The app's bundled models are unchanged.

### Public inputs and paired learning

The parent gate requires one accepted opposing riichi, the opportunity to declare, the same preferred legal tile before and after declaration, legal dama ron and a value estimate of at least 8,000 points. The continuation additionally requires one to four unseen winning tiles. The chosen tile must be absent from the rival's river and must lack a strictly later public discard than the riichi marker in the packed v5 time planes. Inconclusive timing leaves some potentially safe tiles in scope. Five or more unseen winning copies always bypass the new adjustment. The wait count can include tiles in other hands or the dead wall. As in the parent, the scoring proxy can include riichi value.

A high-risk feature marks unsuji pinzu or souzu with at most two visible copies, and honors or terminal manzu with at most one. Other relevant features include dora, safe reserves, the value and probability estimate, turns left, seats, gaps, rank, late lead, deposits and the original action margin. Safety is estimated from public observations only.

The [collector](training/guard_rollout.py) uses previous dama04 logs on seed IDs 1800000 through 1801023. Among 3,737 legal dama candidates, 791 qualified, from 545 hands and 441 distinct seeds. Training used 586 decisions (410 hands) below seed 1800768. Development used 205 decisions (135 hands) on the remaining IDs. The new test walls never enter collection or selection.

Each decision used the historical live wall and 31 independently seeded permutations of the undrawn live tiles, with identical hidden hands and dead wall for the two branches. The initial discard is identical. Dama may be followed by riichi later. Subsequent choices revert to dama04 against two original models. All 791 historical choices matched settlement, deposits, wins, deal-ins and accepted declarations. In 2,912 of the 25,312 pairs, the declaration did not take effect and the outcomes were identical.

[Training](training/train_guard.py) estimates three paired quantities. Let D be the advantage of declaring over passing in a branch. It includes the capped point change in units of 10,000, 3.6 times the first-place estimate, minus 0.85 times the last-place estimate, plus 0.12 for winning and minus 0.30 for dealing in. Use exact standings upon termination and score-based estimates during play. Targets are mean D, three times the extra deal-in probability, and twice the mean of max(-D, 0). The score adjustment uses negative predicted advantage after subtracting excess deal-ins and weighting the downside more for an exposed discard, scarce winning copies or a late lead. The risk adjustment explicitly favors avoiding downside. A positive risk-adjusted gain need not mean an increase in points.

Training used seed 271225, AdamW, batch size 64 and 12 epochs. Repeated decisions share one unit of weight per hand. The training loss additionally weights previous chases and higher-risk tiles. Development scores use the hand weights only. Selection maximizes paired risk-adjusted gain and breaks ties by smaller deal-in increase and earlier epoch. The development gains at epochs 4, 8 and 12 were +0.011439, +0.009040 and +0.013031. Epoch 12 reduced 25 chases to 12 (19 to 10 in the higher-risk group). Development deal-ins fell 0.35 percentage points with an estimated 22.7-point cost per weighted decision. The locked export SHA-256 is `7fb5f3ee1b6c1c9bee7c3eb99f06cc4e9782831f5401ed2cd673e7b258be64d8`.

### Reproduction

Use the pinned environment, cached Linux arena and held-out data described above. From the project root in the accompanying archive, use a new experiment directory. Archived inputs permit retraining directly.

```sh
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
tr=mortal/training
guard="$work/guard"
mkdir -p "$guard"
cp -R ../experiment/pool "$guard/"
cp ../experiment/cases.json.gz ../experiment/cases.npy ../experiment/branches.npz ../experiment/historical.npy "$guard/"
export PYTHONPATH="$work/cache"
python3 "$tr/train_guard.py" "$guard"
python3 "$tr/evaluate_guard.py" "$guard"
python3 "$tr/replay_balance.py" "$guard"
python3 "$tr/analyze_dama.py" "$guard"
python3 "$tr/check_guard.py" "$guard" "$run/data" > "$guard/holdout.json"
python3 "$tr/dama_arena.py" "$work/cache" "$work/guard-arena"
PYTHONPATH="$work/guard-arena" python3 "$tr/dama_followup.py" "$guard"
```

To regenerate the input pairs from all previous dama04 game logs, first build the separate branch arena, then use an empty directory with a copy of the same pool. The optional `memo.py` in the archive accelerates the Linux build with exact shanten caching.

```sh
src="$work/guard-source"
mkdir -p "$src"
cp -R ../experiment/pool "$src/"
PYTHONPATH="$work/guard-arena" python3 "$tr/guard_rollout.py" "$src" --records "$dama/final/records"
```

Use `--verify` with the archived experiment for [first divergences](training/replay_balance.py), [identical public decisions](training/analyze_dama.py) and [paired continuations](training/dama_followup.py). The archive includes the Python audit and all per-seat results. The archive's retraining script checks epoch statistics and byte identity of all three ONNX files in a clean directory.

### Narrow-wait evaluation

The primary endpoint was first place compared with attack08. Each policy played three seat rotations against two original models on 1,024 new walls from seed 2000000 with key 51015. There were 3,072 hanchans per arm, 9,216 in total. Bootstrap intervals pair all seats on the same seed over 10,000 resamples. Conditional rates resample 128 paired blocks of eight seeds. Rate differences are in percentage points.

| Measure | attack08 | dama04 | guard12 | Δ vs attack08 (95% CI) | Δ vs dama04 (95% CI) |
|---|---:|---:|---:|---:|---:|
| First place | 33.72% | 33.24% | 33.20% | -0.52 (-1.40 to +0.36) | -0.03 (-0.16 to +0.07) |
| Mean rank | 1.9977 | 1.9893 | 1.9899 | -0.0078 (-0.0221 to +0.0062) | +0.0007 (-0.0013 to +0.0023) |
| Mean final points | 35,113.7 | 35,301.9 | 35,301.5 | +187.8 (-129.0 to +498.1) | -0.4 (-36.1 to +44.7) |
| Last place | 33.50% | 32.16% | 32.19% | -1.30 (-2.18 to -0.42) | +0.03 (-0.07 to +0.13) |
| Hand win | 29.71% | 29.46% | 29.47% | -0.24 (-0.45 to -0.03) | +0.01 (-0.02 to +0.05) |
| Deal-in | 15.50% | 14.79% | 14.79% | -0.72 (-0.94 to -0.50) | -0.01 (-0.03 to +0.01) |
| Deal-in to riichi per hand | 7.70% | 7.09% | 7.08% | -0.62 (-0.80 to -0.44) | -0.01 (-0.03 to +0.01) |
| Deal-in to riichi when initially unlocked | 13.59% | 12.28% | 12.27% | -1.32 (-1.68 to -0.97) | -0.01 (-0.05 to +0.04) |
| Win when initially unlocked | 14.38% | 13.88% | 13.85% | -0.54 (-0.88 to -0.19) | -0.03 (-0.08 to +0.00) |

The first-place difference versus attack08 remains inconclusive. Against attack08, the continuation gained 90 first places and lost 106 on paired seat results. Against dama04, it gained 1 and lost 2. This comparison uses a single simulator and one fixed pair of opponents.

On the parent trajectories, all 406 high-value wide waits kept their original actions, including 204 chases. Across 885 exposed narrow choices the chase count changed from 107 to 45. Among 408 higher-risk choices it changed from 72 to 21. A sequence of passes may produce several decisions in one hand.

There were 61 first differences in matched games, all from chasing to passing. Each was independently restored from its public prefix and evaluated with both policies. For these hands alone, 3,904 further paired permutations gave a mean settlement change of +85.2 points (95% interval -431.9 to +598.8) and a deal-in change of -3.00 percentage points (-4.71 to -1.43). These comparisons keep the same discard and subsequent policies, with 64 paired live-wall permutations per first divergence. They exclude the original wall from the estimate and count no extra hanchans.

Of the 61 first divergences, 60 had three or four unseen copies. The remaining singleton cannot support an interval estimate. Two replays included a different legal discard with six unseen copies, but both policies chose the tile with four. The wide-wait protection applies to the chosen tile. The 50 first divergences in the higher-risk group showed a local deal-in reduction of 3.25 percentage points (95% interval -5.22 to -1.47). This conditional effect did not translate into a clear difference in overall deal-in rate versus dama04.

On 47,128 fixed decisions, 9 of 96 in scope changed. All 47,032 other actions, including 1,151 win offers, were preserved. All 32 original chases among 70 wide high-value options remained intact. Among the 96 in scope the policy agreed with 64 recorded choices, versus 68 for the parent. Agreement and match outcomes measure different things. Each candidate passed 480 ONNX comparisons, including 384 unchanged cases. Host Java and JNI checks covered 13 fixtures per model. No Android hardware results were collected.

## Sanma South-round placement

This experiment starts from the frozen high-value riichi checkpoint `dama04`. The app asset and its default selection stay unchanged. The external reference is the original attack checkpoint `attack08`. Both models and the fixed opponents are pinned by [digest](training/guard.py).

### Paired match continuations

[Extract](training/south_cases.py) South-round choices on the old `dama04` paths from seeds 2,000,000 to 2,001,023. Mask other hands and other players' draws. Use the information available at the time of the decision, including the timing of open-kan dora. Exclude decisions with two opposing riichi, own riichi, kan selection, special actions, or more than one shanten. A riichi offer is compared to a yaku-valid immediate dama with unseen outs or to backing out with a tile in the declarer's river. Without a riichi offer the head can compare a safe retreat to maintaining one shanten or reaching yaku-valid tenpai under one opposing declaration. The starting policy must prefer one of these alternatives. For non-riichi pairs the two scores must be within 2.5.

Select one decision per hand with a stable hash of wall, seat, round, repeats and action index, independently of the outcome. [Restore](training/south_fork.rs) the original board, apply each legal alternative and use the port's normal play through match settlement. Both continuations use the original seed and key. From the next decision onward the learner runs `dama04` in both branches. The opponents run the bundled sanma policy. Neither policy receives concealed opponent tiles or undo information. All 4,552 original branches match the historical payoffs, win and deal-in flags, accepted riichi, discard and remaining hand count. A single alternate continuation per state is noisy, and the two paths can reach different later hands.

### Training and model choice

[Train](training/train_south.py) on the first 768 wall groups (3,324 choices). Use the remaining 256 groups (1,228 choices) only to choose a checkpoint. The 628-parameter [head](training/south_net.py) learns paired changes in first and last place, final points in units of 10,000 clipped to ±3, and current-hand win minus deal-in. The input includes the South hand, rank and score gaps, turn, dealer, point and wait estimates, and public discard safety. Supervision gives extra weight to South 3 and close scores. The adjustment uses coefficients 1, −0.40, 0.05 and 0.025, scaled by 15 and capped at ±1.8. It boosts only one member of the legal pair.

Retain previously chosen attacks with a conditional estimate of at least 8,000 points and five or more unseen winning tiles. For new chases with at most four unseen tiles, keep a prior pass on a discard flagged as risky by river, post-declaration safety, suji and visible copies. These are observable proxies. The original win, North and kan paths stay frozen. Compare epochs 4, 8 and 12 on the paired development branches, prioritizing net firsts, then fewer lasts, more points and the earlier epoch. Lock one candidate before testing it on fresh walls.

### Reproduction

Use the pinned sanma environment and cache build described above. The archive includes the starting weights and paired data. From the project root in the archive set `work` to a separate working directory and use the existing cached port at `$work/cache`. To replay training without playing any matches, run `python3 ../experiment/retrain.py`. To train and play from the saved inputs, use an empty output directory.

```sh
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
tr=mortal/training
south="$work/south"
mkdir -p "$south"
cp -R ../experiment/pool "$south/"
cp ../experiment/cases.json.gz ../experiment/cases.npy ../experiment/branches.npz ../experiment/historical.npy "$south/"
export PYTHONPATH="$work/cache:$PWD/$tr"
python3 "$tr/train_south.py" "$south"
python3 "$tr/evaluate_south.py" "$south"
python3 "$tr/analyze_south.py" "$south"
python3 "$tr/check_south.py" "$south" "$run/data" > "$south/holdout.json"
```

To regenerate all paired continuations in a separate directory, copy the same pool and public input files there, then run the branch build and rollout below. The optional first command regenerates the public inputs themselves from the previous experiment's original match directory including `final/dama04.csv`. Full previous game records and external held-out shards for `check_south.py` are separate inputs. For an independent check of the archived public states, replace the analysis command above with `python3 "$tr/analyze_south.py" ../experiment --verify`.

```sh
python3 "$tr/south_cases.py" "$south" "$guard/final/records"
python3 "$tr/south_arena.py" "$work/cache" "$work/south-arena"
PYTHONPATH="$work/south-arena:$PWD/$tr" python3 "$tr/south_rollout.py" "$south"
```

### Placement results


The selected checkpoint was `south08`. It changed 84 development decisions and produced -1 net firsts and +0 net lasts after a single intervention. Each locked policy then played the same 1,024 new walls (2,200,000 through 2,201,023, key 51015) from all three seats against two fixed opponents. First and last place are per match. Wins and deal-ins are per hand.

| Model | Firsts | First | Last | Win | Deal-in | Mean rank | Mean points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attack08 | 1052 | 34.245% | 33.008% | 29.915% | 15.630% | 1.9876 | 35,266.8 |
| dama04 | 1051 | 34.212% | 33.398% | 29.501% | 14.995% | 1.9919 | 35,218.3 |
| south08 | 1057 | 34.408% | 33.171% | 29.527% | 14.983% | 1.9876 | 35,347.0 |

First-place changes were +0.163 pp (95% CI -0.749 to +1.107) against attack08 and +0.195 pp (95% CI -0.195 to +0.586) against dama04. The first-place interval includes zero against attack08. These are paired intervals based on 10,000 resamples of whole wall groups. Results are conditional on the port and these opponents.

The South policy first diverged in 400 of 3,072 paired matches against dama04. Among matches entering South in first, final firsts changed from 632 to 634 of 988 (+0.202 pp, 95% CI -0.515 to +0.938). Among the remaining South entries they changed from 354 to 358 of 1871 (+0.214 pp, 95% CI -0.316 to +0.735). Another 213 matches ended in East. These are exploratory subgroups. On the parent paths, the candidate preserved all 396 previously chosen high-value wide attacks. In risk-flagged riichi opportunities with at most four unseen outs, chases changed from 80 to 74.

All three checkpoints passed 480 ONNX parity checks each. The selected policy changed 68 of 47,128 held-out decisions and preserved the 1,151 win prompts. The project's Java host interface was exercised with 13 standard cases and 30 South decisions per policy. No Android or live-game test was performed. Selected ONNX SHA-256 `5c436c0d219b0939d5dc5698df92b72523d03a93a649e9adbfdf991ee59ef3bf`.

## Sanma low-risk discard continuation

The experiment starts from `south08` and compares to both this frozen parent and the earlier `attack08`. The [training configuration](training/tempo.py) pins both policies, the parent state and the app's reference model. The Android assets and defaults are unchanged.

### Candidate states and paired training

[Replay](training/tempo_cases.py) the parent on the preceding South experiment's 1,024 old wall groups, seeds 2,200,000 to 2,201,023. Mask all other hands and draws. Accept only ordinary discard choices in tenpai or one shanten with no special action. Skip South leaders, opposing double riichi, hands with two or more visible open melds by either rival, and an existing wide (at least five unseen tiles) high-value (conditional estimate at least 8,000 points) tenpai. In the absence of riichi, require at least 64/255 on the packed remaining-wall plane. With one opposing riichi, the alternative must be in that opponent's river. This does not guarantee safety against the other opponent or on future turns.

Compare the starting action to an alternative scoring within 2.5, keeping or improving shanten, keeping tenpai when already selected, with unseen improving tiles and a yaku for immediate tenpai. On the v5 public single-player table require at least four more win-probability bins of 255 and at least 80% of the original relative expected value. Choose the greatest estimated win probability, then the highest relative EV. These filters use public estimates, not outcomes. Of 1,811 choices, keep one per hand with the same outcome-independent hash as the South experiment. This yields 1,553 states including 98 with an opposing declaration.

[Play both choices](training/tempo_rollout.py) to hand settlement, using the frozen parent for every subsequent decision. One pair retains the original wall and the other eleven pairs permute the undrawn live wall. Each pair uses the same tile order and retains the opponents' concealed hands and the dead wall. The training-only [Rust fork](training/dama_fork.rs) accepts explicit legal discards in addition to the existing default reach/dama mode. Every original branch reproduced its logged scores, sticks, win, deal-in and accepted riichi flags. There are 18,636 pairs, and each state's 12 simulations are averaged into one target.

[Train](training/train_tempo.py) the 448-parameter [head](training/tempo_net.py) on 1,172 states from the first 768 groups. Its inputs include public hand progression, relative value, current placement, dealer, opponent rivers, melds and dora. Predict the paired change in win, deal-in, own score in 10,000-point units and rank at hand settlement. The coefficients are 1, −1.5, 0.18 and 0.15. Only the proposed discard can receive a positive score bonus. Previously learned parameters are frozen. The intervention excludes riichi offers, wins, North, kan, calls and post-declaration discard selection.

On 381 states from the other 256 groups, evaluate checkpoints 4, 8 and 12. Give priority to candidates with more wins, no additional deal-ins and a non-negative net score change. Rank by the combined objective, then extra wins and earlier epoch. If none meets the priority criteria, report the top combined score. Only the locked winner proceeds to fresh match evaluation. Neither training nor selection uses those new candidate outcomes.

### Export verification

The first epoch-8 export revealed a rounding difference on a synthetic non-discrete input. The parent and candidate agreed exactly within each runtime, and all chose action 41. A live-count sum lay at a half-bin boundary. The new export uses a fixed addition order on the 34 tile weights. This preserves the existing discrete v5 inputs. ONNX and PyTorch now pass the same tolerance on the saved failing probe. The archive includes the input and a regression check.

### Reproduction

Use the pinned Python and sanma arena environment described above. For a replay of training from the saved positions, invoke `python3 ../experiment/retrain.py` from the archive's project root. For a new training and evaluation run use an empty output directory and a separate cached port build at `$work/cache`.

```sh
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
tr=mortal/training
tempo="$work/tempo"
mkdir -p "$tempo"
cp -R ../experiment/pool "$tempo/"
cp ../experiment/cases.json.gz ../experiment/cases.npy ../experiment/branches.npz ../experiment/historical.npy "$tempo/"
export PYTHONPATH="$work/cache:$PWD/$tr"
python3 "$tr/train_tempo.py" "$tempo"
python3 "$tr/evaluate_tempo.py" "$tempo"
python3 "$tr/analyze_tempo.py" "$tempo"
python3 "$tr/check_tempo.py" "$tempo" "$run/data" > "$tempo/holdout.json"
```

To regenerate pairs in another copy of the input directory, build a separate branch arena. The first line below is optional and requires the previous full South experiment game logs. The saved public states suffice for the remaining steps. The external holdout shards used by `check_tempo.py` are separate inputs. Check the final matched public decisions against the shipped exports using `python3 "$tr/analyze_tempo.py" ../experiment --verify` with the cached port on the Python path.

```sh
python3 "$tr/tempo_cases.py" "$tempo" "$south/final/records"
python3 "$tr/dama_arena.py" "$work/cache" "$work/tempo-arena"
PYTHONPATH="$work/tempo-arena:$PWD/$tr" python3 "$tr/tempo_rollout.py" "$tempo"
```

### Discard continuation results

The locked candidate `tempo12` did not meet all development priority conditions. It changed 99 of 381 choices, with +16 wins, -24 deal-ins and -267,000 total points across the 12 paired continuations per state. Each policy played 3,072 matches against two fixed copies of the bundled model. All three seats were played for each of the 1,024 fresh seeds 2,400,000 through 2,401,023, key 51015.

| Model | Firsts | First | Last | Win | Deal-in | Mean rank | Mean points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attack08 | 1058 | 34.440% | 33.691% | 30.052% | 15.437% | 1.9925 | 35,247.8 |
| south08 | 1054 | 34.310% | 32.780% | 29.641% | 14.751% | 1.9847 | 35,333.0 |
| tempo12 | 1048 | 34.115% | 32.747% | 29.701% | 14.710% | 1.9863 | 35,304.8 |

Versus south08, the change per hand was +0.060 pp (95% CI -0.061 to +0.183) for wins and -0.041 pp (95% CI -0.151 to +0.065) for deal-ins. The first-place change per match was -0.195 pp (95% CI -0.618 to +0.228) against south08 and -0.326 pp (95% CI -1.302 to +0.684) against attack08. Intervals are based on 10,000 paired resamples of whole seed groups. The win-rate change in hands with no accepted opposing riichi was +0.115 pp (95% CI -0.094 to +0.330), estimated from blocks of eight seeds. This is a descriptive subgroup whose membership can change with the policy.

On 1883 shared public decisions the candidate changed 510 discards. In 436 full games with a first divergence, the corresponding hands had 122 versus 137 wins and 78 versus 86 deal-ins. The rank at the start of South can change due to earlier decisions, so subgroup retention and comeback rates are descriptive. On 47,128 held-out decisions 82 actions changed and all 1,151 win offers retained the parent action. All three checkpoints passed 480 ONNX parity checks each and 43 Java host scenarios each. No Android or live play was tested. Candidate SHA-256 `814583472b2a1913545a1215a39fc25b39a50ad0afa6afb4e03ff3a8011427bd`.

## Sanma unannounced hand risk

The new [discard model](training/watch_net.py) starts from the frozen south08 policy. The [selector](training/watch.py) uses paired development results to choose one of epochs 4, 8 and 12. The locked winner is compared with both that parent and attack08 on 1,024 fresh wall groups. The app keeps its existing model weights.

### Inputs and targets

Reuse the preceding [public decisions](training/tempo_cases.py) and [paired continuations](training/tempo_rollout.py) from seeds 2,200,000 through 2,201,023. The two actions share the public prefix and future draw order, and south08 plays the rest of the hand. Each state has one historical draw order and eleven additional paired orders. All 1,553 historical controls must reproduce their original settlements. Split by seed into 1,172 training and 381 validation decisions.

The 701-parameter head adds 20 features to the existing 32. For each opponent it uses the first open meld, visible dora and the two discards' relative safety based on river, suji, discard recency and visible copies. It considers opponents who have yet to announce riichi. A large increase in this exposure estimate against an open hand or late in the hand blocks the alternative unless it newly reaches tenpai. The original gate still protects high-value wide waits, South leaders, double riichi threats, multiple open melds and all non-discard choices. When one opponent declares, only a tile in that player's river is eligible.

[Training](training/train_watch.py) predicts alternative minus parent outcomes averaged over each set of 12 paired orders. The objective uses +1 for wins, −1.5 for deal-ins, +0.5 per 10,000 points, +0.25 per place gained at hand settlement and −0.75 for a deal-in with a net hand loss of at least 8,000 points including the player's own riichi stick. The model only adds a bounded positive bonus to the proposed discard. Selection prioritizes positive extra wins, no more deal-ins, no more large deal-ins and nonnegative net points. The weighted objective, wins and earlier epoch break ties. No test result affects selection.

The [diagnostics](training/watch_risk.py) distinguish a payment to a closed non-riichi winner from a payment to a player with an open meld. North extraction and concealed kan preserve a closed hand. Double ron can count in both groups. These descriptive outcomes cannot reveal an opponent's hidden waits at decision time. The experimental head uses only the information visible to the acting player.

### Reproduction

Use the pinned Python environment and the sanma arena described above. From the project source extracted with the results, the following commands reproduce training and the locked comparison.

```sh
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
tr=mortal/training
watch="$work/watch"
mkdir -p "$watch"
cp -R ../experiment/pool "$watch/"
cp ../experiment/cases.json.gz ../experiment/cases.npy ../experiment/branches.npz ../experiment/historical.npy "$watch/"
export PYTHONPATH="$work/cache:$PWD/$tr"
python3 "$tr/train_watch.py" "$watch"
python3 "$tr/evaluate_watch.py" "$watch"
python3 "$tr/analyze_watch.py" "$watch"
python3 "$tr/check_watch.py" "$watch" "$run/data" > "$watch/holdout.json"
```

The previous experiment's branch regeneration procedure applies to the archived examples. The new head retains fixed-order live-count summation. The saved boundary probe checks PyTorch against the exported ONNX model.

### Risk training results

The locked candidate `watch04` met all development priority conditions. It changed 90 of 381 choices, with +26 wins, -29 deal-ins, -11 heavy deal-ins and +53,650 total points across the 12 paired continuations per state. Each policy played 3,072 matches against two fixed copies of the bundled model. All three seats were played for each of the 1,024 fresh seeds 2,600,000 through 2,601,023, key 51015.

| Model | Firsts | First | Last | Win | Deal-in | Mean rank | Mean points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attack08 | 1069 | 34.798% | 33.398% | 29.961% | 15.463% | 1.9860 | 35,186.0 |
| south08 | 1065 | 34.668% | 32.454% | 29.452% | 14.989% | 1.9779 | 35,130.5 |
| watch04 | 1066 | 34.701% | 32.324% | 29.602% | 14.926% | 1.9762 | 35,271.2 |

Versus south08, the change per hand was +0.150 pp (95% CI +0.046 to +0.255) for wins and -0.063 pp (95% CI -0.159 to +0.032) for deal-ins. The first-place change per match was +0.033 pp (95% CI -0.293 to +0.358) against south08 and -0.098 pp (95% CI -1.107 to +0.879) against attack08. Intervals are based on 10,000 paired resamples of whole seed groups. The win-rate change in hands with no accepted opposing riichi was +0.254 pp (95% CI +0.091 to +0.412), estimated from blocks of eight seeds. This is a descriptive subgroup whose membership can change with the policy.

With the candidate, the rate of deal-ins with a net hand loss of 8,000 or more changed by -0.069 pp (95% CI -0.145 to +0.004) compared with south08. Payments to undeclared closed hands changed by -0.007 pp (95% CI -0.047 to +0.033) and payments to open hands by -0.050 pp (95% CI -0.111 to +0.008). Rates use all hands. A double ron can count toward both recipient classes.

On 1864 shared public decisions the candidate changed 400 discards. In 356 full games with a first divergence, the corresponding hands had 108 versus 131 wins and 57 versus 52 deal-ins. The rank at the start of South can change due to earlier decisions, so subgroup retention and comeback rates are descriptive. On 47,128 held-out decisions 67 actions changed and all 1,151 win offers retained the parent action. All three checkpoints passed 480 ONNX parity checks each and 43 Java host scenarios each. The experimental model was evaluated offline. Candidate SHA-256 `38fd256c5dee4d11667b1917fd008a11d3b8839fe12d5212f219b21c5b4e6dc3`.

## Sanma high-value tenpai after watch04

This experiment starts from the exact watch04 checkpoint, SHA-256 `c712c6b061163475e5e50a739d59f6819ddb358b29df9132fa16b6f8ff502853`. [StrikeNet](training/strike_net.py) freezes every parent tensor and adds a 42-input, 16-hidden-unit, seven-output value head with 807 trainable parameters. Its only adjustment is a bounded nonnegative bonus on one legal alternative. The [public filter](training/strike_cases.py) requires an estimated conditional win value of at least 8,000 points, five or more unseen winning tiles, at least eight win-probability bins, an unconditional tenpai discard and an action-score gap of at most five. These estimates are computed before the decision. Unseen tiles may be in another hand or in the dead wall.

Compare riichi and dama only when they discard the exact same tile, including red status. A separate discard alternative can restore tenpai or improve the estimated win probability by at least four bins while retaining at least four fifths of the expected value of an existing tenpai. Against one riichi, a different discard must be in the declarer's river. The head bypasses furiten, own riichi, two opposing riichis, an opponent with at least two melds, South-round leads, kan selection and special actions such as winning and north extraction. All decisions use public observations and the frozen policy scores.

Use watch04 records on seeds 2,600,000 through 2,601,023. Keep one decision per hand by a stable hash, independent of outcomes. Training uses the first 768 seeds and selection uses the last 256. The [two simulators](training/strike_rollout.py) play paired actions with fixed continuations from watch04 against two copies of the bundled model. Sixteen paired continuations per position consist of the original wall and fifteen permutations of only the undrawn live wall. One additional pair plays the original wall to actual match end. Check the parent against recorded scores, wins, deal-ins, deposits and match length. Check both branches against each other on the shared hand and the declared discard. No hidden state or future label enters inference.

[Training](training/train_strike.py) predicts differences relative to watch04. The utility uses wins, deal-ins, score change per 10,000 points, places gained on hand settlement, heavy deal-ins, match firsts and match lasts with respective coefficients 1, −1.5, 0.35, 0.2, −0.9, 0.375 and −0.125. Heavy means a deal-in costing at least 8,000 net points on that hand, including any paid riichi stick. The [selector](training/strike.py) compares epochs 4, 8 and 12. It first prioritizes no increase in deal-ins or heavy deal-ins, then simultaneous gains in hand wins and match firsts, then utility, then the earlier epoch. Only the selected export plays on the new test seeds.

### Reproduction

Use the pinned arena, Python packages and build instructions above. In the extracted source tree set `work` to the directory holding the compiled arena in `cache`. The archive includes inputs, paired outcomes, weights, individual match tables and replay diagnostics. Reproduce training in a clean temporary directory with `python3 ../experiment/retrain.py`. To reproduce the complete experiment, use the following commands.

```sh
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
tr=mortal/training
strike="$work/strike"
mkdir -p "$strike"
cp -R ../experiment/pool "$strike/"
cp ../experiment/cases.json.gz ../experiment/cases.npy ../experiment/historical.npy ../experiment/branches.npz ../experiment/matches.npz "$strike/"
export PYTHONPATH="$work/cache:$PWD/$tr"
python3 "$tr/train_strike.py" "$strike"
python3 "$tr/evaluate_strike.py" "$strike"
python3 "$tr/analyze_strike.py" "$strike"
python3 "$tr/analyze_strike.py" "$strike" --verify
python3 "$tr/check_strike.py" "$strike" "$run/data" > "$strike/holdout.json"
```

To regenerate the paired labels before training, keep the parent pool and the archived public cases. The optional first line re-mines those cases from the previous Watch experiment's full replay directory. Use separate arena builds for the hand and match simulators.

```sh
python3 "$tr/strike_cases.py" "$strike" "$watch/final/records"
python3 "$tr/dama_arena.py" "$work/cache" "$work/strike-hand"
PYTHONPATH="$work/strike-hand:$PWD/$tr" python3 "$tr/strike_rollout.py" "$strike" branches
python3 "$tr/south_arena.py" "$work/cache" "$work/strike-match"
PYTHONPATH="$work/strike-match:$PWD/$tr" python3 "$tr/strike_rollout.py" "$strike" matches
```

### High-value tenpai results

Of 1,089 opportunities, 634 hands were kept for training and 236 for selection. Across 13,920 hand pairs and 870 match pairs the original continuation reproduced the recorded outcomes. The selected checkpoint `strike12` changed 90 validation actions. Relative to keeping all original actions, it yielded +91 wins, -9 deal-ins and -15 heavy deal-ins across the 3,776 validation hand pairs, with +1 firsts in 236 validation match pairs.

For independent evaluation each policy played 3,072 matches on 1,024 fresh seeds, 2,800,000 through 2,801,023, key 51015. Each played all three seats, facing two copies of the same bundled baseline.

| Model | Firsts | First | Last | Win | Deal-in | Heavy | Mean rank | Mean points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attack08 | 1076 | 35.026% | 32.227% | 29.928% | 15.302% | 8.868% | 1.9720 | 35,321.0 |
| watch04 | 1063 | 34.603% | 31.673% | 29.562% | 14.628% | 8.493% | 1.9707 | 35,315.6 |
| strike12 | 1045 | 34.017% | 32.064% | 29.516% | 14.651% | 8.555% | 1.9805 | 35,063.5 |

Against attack08 the first-place change was -1.009 pp (95% CI -2.083 to +0.033), hand-win change was -0.413 pp (95% CI -0.685 to -0.150) and deal-in change was -0.651 pp (95% CI -0.906 to -0.388).

Against watch04 the first-place change was -0.586 pp (95% CI -0.977 to -0.228), hand-win change was -0.046 pp (95% CI -0.133 to +0.040) and deal-in change was +0.023 pp (95% CI -0.053 to +0.099).

Intervals use 10,000 paired bootstrap replicates of entire three-seat seed groups. The model changed the first action in 304 matches. In 835 distinct hands with qualifying decisions up to and including first divergence, wins changed from 465 to 467 and deal-ins from 114 to 118. These are descriptive outcomes in this simulator. They do not establish performance against human opponents.

On 47,128 held-out decisions 48 actions changed and all 1,151 win offers retained the parent action. The three exported checkpoints passed 480 PyTorch to ONNX checks and 43 Java host scenarios each. The candidate is an offline experiment. Its SHA-256 is `7aa6e81fcd7612ab94774c3acf5537ee2103cba069fc2d2fa7bb5b447ab19ad2`.

Keep watch04 as the defensive continuation. Strike12 fell short of attack08 on both primary metrics. The interval for first place against attack08 includes zero. Both watch04 and strike12 won 7,752 hands each, with 41 additional hands played by strike12. Against watch04 it gained eight firsts and lost 26. Of 264 matches whose first difference was changing riichi to dama, the net number of firsts changed by -17. Later decisions in those matches can also affect the final placement.

## Sanma riichi value and placement after watch04

Both candidates freeze watch04 and share the same 500 new trainable parameters. [ValueNet](training/value_net.py) estimates the incremental return of riichi compared with dama on the same discard. It excludes the parent's chosen direction and score margin from the predictor. A positive bonus must overcome the parent's score margin. It can only promote dama to riichi. All previous riichis, other discard choices and win actions stay intact. A new chase requires the same discard in the riichi player's river and a non-leading seat. The previous 8,000-point estimate, five unseen waits, unconditional tenpai and other eligibility checks still apply.

[Training](training/train_value.py) uses 862 pairs from watch04 on seeds 2,600,000 through 2,601,023. The eight discard-only pairs are excluded. Each pair includes 16 hand continuations and one full match continuation. Reverse all target signs on parent riichis so the estimator always learns riichi minus dama. The outputs are the changes in wins, deal-ins, hand points per 10,000, places gained at settlement, heavy deal-ins, terminal firsts, terminal lasts and final points per 10,000. Their utility coefficients are 0.85, −1.8, 1.1, 0.25, −1, 0.9, −0.5 and 0.1. The bonus requires positive estimated hand points, with predicted increases in deal-ins and heavy deal-ins capped at 0.04 and 0.025. These predictions are not guarantees.

[Development](training/value_cases.py) uses the watch04 trajectory from the preceding test on seeds 2,800,000 through 2,801,023. Keep only opportunities to promote dama. Select one per hand independently of outcome, yielding 167 hands from 344 public decisions. Each pair is evaluated on the recorded wall and 15 permutations of the remaining live wall, with separate match continuations on the recorded wall. These development data helped refine the approach and are excluded from the new test.

[Selection](training/value_study.py) favors no increase in either loss count, then increased points without fewer firsts or more lasts, then weighted utility and earlier epoch. None of the three checkpoints satisfied both defensive conditions. The selected value08 is an experimental challenger. After reviewing the development split, the [guarded variant](training/value_guard.py) uses identical value08 weights but also requires positive predicted final points, nonnegative first-place change, nonpositive last-place change and tighter loss limits of 0.02 and 0.01. Both were locked before inspecting new test results.

### Reproduction

Use the pinned Python and sanma arena setup above. The archive includes both sets of paired inputs, the fixed pool, all three checkpoints, a fourth guarded export, match CSVs, public decisions and independent checks. From the extracted source tree run the following commands. Use an empty destination for a new run.

```sh
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
tr=mortal/training
export PYTHONPATH="$work/cache:$PWD/$tr"
python3 ../experiment/retrain.py
value="$work/value"
mkdir -p "$value"
cp -R ../experiment/pool ../experiment/trainset "$value/"
cp ../experiment/cases.npy ../experiment/cases.json.gz ../experiment/historical.npy ../experiment/branches.npz ../experiment/matches.npz "$value/"
python3 "$tr/train_value.py" "$value"
python3 "$tr/value_guard.py" "$value" export
python3 "$tr/evaluate_value.py" "$value"
python3 "$tr/value_guard.py" "$value" compare
python3 "$tr/analyze_value.py" "$value"
python3 "$tr/analyze_value.py" "$value" --verify
python3 "$tr/check_value.py" "$value" "$run/data" > "$value/holdout.json"
```

To regenerate development labels before training, use the following commands. The first requires the preceding Strike replay directory. The other two use the archived public development cases and the separate arena builds described in the Strike section. Training labels use that section's original procedure.

```sh
python3 "$tr/value_cases.py" "$value" collect --source "$strike/final"
PYTHONPATH="$work/strike-hand:$PWD/$tr" python3 "$tr/value_cases.py" "$value" branches
PYTHONPATH="$work/strike-match:$PWD/$tr" python3 "$tr/value_cases.py" "$value" matches
```

### Riichi value results

In the 167 development pairs the base challenger changed 40 actions and the guarded policy changed eight. Across 2,672 paired hands the regular version gained 677,500 points with nine more deal-ins, while the guarded version gained 194,050 points with one additional deal-in. The changes in firsts were −2 and +1 respectively. The guarded variant was designed with knowledge of these development data.

The new test uses seeds 3,000,000 through 3,001,023 and key 51015. Each version plays all seats against two copies of the bundled model. Both comparisons share identical controls, giving 12,288 distinct matches in four arms of 3,072 each.

| Model | Firsts | First | Last | Win | Deal-in | Heavy | Mean rank | Mean points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| attack08 | 1007 | 32.780% | 33.887% | 29.649% | 15.274% | 9.223% | 2.0111 | 34,941.1 |
| watch04 | 1019 | 33.171% | 33.984% | 29.417% | 14.561% | 8.684% | 2.0081 | 35,056.9 |
| value08 | 1017 | 33.105% | 33.984% | 29.402% | 14.568% | 8.672% | 2.0088 | 35,090.1 |
| guard08 | 1017 | 33.105% | 34.017% | 29.412% | 14.572% | 8.691% | 2.0091 | 35,045.1 |

**value08** differed from watch04 in 71 matches and had a first-place gain count of 2 and loss count of 4. Against attack08, changes were +0.326 pp (95% CI -0.651 to +1.302) in first place, -0.247 pp (95% CI -0.510 to +0.015) in wins and -0.707 pp (95% CI -0.960 to -0.449) in deal-ins. Against watch04, changes were -0.065 pp (95% CI -0.228 to +0.098) in first place, -0.015 pp (95% CI -0.059 to +0.029) in wins and +0.006 pp (95% CI -0.030 to +0.044) in deal-ins. On the decision holdout it changed 25 of 47,128 actions. SHA-256 `6def0d7136ff9757bca55fb361a849e398f4da07d57fdcafb6a08484ebccaeb0`.

**guard08** differed from watch04 in 11 matches and had a first-place gain count of 1 and loss count of 3. Against attack08, changes were +0.326 pp (95% CI -0.651 to +1.302) in first place, -0.238 pp (95% CI -0.498 to +0.020) in wins and -0.702 pp (95% CI -0.954 to -0.448) in deal-ins. Against watch04, changes were -0.065 pp (95% CI -0.195 to +0.065) in first place, -0.005 pp (95% CI -0.014 to +0.000) in wins and +0.011 pp (95% CI +0.000 to +0.032) in deal-ins. On the decision holdout it changed 2 of 47,128 actions. SHA-256 `c1c10724e9e66ef797631c2bb224f64dfbb24545710ae0d9305e6bc49ae73f9e`.

Intervals use 10,000 paired bootstrap draws by whole seed group. They are per metric without multiplicity adjustment. The four exports passed 480 ONNX comparisons and 43 Java host scenarios apiece. All 1,151 win offers and 4,110 north extraction opportunities retained the parent choice. These are offline experiments against fixed policies. These two experiments left the test.18 model in place.

We retained watch04 as the starting point for test.19. Both policies recorded ten more first-place finishes than attack08 and two fewer than watch04, with no increase in hand-win rate. Intervals on those comparisons include zero. Separately, the archive pools only the unchanged watch04 and attack08 controls from three disjoint batches, including this batch. Across 9,216 matches each, watch04 versus attack08 had a first-place change of −0.043 pp (95% CI −0.618 to +0.521), a win-rate change of −0.320 pp (−0.469 to −0.172) and a deal-in change of −0.641 pp (−0.784 to −0.499).

## Licensing

The modified encoders and sanma policy are distributed under [AGPL-3.0-or-later](../app/src/main/assets/licenses/mortal-agpl.txt) with the corresponding source and build steps above. The project retains its GPLv3 license, with the combination covered by section 13. The unmodified S42 weights are [Apache-2.0](../app/src/main/assets/licenses/s42-LICENSE.txt) with the [upstream notice](../app/src/main/assets/licenses/s42-NOTICE.txt). ONNX Runtime is [MIT-licensed](../app/src/main/assets/licenses/onnxruntime.txt). The deployed app supplies inference locally and requires no additional model download.
