# Sanma in MajsoulMax test.20

The packaged model is [sanma.onnx](../sanma.onnx). Its SHA-256 is
`d47518368bec366712071cafb0f672da5311e184164525442f492b537ed47129`. Both three-player settings share its CPU session. Win prompts are
advisory and opt-in. The APK includes the original four-player S42 asset.
The previous three-player models live under [reference](reference) for
historical training and evaluation. Neither reference file goes into the APK.

We selected **honor16**, the epoch 16 value-honor policy trained above
the frozen watch04 model. It takes some value-honor pon offers that
watch04 declined. It leaves watch04's other actions unchanged on the
same inputs. Changed calls can lead to different future hands.

The selection record identifies this frozen policy from test.19 by SHA-256
`45c1584c7a6adfe374542d5042a6a810450586f8afa1354bf60c8d398e00b408`.
The single file in test.20, **honor16-y**, adds a learned correction for
rare win offers. The correction changes only the win score. All match
comparisons use the original selection names. The final export is checked
against the selected policy in the separate replays described below.

The selection used the 2,048-wall first set. Compared with watch04, it
earned three fewer firsts in 6,144 paired seat results but finished last
34 fewer times. It led on hand wins and mean final points and had the
lowest last-place rate. Its gain in hand-win rate over watch04 was 0.505
percentage points. Deal-ins rose by 0.080 points and large deal-ins by
0.019. Its overall first-place rate was essentially tied with watch04.
The one-shanten candidate shape04 did not improve either primary rate
over watch04. We kept just one model in the app. The experiment archive
includes the selection record, further tables and uncertainties for the
locked weights, with no pooling across rule sets or opponents.

## One-shanten play

The starting point was watch04. This policy descends from the corrected
joint Tenhou run, self-play and the earlier push/fold experiments described
in [the training history](../README.md). Its ordinary decisions and its
ability to score ron and tsumo live in the same network.

We recovered 212,714 public one-shanten discard decisions from three sets
of watch04 games. [shape_cases.py](shape_cases.py) hides other hands and
draws before reconstruction. [shape_options.py](shape_options.py) picks a
single competing legal tile based on the public v5 features. The candidate
must be near the frozen score and improve the estimated chance of winning,
speed to tenpai or hand value under explicit bounds on the other two.
It cannot undo immediate tenpai, enter a wait without an unconditional yaku,
change a special action, override a South-round leader, or push a tile
outside a riichi opponent's river. The nominal point and probability
estimates from the single-player tables are inputs to this comparison.

The rule yielded 8,595 candidate decisions. A stable hash of the public
decision index and game identifiers retained one opportunity per hand.
All seats of a wall stayed on the same side of the split. There were
4,197 training positions on the first two sets and 2,191 development
positions on the third.

For each of the 6,388 positions the two continuations used the original
wall and 31 permutations of the still-undrawn live wall. The opponents'
hands, dead wall and public history within a pair were identical. Both
policies reverted to their existing decisions after the intervention.
We also played both continuations on the original wall through the actual
end of the match. The unchanged side had to reproduce the archived scores,
win, deal-in and riichi flags, final scores and number of hands remaining.
These 204,416 pairs of hands and 6,388 pairs of partial matches are
training or development data. They are excluded from the match counts below.

[shape_waits.rs](shape_waits.rs) counts unseen copies of wait tiles with
ron yaku after each discard in a private training build. A two-sided wait
that needs a yaku on one side only counts the qualifying side. Furiten
excludes the whole wait. A declared riichi supplies a yaku, and conditional
yaku such as houtei are excluded. Five or more unseen copies is the wide
wait threshold. Unseen copies may still be in opponents' hands or the dead
wall. An early usable wait appears by the fourth discard including the
intervention. A major deal-in costs at least 8,000 points including a paid
riichi stick.

A small scorer learned first and last probabilities at the next hand from
46,149 public standings in 6,144 earlier matches. It trained on 40,491
snapshots and was checked on 5,658 held out by seed. It replaces estimates
with exact ranks on terminal hands. For the two placement targets the
weight is 80% on the 32 paired hand outcomes, evaluated by that scorer
where necessary, and 20% on the actual match pair. All published match
metrics use observed final results. The scorer is absent from the APK.

[train_shape.py](train_shape.py) fits four small networks to the differences
in eleven outcomes, leaving out one of four training folds per network.
The fold is the wall seed modulo four. [shape_net.py](shape_net.py) takes
64 public features, including score gaps, exposure to both opponents,
unseen tiles, alternative expected values and wait quality. The four
predictions are averaged by concatenating the hidden units. The frozen
weights are checked after training. Checkpoints are exported after epochs
4, 8, 12 and 16. Selection prefers non-increasing deal-ins and major
deal-ins, then positive win and placement signals, then the weighted
development objective defined by `priority` in train_shape.py.

## Opening with a value honor

A second candidate starts independently from watch04.
[honor_cases.py](honor_cases.py) replays the same three sets of early
matches, screening only offers of pon on dragons, the round wind or
the player's own wind. Both choices share the same v5 encoder.
The only legal options must be pon and pass. An immediate ron by another
seat takes precedence over the call. Any riichi declaration, including
the discard used to declare, rules out an intervention. The hand must be
one to three steps from tenpai with at least 19 tiles left in the wall.
The gate protects furiten, the South-round leader, opponents showing at
least two melds and the parent's original pon decisions. The parent must
favour pass by at most three logit units.

We found 14,007 decisions including both calls and passes. The same stable
selection procedure left 12,918 hands, with 3,204 passes eligible for
training or development. [honor_arena.py](honor_arena.py) forks the public
decision after the opponent's discard. The first branch passes, the second
takes the pon and the frozen policy chooses the subsequent discard. Acting
on the same tile pair guarantees at least one yaku on a completed hand.
[honor_rollout.py](honor_rollout.py) generates 16 pairs of continuations
per decision, one on the original wall and 15 randomizations, plus the
actual match finish on the original wall for each action. These 51,264
pairs of hand outcomes and 3,204 match continuations are separate from
the one-shanten training records. The first 254 positions in the training
partition were explored in a pilot. They count once in the training set
and do not enter the independent match evaluations.

The split is 2,161 training hands and 1,043 development hands.
[honor_net.py](honor_net.py) uses 46 public features, including the
number of visible bonus tiles, whether the tile is an improving draw,
point differences, pairs and the estimated value of staying closed.
It may promote pon only when the hand is one step from tenpai, the
offered tile can improve the hand, or the observed bonus estimate
including double winds is at least two. This estimate can change after
discarding. The network leaves all other logits untouched.
[train_honor.py](train_honor.py) uses the same four folds and supervised
outcomes, replacing the generic ready-hand target with a net gain of
8,000 points or more on a win. Its development rule prioritizes gains
in wins, score and blended firsts with limited extra deal-ins. It allows
up to one additional deal-in per ten extra wins, and one major deal-in
per sixteen. These are model selection preferences for the experiment.

On the development set, honor16 promoted 583 of 1,043 passes. In those
9,328 paired single-hand continuations it gained 1,772 wins at a cost of
63 extra deal-ins, including 52 major ones. The mean gain per hand was
626 points, with a paired 95% interval of 421 to 829 points. Wins worth
8,000 net points or more fell by 3.09 percentage points in this subset.
For the 460 retained passes, forcing a pon would have cost 280 points per
hand on average. These are conditional estimates on data used to select
the checkpoint. Their denominators differ from the full-match results.

### What happened in the first hand where the policies diverged?

For every paired seat in the selection and independent sets, the archive
compares the first action that differed. The two arms share the entire
history up to that discard. Each difference was a pass by watch04 and
a pon by honor16. The audit uses the dealer, seat and round to check
that the offered tile supplies a yaku, independently of the v5 encoding.
It then compares actual settlements in that hand. The arms follow their
respective policies for all subsequent decisions, so the differences may
include follow-up choices as well as the initial pon. These are conditional
statistics on changed hands, separate from averages over every hand.

On the selection walls 1,089 such hands included 729 dragon calls, 193
seat winds, 123 prevailing winds and 44 double winds. The last three
groups are mutually exclusive. The change gained 178 wins, including
51 fewer wins worth at least 8,000 points, with 42 additional deal-ins.
The number of large deal-ins stayed at 102. Average net points grew by
185, with a paired 95% interval of -355 to +718. This estimate remains
uncertain. For the public event histories, each arm's outcomes and the
independent repeat, see `pon_review.py` and `pon_confirm.py`.
The latter script replays all 9,216 independent seat pairs to recover
those histories. They contribute no new walls to the experiment.

## Export and cross-checks

[shape_mobile.py](shape_mobile.py) splits the exported batch-one graph into
ONNX If branches. It only skips a correction if a necessary condition
is absent. The complete guards remain inside each branch. The regression
suite compares the full and mobile ONNX scores on public game states and
exercises the JNI runtime, and verifies that all off-scope decisions are
unchanged on the 47,128-row Tenhou holdout.

For the first 2,824 chronological positions, the host JVM also feeds
public event prefixes and the player's own tiles to the app's Rust
encoder. It checks the entire legal mask and uses the app's native C++
inference wrapper to compare actions with the Python engine. Every
predicted riichi includes a second comparison of the resulting discard.
The remaining 512 positions exercise the one-shanten branch.
The separate QEMU fixtures use the signed APK's two ARM ABIs, including
its encoder, inference wrapper and ONNX Runtime. The driver supplies the
JNI array callbacks, and logcat calls go to standard error. It repeats
the 2,824 states and adds 61 targeted cases, the missed yakuman and 36
additional yakuman cases spanning nine families, two win types and two
riichi states. The 2,922 cases include 75 decisions with a second discard
after riichi. This is an emulated native
inference test with Android 13 Bionic. It does not test a whole Android
device, the UI or a live game.
[check_honor.py](check_honor.py) separately checks 704 real call
opportunities per checkpoint, including calls retained from watch04.

## Match evaluation

In the first two sets both opponents use the former test.18 default model with the same legal-action
mask. For the all-reference arm one game produces all three identical-policy
seat results. Each challenger plays three separate matches on that wall,
one in each seat. All agents accept legal wins for the main comparison.
When the experimental setting is off, the app only shows that a win is
available. The simulated decision to take it is an evaluation convention.

| Set | Wall seeds | Match rule | Complete matches |
|---|---|---|---:|
| Selection | 3400000–3402047 | 35,000 start, 30,000 target, abort at three riichis | 26,624 |
| Independent check | 3600000–3603071 | 35,000 start, 40,000 target, three riichis continue | 39,936 |

The reference arena can ask for one further action between acceptance
of the third riichi and its abortive draw. [evaluate_shape.py](evaluate_shape.py)
checks the offer and settlement counts separately. The second set changes
both this rule and the end threshold. It measures robustness under a
different rule set, without isolating the effect of either rule.

[shape_direct.py](shape_direct.py) additionally seats each new candidate
with attack08 and watch04 under the second rule set. Each wall from 3800000 to
3802047 is played in all six seat orders, giving 12,288 full matches per table and 24,576 in total. The summaries keep the six orders of a wall together and check
score conservation, rank tie breaks, hand counts and double ron.
A high-scoring win requires a hand win with a net gain of at least 8,000
points including sticks. The denominator includes all hands. The paired
direct comparison of the two challengers fixes the other two players and
uses the same wall and every seat permutation.
These results test the choice against other opponents. They are reported
separately from the measurements against the former app.

### North after riichi

The first attempt at the transfer comparison stopped on wall 4005676.
West declared riichi on seven pairs waiting for White with a pair of Norths.
After drawing 4s, the port allowed extracting a held North. It then let the
player extract the second North on another non-North draw. The port kept
the old waits and eventually requested a ron that could not be scored.

[arena.py](arena.py) now checks the v5 riichi-accepted plane and the
permitted discard, which uniquely identifies the draw after riichi. It
removes the simulator's nuki option when that draw is not North. It never
creates a new option. The ONNX input, returned mask and action observer
agree. A separate log check rejects a post-riichi nuki by any seat unless
its draw was North. The app already consults the client's operation list.
Its regression replays the held pair and checks that it can still ron on White.

After the correction we rerun every table with the original seeds,
including the previously failing wall. All stages record
`riichi_north=drawn_only`. The original selection record and its matching
`selection-screen.json` identify the policy chosen before this finding.
The corrected selection results and all action counters were identical to
the original results. In the independent check eight of the 39,936
settlements changed, two for each challenger. All four challengers
used the same corrected rules and seeds. The two mixed-seat tables
changed on seven matches with shape04 and eight with honor16.
We regenerated all 51,264 value-honor hand pairs and 3,204 match pairs
with the new rule, obtaining byte-identical input files.
Retraining the four checkpoints and the yakuman correction produced the
same nine ONNX exports, including the exact APK weight file. The archive
records these digests in `recheck.json`. Older self-play models remain fixed
inputs. These results do not establish that every historical trajectory
would be unchanged.

### Locked test against two watch04 opponents

The selection record fixes the mobile ONNX SHA-256 and the digest of the
selection results. It predates the completed confirmation and mixed-seat
results. For a new opponent group, [shape_transfer.py](shape_transfer.py)
specifies 8,192 fresh walls from 4000000 to 4008191 and the second rule set.
Each wall produces one watch04 self-play match, three with attack08 and
three with honor16, each of those rotating the challenger. These 57,344
matches hold the other two seats fixed at watch04 for the primary contrast.
For each wall we reconstruct the two large settlement counts per seat
from the game log, checking the final scores and deal-in counts.

We fixed two primary differences for this set, honor16 minus attack08
in first-place and hand-win percentages. We keep all three seats together
and use 20,000 paired bootstrap replicates. To allow for the two outcomes,
we give each a two-sided 97.5% interval using a Bonferroni correction.
These are approximate simultaneous 95% intervals for that single pair of
policies in these conditions. The remaining comparisons are descriptive.

### Results used to select the underlying policy

| Policy | First | Win | Deal-in | Large deal-in | Last | Mean points |
|---|---:|---:|---:|---:|---:|---:|
| test.18 | 33.333% | 29.797% | 14.990% | 8.915% | 33.333% | 35,000.0 |
| attack08 | 34.082% | 29.908% | 15.223% | 9.054% | 33.447% | 35,112.4 |
| watch04 | 35.107% | 29.627% | 14.637% | 8.656% | 32.943% | 35,265.4 |
| shape04 | 35.075% | 29.602% | 14.620% | 8.642% | 33.105% | 35,239.9 |
| honor16 | 35.059% | 30.132% | 14.717% | 8.675% | 32.389% | 35,441.9 |

All figures in this table come from the first set. On those walls,
honor16 gained 60 firsts over attack08. The hand-win difference was
+0.223 percentage points. High-value wide-wait riichi chases were more
frequent for honor16, but a chase rate is not a measure of win probability.

Against a riichi declarer in a hand where the player was not already
in riichi, honor16 dealt into that player 12.52% of the time, compared
with 12.21% for watch04 and 13.45% for attack08. This is a measurable
defensive cost relative to watch04 even though the overall major-loss
rate was similar. The other three match sets serve as independent checks
of the locked deployment choice.

### Independent check against two test.18 opponents

The table below includes 9,216 seat results per policy. The reference
uses all three seats of the 3,072 self-play games. Each challenger
rotates through those seats in separate matches on the same walls.

| Policy | First | Win | Deal-in | Large deal-in | Last | Mean points |
|---|---:|---:|---:|---:|---:|---:|
| test.18 | 33.333% | 29.990% | 15.293% | 9.080% | 33.333% | 35,000.0 |
| attack08 | 34.484% | 30.293% | 15.504% | 9.210% | 33.008% | 35,489.8 |
| watch04 | 34.397% | 29.937% | 14.784% | 8.722% | 32.346% | 35,588.1 |
| shape04 | 34.429% | 29.981% | 14.772% | 8.705% | 32.411% | 35,587.1 |
| honor16 | 34.299% | 30.429% | 14.795% | 8.756% | 32.042% | 35,707.2 |

Compared with attack08, honor16 gained 0.14 percentage points in hand wins
and lost 0.18 in first places. Both 95% intervals included zero. Deal-ins
fell by 0.71 points and last places by 0.97. Against watch04, the hand-win
gain was 0.49 points with a 95% interval of +0.39 to +0.60. Overall deal-ins
rose by 0.01 points, with an interval of -0.07 to +0.09. Among hands facing
riichi before declaring, the rate of dealing into the declarer rose by
0.24 points relative to watch04 and fell by 1.36 relative to attack08.
All values come from simulator games. The experiment archive gives the
complete tables, paired differences and numerical records.

[shape_blocks.py](shape_blocks.py) also checks every eight-wall batch against
the per-seat results. For counters available only by batch, such as large
losses and chasing with strong waits, it resamples entire paired batches.
The denominator for an action rate is the number of those opportunities
encountered by the policy. These rates describe each strategy's decisions
and reflect different opportunities as well as play.

First and last use matches as denominator. Win and deal-in rates use
settled hands. A double ron charges the discarder once for that hand.
Confidence intervals use 10,000 bootstrap replicates of the wall seeds, with
all three seats kept together and policies paired. These intervals
are metric-specific except for the two adjusted intervals above. They describe
the tested opponents and starting walls. Human opponents and
a different client rule set can yield different results.

### All three policies at the same table

Each of the following rows describes one of the players in the same
12,288 mixed-seat games. Each policy played every seat on every wall.

| Policy | First | Win | Deal-in | High-scoring win | Last | Mean points |
|---|---:|---:|---:|---:|---:|---:|
| attack08 | 33.333% | 29.759% | 15.042% | 16.643% | 33.976% | 34,797.3 |
| watch04 | 33.236% | 29.397% | 14.312% | 16.351% | 33.162% | 35,036.0 |
| honor16 | 33.431% | 29.971% | 14.281% | 16.324% | 32.861% | 35,166.7 |

The selected policy had 12 more firsts than attack08 and a 0.21 percentage
point advantage in hand wins. Both 95% intervals included zero. It dealt
in less often (-0.76 points, interval -1.00 to -0.53). Its rate of wins
with net gains of at least 8,000 was also lower (-0.32 points, interval
-0.54 to -0.10). Replacing shape04 with honor16 while keeping attack08
and watch04 fixed raised the observed hand-win rate by 0.39 points
(interval +0.28 to +0.50). The first-place difference was +0.26 points
(interval -0.09 to +0.62).

### Separate test of pushing against riichi

[shape_push.py](shape_push.py) found 463 one-shanten hands with a single
riichi opponent and estimated conditional win value of at least 8,000.
In each, attack08 would discard a tile outside the riichi player's river
and watch04 would choose a tile from it. Only this one discard changed.
The rest of each continuation used watch04. In 14,816 paired hands,
pushing gained 3.04 percentage points of wins and 9.43 of deal-ins.
Average net points fell by 93, with a paired 95% interval of -319 to
+122. There was no clear first-place benefit on the 463 match pairs.
This evidence applies to that narrow subset. The experiment contributed
no labels to the two training runs and no games to the match totals.

## Optional win advice

[shape_agari.py](shape_agari.py) separately checks the experimental switch.
The main evaluation records the unforced choice on every legal ron or tsumo
before simulating acceptance. With deterministic players, a block in which
the candidate would accept every win has the same trajectory either way.
We replay every eight-wall block containing a potential refusal from the
start with unconstrained win decisions, plus one unchanged control block
per candidate and rule set. Opponents still accept legal wins. These replays
replace the corresponding blocks in the sensitivity check only and add no
new independent matches.

On the selection walls, honor16 would have taken all 7,975 ron and 7,792
tsumo offers. An offer need not be settled under the first simulator's
three-riichi rule. On the independent check the model would have passed
one of 23,920 win offers. On wall 3602925 in South 3 it preferred to
discard 9s even though it could tsumo Thirteen Orphans. The seat earned
1,000 points instead of 24,000 and remained second. This finding prompted
a separate correction after selection. It does not justify changing the
choice between shape04 and honor16. Win advice remains off by default.

### Correction in test.20

[rare_hands.py](rare_hands.py) and [rare_samples.py](rare_samples.py)
generate public states with a legal win in nine structural yakuman families.
These cover Thirteen Orphans, Four Concealed Triplets, Big Three Dragons,
Little and Big Four Winds, All Honors, All Terminals, All Green and Nine Gates.
The encoder must offer ron or tsumo. The player's concealed tiles, including
the offered tile on ron, must total 14. Open hands and concealed kans are
outside this correction. The detector checks a pair wait for ron on Four
Concealed Triplets. The app also requires the actual game offer.

[train_rare.py](train_rare.py) trains 18 offsets and one slope on 13,600
generated win decisions for 320 Adam steps. A nonnegative adjustment uses
the best competing legal score and averages offsets for overlapping patterns.
[rare_net.py](rare_net.py) appends this branch to the fixed ONNX graph and
can remove it again to recover the exact parent bytes. It also bounds the
adjusted win margin for qualifying inputs in real arithmetic.

[check_rare.py](check_rare.py) checks 27,200 separately generated cases,
half ron and half tsumo. A quarter have already declared riichi, a setting
excluded from the correction training set. The parent missed 264 tsumos
including 256 Thirteen Orphans, five All Honors and three Little Four Winds.
The exported model took every tested win. When the original win is masked,
the scores match the parent exactly. They also match on 3,336 ordinary
test positions and 61 targeted fixtures. In 47,128 held-out Tenhou rows
only three of 1,151 win offers met this narrow condition. These deliberately
enriched synthetic cases do not estimate the frequency of missed wins in play.

[rare_replay.py](rare_replay.py) tests the final export on 6,144 selection
and 9,216 confirmation matches with its own win choices enabled. It also
runs 12,288 mixed-seat and 24,576 transfer matches with the original
acceptance convention. Each of the 52,224 replays checks the recorded
seat outcomes against the original comparison. The replays contribute no
additional independent matches. The original confirmation case motivated
the correction, so its replay is a regression test. The archive keeps the
parent and updated results separate.

## Reproduction

The corresponding experiment archive includes the reference checkpoints,
compact public observations, outcomes and the scripts for reconstructing
the numbers. It contains no account data. The app can be built with the
checked-in weights without running the following optional experiments.

Use Python 3.12, NumPy 2.3.5, CPU PyTorch 2.8.0, ONNX 1.19.1 and ONNX
Runtime 1.23.2 and zstandard 0.25.0. From the extracted archive run the following commands
in a shell with the dependencies installed. The training replay works
from the archived samples without Rust or the earlier full replay logs.

```sh
export tr="$PWD/MajsoulMax-xposed/mortal/training"
export work="$PWD/experiment"
export PYTHONPATH="$tr"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
sha256sum -c SHA256SUMS
python "$work/retrain.py"
python "$tr/train_rare.py" "$work" --verify
python "$work/audit.py"
```

To regenerate trajectories, first build the cached sanma arena as in
[the training history](../README.md). Let `cache` be its absolute output
directory. Use a clean `run` directory and copy the three source models
from `experiment/pool` into `run/pool`. The optional initial data extraction
commands below use the earlier 1,024-seed final replay directories for
South, tempo, watch, strike and value, in that order. The compact archive
already supplies `standings.npz`, `cases.npy`, `cases.json.gz`,
`historical.npy`, the independent `push` inputs and all paired outcomes.

```sh
export PYTHONPATH="$cache:$tr"
python "$tr/shape_equity.py" "$run" "$south" "$tempo"
python "$tr/shape_cases.py" "$run" "$watch" "$strike" "$value"
python "$tr/shape_options.py" "$run"
python "$tr/shape_push.py" "$run" collect
python "$tr/shape_arena.py" "$cache" "$run/branch"
python "$tr/south_arena.py" "$cache" "$run/tail"
python "$tr/shape_extended.py" "$cache" "$run/extended"
for dir in "$run" "$run/push"; do
  PYTHONPATH="$run/tail:$tr" python "$tr/strike_rollout.py" "$dir" matches
  PYTHONPATH="$run/branch:$tr" python "$tr/shape_rollout.py" "$dir"
done
python "$tr/shape_push.py" "$run" report
python "$tr/shape_mobile.py" "$run"
python "$tr/train_shape.py" "$run"
python "$tr/honor_cases.py" "$run/call" "$watch" "$strike" "$value"
python "$tr/honor_arena.py" "$cache" "$run/call"
for game in hands matches; do
  PYTHONPATH="$run/call:$tr" python "$tr/honor_rollout.py" "$run/call" "$game"
done
python "$tr/train_honor.py" "$run"
python "$tr/analyze_honor.py" "$run"
python "$tr/check_honor.py" "$run" "$joint_shards"
python "$tr/check_shape.py" "$run" "$joint_shards"
python "$tr/check_shape_mobile.py" "$run" watch04 --records "$watch"
best=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' "$run/run/train.json")
python "$tr/check_shape_mobile.py" "$run" "$best" --bench
pon=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' "$run/run/honor.json")
python "$tr/check_shape_mobile.py" "$run" "$pon" --bench
python "$tr/evaluate_shape.py" "$run" screen
python "$tr/analyze_shape.py" "$run"
python "$tr/shape_blocks.py" "$run" screen
python "$tr/shape_agari.py" "$run" screen
PYTHONPATH="$run/extended:$tr" python "$tr/evaluate_shape.py" "$run" confirm
python "$tr/shape_blocks.py" "$run" confirm
PYTHONPATH="$run/extended:$tr" python "$tr/shape_agari.py" "$run" confirm
PYTHONPATH="$run/extended:$tr" python "$tr/shape_direct.py" "$run"
# The locked test requires a byte-identical selection result.
cp "$work/selection.json" "$work/selection-screen.json" "$run/"
PYTHONPATH="$run/extended:$tr" python "$tr/shape_transfer.py" "$run"
# A separate calibration uses the frozen selection and synthetic positions.
cp "$work/optional-hand.json" "$run/"
mkdir -p "$run/host"
cp "$work/host/honor16.tsv" "$run/host/"
python "$tr/rare_samples.py" "$run" train
python "$tr/rare_samples.py" "$run" check
python "$tr/train_rare.py" "$run"
python "$tr/check_rare.py" "$run" --full --holdout "$joint_shards"
python "$tr/rare_replay.py" "$run" screen
for stage in confirm mixed transfer; do
  PYTHONPATH="$run/extended:$tr" python "$tr/rare_replay.py" "$run" "$stage"
done
```

The `joint_shards` directory is the checked fixed Tenhou set used by the
earlier experiments. Runs on different library versions or CPUs can
differ near tied scores. Use a separate directory when changing any inputs.
