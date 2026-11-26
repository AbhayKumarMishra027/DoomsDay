# Competition Candidate With Imitation

## Rules and Hardware

The organizer's `initial-implementation` branch is pinned at `c354544`,
contract `1.0.0-draft`. Training-only engine access and scripted demonstrations
are allowed. Evaluation must choose actions through trained parameters under the
official observation-only protocol. All teacher and map-generation code lives
under `training/`; the agent imports only its neural model implementation.
The verified fallback is the public `main` commit `8e4de28`, with release
checkpoint LFS SHA-256 beginning `17d3040be7`.

The experiment ran on WSL with 16 logical CPUs, 7.6 GiB RAM and PyTorch
2.15.0+cpu. The Windows adapter is an AMD Radeon RX 7600S. No PyTorch CUDA
backend was available. On 800 stationary decisions on one small held-out
development layout, the wrapper delivered 653 decisions/s without pixel
copies and 508 decisions/s with real RGB/depth buffers. Python used roughly
.6 CPU cores in each probe, excluding the ViZDoom child. The local runtime
budget used short parallel screens and a single 24-update PPO continuation.

## Baseline and Training Audit

The release completed 3/16 development episodes. It collected both keys on
the key tasks but opened neither locked gate. It opened both ordinary doors
and traversed one. It traversed one switch-operated door but missed both
exits. It recorded one kill and one survival in the two combat arenas.
Both public development runs ended in death, with seven kills total.

The PPO rollout used to evaluate each next observation a second time for
bootstrapping. At a time limit the wrapper repeats the last observation,
so that advanced recurrent state on stale input. The revised rollout reuses
the next collected value, uses zero for true terminals, and approximates
timeouts with the value of the last available state. GAE ends at both
boundaries. Factorized action decoding, masking empty entity sets, gradient
clipping and contiguous recurrent sequences remain in place. Approximate
KL is logged. Recurrent chunk burn-in and alternate algorithms were not
needed to screen these feedforward candidates.

## Candidate Pipeline

The teacher completed 112/112 procedural training maps and 21/21
development demonstration maps in 17.3 seconds. A separate procedural
test seed range was held out. The demonstrations contain official
observations, previous legal buttons and the next teacher action.
The teacher approaches doors, releases USE between presses, waits for
clearance, detours for keys, backtracks and activates remote or exit
switches. Combat examples handle one or two enemies.

Three 18-epoch clones used the same 8,608 training decisions and 1,551
development decisions. The telemetry clone trained in 25.9 seconds,
the RGB clone in 45.9 seconds, and RGB plus depth in 52.9 seconds.
The two pixel branches use 32 by 54 samples and small convolutions.
Controlled inputs use real RGB and depth buffers. An auxiliary head
predicts an imminent teacher door or exit interaction. It is discarded
after training. The spatial without-auxiliary run provides a control.

| Development checkpoint at .55 | Exits | Survival | Completion | Progression | Combat/exploration |
| --- | ---: | ---: | ---: | ---: | ---: |
| Release at .75 | 3/16 | 13/16 | 24.13 | 28.34 | 33.18 |
| Spatial cloning | 6/16 | 16/16 | 41.93 | 49.18 | 47.92 |
| RGB cloning | 7/16 | 16/16 | 40.04 | 45.15 | 44.89 |
| RGB + depth cloning | 6/16 | 16/16 | 28.99 | 32.43 | 33.87 |
| Release + 25% spatial at .75 | 7/16 | 14/16 | 43.23 | 49.87 | 52.93 |
| Release + 50% spatial at .75 | 10/16 | 14/16 | 61.61 | 67.33 | 69.14 |

Greedy spatial cloning scored zero exits. All three procedural clones
survived the two public development maps without recording a kill.
They learned useful simulated skills but often stayed near spawn on
larger maps. The visual branches did not outperform telemetry across
these game-play profiles. The logits blend combines trained policies
with fixed weights. It adjusts no action based on geometry or map identity.

Two transfer experiments addressed that gap. Public teaching on MAP05/06/11/12
recorded 5,031 additional decisions, 59 kills, 21 door openings, 6/12
survivals and no exits, so it supplies combat and traversal labels rather
than exit demonstrations. A separate PPO run mixes those same public
training maps with fresh procedural tasks and uses a decaying behavior-
cloning anchor. Its training-only novelty ceiling is below the exit reward.
Neither geodesic shaping nor DAgger was added after these screens; the run
uses route demonstrations and sampled PPO interactions instead.

| Follow-up development checkpoint | Exits | Survival | Completion | Progression | Combat/exploration |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spatial cloning without auxiliary loss | 4/16 | 16/16 | 27.01 | 31.28 | 32.01 |
| Public-distilled spatial at .55 | 6/16 | 16/16 | 38.37 | 45.32 | 48.70 |
| Public-distilled spatial at .75 | 8/16 | 15/16 | 53.43 | 61.51 | 61.75 |
| Release + 25% public-distilled | 13/16 | 14/16 | 86.97 | 95.52 | 97.44 |
| Release + 50% public-distilled | 7/16 | 14/16 | 42.37 | 49.30 | 48.98 |
| Anchored PPO, final at .55 | 7/16 | 15/16 | 51.43 | 60.45 | 59.69 |

On this seed, omitting the auxiliary loss lowered held-out demonstration
loss from .191 to .169 but reduced successful gameplay, including dropping
locked unlocks from two to zero. The public-distilled fit used 13,639
decisions in 34.9 seconds across ten epochs. PPO completed 18,432 decisions
in 297.6 rollout/update seconds and 568.4 seconds wall clock including
development screening and concurrent CPU work. The largest update-average
approximate KL was .00317. Mix-in public environments took longer than
the stationary procedural probe. We kept full checkpoints and did not
scale PPO further on this host after screening the transfer result.

## Selection Protocol

The local proxies use three published-priority profiles. Each keeps exit
as the largest event, adds a small time and health bonus, and varies the
importance of keys, unlocked doors, traversed door sectors, coverage,
kills, damage and death. These coefficients are sensitivity assumptions
and do not represent the organizer's hidden weights. Exact profiles and
every per-map result are in the JSON reports.

Nomination requires an overall gain under every profile and average
relative public-development loss no greater than 15%. Among eligible
candidates, the largest minimum gain wins. This uses only development
maps and seeds. The final paired suite uses new procedural skill seeds,
four mixed-skill gauntlets and the untouched public Freedoom levels
MAP09/10/13/14. Each map runs seeds 41 and 97. The final suite is used once
for release evidence, not candidate tuning.

The selected model was the original release with a 25% spatial imitation
logit contribution. It finished seven development episodes and averaged
+5.7% on the public profiles. The highest raw development model
(25% public-distilled) lost 25.7% on those public profiles. The anchored
PPO model lost 46.9%. Both missed the predeclared public retention threshold.

## Independent Final Test

Both policies played the same 44 episodes. All 18 generated test layouts
passed a combat-free mechanical exit check. The nominees never used those
checks or the final paired statistics for training.

| Local tier | Episodes | Exits release / nominee | Survival release / nominee | Kills release / nominee |
| --- | ---: | ---: | ---: | ---: |
| 1 Combat and survival | 4 | 0 / 4 | 0 / 4 | 0 / 6 |
| 2 Escape, corridors and rooms | 12 | 6 / 2 | 12 / 12 | 0 / 0 |
| 3 Doors and switches | 8 | 2 / 6 | 8 / 8 | 0 / 0 |
| 4 Keys, mixed-skill and public | 20 | 0 / 2 | 5 / 8 | 29 / 52 |
| **Total** | **44** | **8 / 14** | **25 / 32** | **29 / 58** |

The nominee collected 7 keys versus 4, tied on locked unlocks at 4,
and traversed 13 door sectors versus 9. Mean coverage was 21.05 versus
17.82 cells. Mean damage fell from 49.09 to 41.48. Neither policy exited
the eight public Freedoom or eight mixed-skill episodes. On public
Freedoom alone, the nominee recorded 38 kills versus 22, seven door
openings versus four, one survival versus zero, and the same three
door-sector traversals. It averaged 33.25 versus 30.75 cells. The
escape and rooms exit regressions in tier 2 remain unresolved.

| Final score profile | Release | Nominee | Paired change (95% map bootstrap interval) |
| --- | ---: | ---: | ---: |
| Completion | 20.09 | 37.48 | +17.40 (-6.09 to +41.68) |
| Progression | 23.91 | 44.75 | +20.84 (-3.82 to +45.49) |
| Combat/exploration | 25.80 | 50.66 | +24.86 (-0.32 to +49.04) |

Public-only profiles improved from 7.26 / 7.92 / 19.39 to
14.37 / 17.72 / 40.92. Map-block bootstrap intervals use the mean of
both paired seeds per map and 5,000 draws with seed 321. Intervals on
the three scores still include zero. Coverage, survival, and kills had
positive aggregate intervals. These are preliminary gains on this test
distribution, and the results do not establish hidden-map rank.

The nominee passed the official CPU validator. In isolated staging during
parallel work it used 245 MB and had 7.4 ms median step latency, spending
4.1 seconds of the 21-second episode compute allowance. The warning
was only for Git metadata in the scratch directory. The final fitted
modalities and other finalists passed the validator too. All 59 tests
passed. The candidate is available for submission separately from the
verified release. Public `main` retains the original checkpoint and is
the default branch the organizers' documented scorer reads.

Per-map and per-seed results, development screens, the nomination,
uncertainty, training records, and validator outputs are in
`docs/imitation-runs/`. Model checkpoints are archived via Git LFS
in `training/checkpoints/imitation-v1/`.

## Reproduction

```sh
python -m training.imitation collect --run runs/imitation-v1 --count 16 --dev-count 3 --workers 4
python -m training.imitation fit --run runs/imitation-v1 --output runs/imitation-v1/spatial.pt
python -m training.imitation fit --run runs/imitation-v1 --output runs/imitation-v1/rgb.pt --visual rgb
python -m training.imitation fit --run runs/imitation-v1 --output runs/imitation-v1/rgbd.pt --visual rgbd
python -m training.imitation fit --run runs/imitation-v1 --output runs/imitation-v1/spatial-noaux.pt --aux 0
python -m training.public_teacher --output runs/imitation-v1/public.npz
python -m training.imitation fit --run runs/imitation-v1 --output runs/imitation-v1/spatial-public.pt --extra-demos runs/imitation-v1/public.npz --init-weights runs/imitation-v1/spatial.pt --epochs 10
python -m training.blend_candidates --learner runs/imitation-v1/spatial.pt --output runs/imitation-v1
python -m training.train --updates 24 --eval-every 12 --epochs 3 --feedforward --init-weights runs/imitation-v1/spatial.pt --maps skills --start-stage 3 --episode-ticks 1400 --public-mix .45 --combat-mix .25 --learning-rate .00015 --demo runs/imitation-v1/train.npz --reward-config training/combat-reward.json --run runs/imitation-ppo-v1
python -m training.tournament --split test --candidate release=submission/weights/best.pt --candidate blend25=runs/imitation-v1/blend-25.pt --count 2 --public --gauntlet --output runs/imitation-v1/final-paired.json
python -m training.validate_candidates --candidate blend25=runs/imitation-v1/blend-25.pt --output runs/imitation-v1/validation.json
```
