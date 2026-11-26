# V2 Combat and Corrective Imitation

**Decision:** Keep `combined40` as the development-nominated V2 research candidate;
keep `imitation-v1` on public `main` at `4afb3d134303714b4427eafbb9c5da2940b3a880`.
The blend improved the mixed holdout, but did not improve survival or exits on
the public subset. This is not a hidden leaderboard result and is not a promotion.

## Combat Audit

Replayed the recorded inputs for all 16 deaths on Freedoom II MAP01-MAP10.
Position, health, kills and damage matched on all 6,488 decisions. The audit
does not rerun the policy, use these trajectories for labels, or identify a
killing actor. [Per-decision data](v2-combat-runs/death-audit.zip) records the
native engine counters and telemetry for each replay.

| Signal | Measured in 16 death episodes |
| --- | --- |
| Visible enemy engagements | 95 contiguous visible spans; nearest enemy median 279 world units, or 327 on ammo-spending decisions with an enemy visible |
| Attacks and hit evidence | 1,305 attack decisions (20.1%); 699 with a visible enemy. 243 decisions had a net ammo drop (246 rounds); 44 of those decisions registered a hit. 85 engine hit increments and 831 damage dealt in total |
| Attacking on fists | 545 attack decisions on fists; other ammo was present after all 545. On 298 with an enemy visible, 267 had the enemy over 64 units away. Only one empty-selected-ammo attack was on a ranged weapon |
| Movement during attack | 578/1,305 included movement input, 197/1,305 strafe input; 1,153 displaced at least one unit, including inertia |
| Projectile exposure | When a visible projectile was within 192 units, 32/191 decisions had strafe input and 22/191 registered damage. This is not a projectile hit attribution or dodge-success rate |
| Stalls | 134/3,201 movement inputs displaced less than one world unit, a collision proxy, not an engine collision count |
| Damage | 1,165 damage during the 95 visible spans (12.26 per span), 1,788 total |
| Last eight decisions | An enemy was visible in 14/16 deaths and a projectile in 7/16; visibility is not evidence of the source of the fatal hit |
| Resource pressure and recovery | 634 decisions at HP <=25; only six positive net HP changes. On 11/88 visible-enemy ammo-loss decisions without a hit and with eight further decisions, the next eight registered a hit or an HP gain |

The telemetry supports correcting inappropriate weapon choice and movement
around enemies before adding architecture. Ammo loss can underestimate rounds
spent when an item is picked up; hits can arrive after a delay and a single
shot can produce multiple hits. The 44/243 figure is not shot-level accuracy.

## What Trained

The training-only expert uses local observations and simulator instrumentation
to label aim, strafing and projectile avoidance, weapon switching, obstacle
recovery, pickups, door approaches and switch or exit use. Generated maps give
the expert a route and known trigger geometry; public training maps use a
local teacher. The collector keeps the actual executed previous action separate
from the target action, including for learner-controlled decisions. Each round
fits the existing spatial policy on the growing aggregate plus all 8,608
original demonstration decisions. The expert and privileged inputs never run
inside `DoomAgent`.

Procedural families include narrow corridors without ammo pickups, ambushes
around a solid island, and encounters followed by ordinary doors, keys or remote
switches. Enemy types, placement, room dimensions, spawn heading, lighting and
map frame vary. Maps retain normal starting health and ammo. Low health and
resource pressure arise during collection, not via a modified engine. DAgger
recorded 962 decisions at <=30 HP and the combat specialist 494. Public
MAP05/06/11/12 are existing training maps. The old MAP01-MAP10 benchmark was
used to diagnose failures only, not to select hyperparameters or label its
recorded actions. All ten development and final layouts passed the mechanical
exit check with enemies removed; evaluation used the original maps with enemies.

| Run / round | Teacher probability | New labels | Learner actions | Train rows per epoch | Optimizer batches | Collect + fit wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DAgger 1 | .60 | 2,335 | 913 | 10,943 | 602 | 21.69 s |
| DAgger 2 | .25 | 3,048 | 2,282 | 13,991 | 770 | 26.37 s |
| DAgger 3 | .00 | 3,674 | 3,674 | 17,665 | 973 | 20.48 s |
| Combat 1 | .50 | 1,658 | 858 | 10,266 | 567 | 21.09 s |
| Combat 2 | .00 | 2,808 | 2,808 | 13,074 | 721 | 20.93 s |

DAgger collected 9,057 labels over 42 episodes in 68.56 s. Combat collected
4,466 over 18 episodes in 42.03 s. Each fit ran seven epochs at batch 128 on CPU
and retained the lowest original demonstration validation loss. The standalone
models use the same spatial architecture, with different existing initializations
and curricula, so this is not a controlled ablation of either factor. Fixed-logit
blends add 20% or 40% new-policy weight split equally between the specialists.
There is no runtime combat trigger, handcrafted action selection, or routing.
Temporal attention, recurrent variants, learned gating, extra predictive heads
and PPO were not run in this screen.

## Paired Tournament

Each model used the same maps, environment seeds, tick caps, four-tic action
repeat and checkpoint-specific temperature. The evaluator mirrors `DoomAgent`
sampling and state reset, including fixed action RNG seed 1729; the paired seed
variation is in the environment, not sampling RNG. Survival means the episode
ended without death, including a timeout. The 128-unit coverage includes spawn
and sampled decision positions (excluding engine-reset coordinates on exits).
It is not identical to the earlier benchmark's sampling. The three local
profiles use tier weighting, 64-unit training cells and different event
weights. They are neither the competitor's proxy nor the official score.

Development used five generated maps and Freedoom II MAP15/16 at seed 211,
with caps 1600 and 3000 tics respectively.

| Model | Exits | Survived | Kills/ep | Cells/ep | Damage/ep | Progression proxy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0/7 | 1/7 | 0.57 | 3.86 | 106.00 | 1.92 |
| Imitation-v1 | 0/7 | 1/7 | 0.86 | 4.43 | 105.00 | -2.23 |
| DAgger | 2/7 | 5/7 | 2.43 | 8.43 | 55.14 | 31.99 |
| Combat | 0/7 | 5/7 | 1.71 | 7.71 | 58.86 | 16.35 |
| Combined20 | 0/7 | 3/7 | 1.57 | 5.71 | 88.29 | 5.96 |
| Combined40 | 2/7 | 4/7 | 2.00 | 8.57 | 87.86 | 35.38 |

The selection rule required a positive gain on every overall profile, a public
profile floor of -3, no loss of survival, no drop of more than .25 kills/episode,
at least 85% of baseline coverage and no drop in the combined rate of exits,
keys, lock opens and door traversals. Combined40 won by minimum across-profile
gain (+29.68 vs. +26.75 for standalone DAgger). The nomination was saved before
the final evaluation.

The final suite used five fresh procedural layouts, each with an extra branch,
and the previously unused Freedoom II MAP17-MAP20. Seeds were 487 and 809,
with caps of 1600 and 4200 tics respectively. All five models completed 18
episodes each; Combined20 was development-only. Finals took 76.53-94.26 s per
model with overlapping jobs.

| Model | Exits | Survived | Kills/ep | Doors opened / traversed | Cells/ep | Damage/ep | Completion / Progression / Combat-exploration |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0/18 | 2/18 | 0.78 | 0 / 0 | 8.94 | 105.83 | 0.09 / -1.57 / -1.97 |
| Imitation-v1 | 0/18 | 2/18 | 2.39 | 2 / 1 | 8.44 | 102.17 | 5.22 / 4.86 / 14.19 |
| DAgger | 2/18 | 9/18 | 3.06 | 6 / 4 | 11.56 | 86.56 | 21.93 / 26.76 / 40.80 |
| Combat | 0/18 | 12/18 | 2.83 | 1 / 1 | 11.44 | 67.67 | 11.22 / 15.06 / 31.52 |
| Combined40 | 1/18 | 9/18 | 2.83 | 7 / 3 | 12.50 | 84.56 | 12.89 / 16.74 / 32.41 |

Combined40 passed the frozen mixed-suite criteria: worst overall profile gain
+7.66, worst public profile change -1.67. Versus imitation-v1, the paired
layout-cluster bootstrap (20,000 draws, nine layouts) estimated +38.9 points of
survival (95% interval +11.1 to +66.7) and +4.06 cells (1.78 to 6.44). Exit and
kill differences include zero. Standalone DAgger scored highest across all
three final profiles, with both exits on the same procedural door layout. The
specialist reached the 60% mixed survival target. Neither the nominee nor any
other policy reached 4.3 kills/episode. These final results did not change the
nomination or the blend.

On the four public layouts, every model had zero exits. Combined40 had the
same survival as imitation-v1 (2/8), fewer kills (30 vs. 33), and more damage
per episode (103.63 vs. 84.25) despite opening five additional doors and
covering four more cells per episode. The specialist survived 4/8. Combined40's
only exit was the procedural corridor, not a complex-map exit. Four public maps
cannot establish robust transfer. Full paired rows, per-map outcome and timings,
bootstrap intervals, nomination and training logs are in [the archive](v2-combat-runs/).

## Reproduce

Run from the repo root with the Python 3.13 CPU environment described in
[README](../README.md). This run used ViZDoom 1.3.3 and PyTorch 2.15 CPU on WSL.
Use a new `$V2` each time. Use the archived checkpoints instead of fitting again
to reproduce the tournament on the exact evaluated weights.

```bash
git lfs fsck
V2=runs/v2-reproduction
BC=training/checkpoints/imitation-v1
REL=submission/weights
DEP=$REL/imitation-v1.pt
BASE=runs/imitation-v1
mkdir -p "$V2"
# Run only if the original train.npz and dev.npz are absent:
python -m training.imitation collect --run "$BASE" --count 16 --dev-count 3 --workers 4
# Requires results.json and decision-traces.jsonl.gz from the original head-to-head:
python -m training.combat_audit --benchmark runs/freedoom2-head-to-head-4afb3d1 --output "$V2/audit.json"
python -m training.dagger_v2 --kind dagger --base-demos "$BASE" --initial "$BC/spatial.pt" --learner "$DEP" --output "$V2/dagger"
python -m training.dagger_v2 --kind combat --base-demos "$BASE" --initial "$BC/spatial-public.pt" --learner "$DEP" --output "$V2/combat"
for n in 20 40; do
  python -m training.v2_tournament combine --release "$DEP" --learners "$V2/dagger/round-3.pt" "$V2/combat/round-2.pt" --fraction ".$n" --output "$V2/combined$n.pt"
done

C=training/checkpoints/v2-combat
models=(--candidate "original=$REL/best.pt" --candidate "imitation-v1=$DEP"
        --candidate "dagger=$C/dagger-round-3.pt" --candidate "combat=$C/combat-round-2.pt"
        --candidate "combined40=$C/combined40.pt")
python -m training.v2_tournament evaluate --split dev "${models[@]}" --candidate "combined20=$C/combined20.pt" --output "$V2/dev.json"
python -m training.v2_tournament nominate --reports "$V2/dev.json" --output "$V2/nomination.json"
python -m training.v2_tournament evaluate --split final "${models[@]}" --output "$V2/final.json"
python -m training.v2_tournament compare --nomination "$V2/nomination.json" --reports "$V2/final.json" --output "$V2/paired-final.json"
python -m training.validate_candidates "${models[@]}" --candidate "combined20=$C/combined20.pt" --output "$V2/validation.json"
python -m pytest -q
```

The test suite passed 62 tests. The official local CPU validator passed all four new candidates using copies
under the official checkpoint name outside the working tree. Its scratch
directory has no Git metadata, so each candidate log has a size-check warning.
Combined40 measured 4.4 ms p50, 8.9 ms p99 and 246 MB peak RAM in that run.
Docker was unavailable. The [candidate checkpoint](../training/checkpoints/v2-combat/combined40.pt)
has SHA-256 `d250aab2f7a64a56038b819e86e3fae004e4e117652b8e1e2cfcf1b3e56a8cb2`.
