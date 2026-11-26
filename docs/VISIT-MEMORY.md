# Exploration and Visit Memory

This experiment continues `improve/freedoom-progression` from `c5950d1`.
It compares the public release (A), the preserved feedforward progression
challenger (B), and one visit-memory continuation initialized from B (C).
The public branch, deployed checkpoint, official validator, and agent entry
point are unchanged.

## Diagnosis Before Training

On the four saved release traces, 262 revisit entries had 32 subsequent
decisions available. 128 were immediate A-B-A returns. 195 were followed by
a new cell or a progression event within that window, including some of the
immediate returns. The other 67 had no such progress. MAP02 seed 97 contributed
45 of those 67 and ended with a 198-decision gap without progress. The old
trace lacks exact spawn cells and key events, so this retrospective classifier
can miss long backtracking or small cell-boundary details.

The release turned in 1,246 of 1,851 decisions. Only 78 were turns without
movement. Shuttling while moving is better supported by these traces than
stationary spinning. A high revisit count alone does not show a preference
for familiar corridors. The logged policy samples broad action distributions,
and some revisits are part of productive detours.

Weak novelty is not established. The previous diverse experiment sometimes
paid more novelty than the exit reward, yet discovered no exits. Doubling
the original public tic cap also left exit completion at zero. The 198-step
stall is evidence of a local behavior failure within the available time.
Different map families and the presence of a GRU did not reliably prevent it.
This motivates testing explicit familiarity information. It does not identify
memory, representation, diversity, or episode duration as an isolated cause.
One representation limit is that ordinary rays do not label exit switches.

## Single Targeted Model

C appends a rotation-invariant fingerprint of wall hits, door hits and ray
distances to the existing sensory encoding. It stores 24 fingerprints at
eight-decision intervals, roughly 22 seconds of game history when full.
The learned weighted similarity and a small network summarize matches in
three age bands. A zero-initialized residual starts at the same policy as B.
PPO learns when familiarity should influence each action. The FIFO holds
fixed observation fingerprints, not coordinates or trainable activations,
so samples collected before a PPO update retain their meaning. The official
agent reset clears the added state at each episode boundary.

The training-only curriculum has 20 distinct seeded WADs across forks,
dead ends, loops, ordinary doors, remote switches, and keys in dead ends
that require returning through a visited corridor. The first four stages
focus on exploration without enemies. The final stage adds the ordinary
generated enemies and retains public MAP05/06 as separate training tasks.
All 20 generated maps passed engine reset and a combat-free mechanical
exit probe. The holdout family and public evaluation levels are independent
of the generated training layouts.

The continuation uses the same reward file as B's fine-tuning experiment.
There is no bonus for fingerprint changes. Existing novelty is first visit
to a physical cell and cannot be farmed by rotating or revisiting. The
existing revisit cost may still discourage useful backtracking, and the
novelty ceiling can exceed the exit reward. Neither coefficient was retuned here.

## Evaluation Protocol

The full-budget checkpoint is the nominated C, with the same temperature
(.75) as both references. Periodic development checkpoints are retained.
The test uses identical seeds 41 and 97 on ten diverse procedural layouts
at 2,400 tics and Freedoom MAP01-04 at 4,200 tics. These are local public
benchmarks, previously used for the progression comparison. The contest
hidden maps are unavailable. No training uses the test trajectories.

Door approaches count entrances into a forward ray window (72 units),
and door-use attempts count rising USE edges in that window. A new door
opening within 24 decisions of an attempt is attributed to a local use.
That linkage is a telemetry heuristic. It cannot reliably identify remote
switches and is reported alongside the actual opening count. Revisit
percentages use cell transitions, and the no-progress rate censors events
without the full follow-up window. Lower revisit rate by itself is not a
promotion criterion. Progression must improve on realistic maps without
an unacceptable survival or combat regression.

## Measured Results

Training completed 40 updates and 30,720 decisions on CPU, with 124.2 seconds
of rollout and PPO time and about 300 seconds wall clock including evaluation.
It finished 59 training episodes, with 11 exits, 3 keys, and 14 door openings
(0 unlocks). The highest development proxy was 6.83 at update 1. At the
fixed .75 temperature, the final development proxy was -4.30. The final
similarity parameters moved from zero (L2 norm .0112), and the residual
head's final-layer weights had L2 norm .3602. This confirms optimization
changed the memory path, without isolating its effect on behavior.

Coverage and kills are per-episode means. Door approaches and local uses
are cohort totals. The revisit percentages pool all cell entries. A dash
indicates there were no eligible USE attempts.

| Family / policy | Exits | Coverage | Revisits | Approaches | Use success | Survival | Kills | CPU mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Procedural A | 0/20 | 32.85 | 64.7% | 5 | 0/18 | 10/20 | .45 | 1.96 ms |
| Procedural B | 2/20 | 38.40 | 54.3% | 8 | 0/15 | 10/20 | .55 | 1.20 ms |
| Procedural C | 0/20 | 27.70 | 58.3% | 0 | - | 4/20 | .05 | 1.48 ms |
| Freedoom A | 0/8 | 37.88 | 69.9% | 6 | 2/8 | 0/8 | 2.00 | 2.43 ms |
| Freedoom B | 0/8 | 40.50 | 61.4% | 10 | 2/12 | 1/8 | 1.50 | 1.25 ms |
| Freedoom C | 0/8 | 42.75 | 52.6% | 5 | 2/4 | 0/8 | 2.25 | 1.80 ms |

On Freedoom, 19.5% of C's eligible revisits were not followed by progress
within 32 decisions, versus 41.5% for A and 40.9% for B. C's coverage gain
against A was +4.88 cells with a 95% map-block bootstrap interval from
-2.50 to +12.25. Its per-episode revisit rate was 16.3 percentage points
lower than A (interval -22.8 to -9.9). The latter uses equal map weights,
while the table pools transitions. These are small, previously used
benchmarks with just four public maps.

### By Public Map

Each cell shows mean coverage / kills / approaches / attributed openings,
where the last three values are totals over the two seeds. No model exited
any of these maps. The only survival was B on MAP01, seed 97.

| Map | A | B | C |
| --- | --- | --- | --- |
| MAP01 | 45.5 / 1 / 0 / 0 | 59.5 / 3 / 0 / 0 | 39.5 / 1 / 0 / 0 |
| MAP02 | 28.0 / 8 / 0 / 0 | 28.0 / 3 / 0 / 0 | 39.5 / 7 / 0 / 0 |
| MAP03 | 51.5 / 3 / 6 / 2 | 52.5 / 4 / 10 / 2 | 52.5 / 4 / 4 / 2 |
| MAP04 | 26.5 / 4 / 0 / 0 | 22.0 / 2 / 0 / 0 | 39.5 / 6 / 1 / 0 |

The JSON reports in `docs/visit-memory-runs/` preserve every individual
map/seed result, including the procedural suite, full timing summaries,
and approach/use counters. They also contain the training log,
configuration, retrospective diagnosis, and official validation output.

### Selection

C is not promoted. It shortened low-progress spells on the public maps
but did not gain exits, keys, or openings there. Procedural survival
dropped by 30 percentage points versus B (95% interval -55 to -5),
and mean kills fell from .55 to .05. The largest novelty payment was
22.09, so optimizing the unchanged reward still left room for competing
incentives. The curriculum and model state changed together, and a single
training continuation cannot isolate an effect of memory. Local geometry
fingerprints can also alias different rooms.

The official validator passed for C in an isolated candidate staging
directory at 2.2 ms median step latency and 245 MB peak RAM. Its one
warning concerned the staging directory lacking Git metadata. All 57
automated tests passed. The release hash is still unchanged. Both the
full-budget and development-best candidates are retained in
`training/checkpoints/`; the resumable run is in `runs/visit-memory-v1/`.

## Reproduce

```sh
python -m training.exploration_eval --saved-trace docs/freedoom-experiments/baseline-freedoom.json --output runs/visit-eval/release-diagnosis.json
python -m training.check_maps --exploration
python -m training.train --updates 40 --eval-every 8 --epochs 3 --feedforward --visit-memory --init-weights training/checkpoints/progression-ff.pt --maps exploration --start-stage 2 --episode-ticks 2400 --learning-rate .00018 --reward-config training/progression-reward.json --run runs/visit-memory-v1
python -c "import torch; s=torch.load('runs/visit-memory-v1/latest.pt',map_location='cpu',weights_only=True); torch.save({k:s[k] for k in ('model','architecture','update')} | {'temperature':.75}, 'runs/visit-memory-v1/final.pt')"
python -m training.exploration_eval --weights submission/weights/best.pt --output runs/visit-eval/release.json
python -m training.exploration_eval --weights training/checkpoints/progression-ff.pt --output runs/visit-eval/challenger.json
python -m training.exploration_eval --weights training/checkpoints/visit-memory-v1.pt --output runs/visit-eval/visit-memory.json
python -m training.validate_candidates --candidate visit-memory=training/checkpoints/visit-memory-v1.pt --output runs/visit-eval/validation.json
python -m pytest -q
```
