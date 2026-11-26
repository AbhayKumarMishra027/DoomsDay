# Freedoom Progression Experiments

Release baseline is commit `8e4de28`, LFS SHA-256
`17d3040be7731854c9f00f12727a57e6fb6384344b3ce01998e7252dd5ae2487`.
The original evaluation reproduced 4/20 procedural exits, 15/20 survival, and
0/4 public Freedoom exits with seeds 41 and 97. The experiments write candidate
weights outside `submission/`.

## Diagnosis

On MAP01 and MAP02, the release attempted 1,851 decisions. It revisited 289 of
426 cell entries and fired ATTACK on 938 decisions, 584 with no visible enemy.
It spent at least 39 rounds by net ammo deltas, 29 outside visible combat, and
pressed the weapon-switch button 888 times. It turned on 67% of decisions, but
rarely stood still while turning. It visited 6 to 13 sectors per episode out of
211 or 227 total. It never visited a recognized door sector or observed a closed
door in the 72-unit forward interaction window. The primary failure occurred
before door timing could matter. The agent wandered around a small fraction of
each map and spent a substantial share of its combat actions without a target.
The geometry input has no explicit exit-switch label.

## Changes and Controls

- Legacy reward trial warm-started the previous feedforward checkpoint. It
  disabled Euclidean target progress, reduced time and collision costs, penalized
  revisits, blind attacks and weapon presses, and increased kill credit.
- Diverse feedforward and GRU trials ran with the same 27,648-decision fine-tuning
  budget, map schedule, reward and seeds. They warm-started different historical
  checkpoints, so the comparison ranks these policies and does not isolate the
  causal effect of memory.
- The generator provides loops, dead ends, offset exits, different room aspect
  ratios, enclosed wall islands, keyed gates and remote switches. The development
  and test families use different topology templates. MAP05/06 are training-only,
  MAP07/08 are development-only, and MAP01-04 are reserved for evaluation.
- The final combat trial used tier five with a 25% explicit combat-stage mix,
  higher kill credit and a lower novelty cap. Longer training episodes use
  2,100 tics for legacy and 2,400 tics for diverse maps. The stage scheduler now
  scales to the starting stage. The first two diverse runs reached tier four
  before the budget ended. The combat run started at tier five.
- All 40 varied layouts load with their original enemies and valid observations.
  Every layout reached its exit in a separate combat-free mechanical probe,
  including keyed doors and remote triggers. The probe is training tooling.

## Development Results

The procedural column uses ten fresh topology-development episodes. The Freedoom
column uses MAP07/08 at seed 41 and 4,200 tics. Entries show
exit rate / survival rate / mean coverage / mean kills. Progression is
total collected keys / opened doors / unlocked doors across both families.
Wall-clock time includes checkpoint evaluation and was measured from configuration
creation through the final training log. All four candidates passed the CPU
validator in isolated staging directories.

| Model | Decisions | Wall time | Procedural | Freedoom | Progression | Mixed proxy |
| --- | ---: | ---: | --- | --- | --- | ---: |
| Release blend | 0 | - | 10% / 30% / 25.7 / 0.5 | 0% / 0% / 45.5 / 3.5 | 0 / 1 / 0 | 10.69 |
| Original feedforward | 0 | - | 10% / 40% / 22.4 / 0.6 | 0% / 0% / 32.0 / 2.5 | 0 / 1 / 0 | 4.20 |
| Legacy reward trial | 18,432 | 159.8 s | 10% / 30% / 28.0 / 0.4 | 0% / 50% / 51.0 / 4.5 | 1 / 1 / 0 | 18.32 |
| Diverse feedforward | 27,648 | 278.5 s | 0% / 70% / 31.0 / 0.9 | 0% / 0% / 40.0 / 0.5 | 1 / 2 / 1 | 6.20 |
| Diverse GRU | 27,648 | 270.9 s | 0% / 50% / 32.9 / 0.2 | 0% / 100% / 32.0 / 0.0 | 1 / 0 / 0 | 10.22 |
| Combat-focused feedforward | 18,432 | 177.5 s | 0% / 60% / 33.4 / 0.7 | 0% / 100% / 32.0 / 0.0 | 0 / 0 / 0 | 11.23 |

The legacy reward trial was selected for the final paired test before reading the
result. The mixed proxy weights the public family at 65% and the procedural family
at 35%. It is a local proxy. The combat trial's 100% survival on the two public
development maps came with zero kills, damage and progression, so survival alone
was insufficient evidence of improved combat.

On the original four short Freedoom episodes, the selected challenger reduced
revisit entries from 68% to 48% and blind ammunition expenditure from 29 to 7.
Its coverage rose from 35.25 to 40.5 cells, while survival fell from 50% to 25%
and average kills from 2.25 to 1.5. It still reached zero exits.

## Final Paired Evaluation

Both policies ran seeds 41 and 97 on ten separate procedural test layouts
and public Freedoom MAP01-04. MAP03/04 were fresh to this comparison. MAP01/02
were previously used for diagnosis. Evaluation caps were 2,400 and 4,200
tics, respectively. Bootstrap intervals resample map blocks and retain
both seeds together.

| Metric | New procedural release | New procedural challenger | Freedoom release | Freedoom challenger |
| --- | ---: | ---: | ---: | ---: |
| Exits | 0/20 | 2/20 | 0/8 | 0/8 |
| Survival | 10/20 | 10/20 | 0/8 | 1/8 |
| Mean coverage | 32.85 | 38.40 | 37.88 | 40.50 |
| Mean kills | 0.45 | 0.55 | 2.00 | 1.50 |
| Total keys / doors / unlocks | 3 / 0 / 0 | 3 / 0 / 0 | 0 / 2 / 0 | 0 / 3 / 0 |
| Model-side mean CPU ms | 1.89 | 0.94 | 1.49 | 1.03 |

The mixed proxy was 8.49 for the challenger and 4.99 for the release.
Procedural exits increased by 10 percentage points (95% map bootstrap
interval 0 to 30). The Freedoom proxy change was +1.19 (95% interval
-4.97 to +8.52) and kills changed by -0.50 (-1.75 to +0.75). The sample is
small, and no measured Freedoom exit gain was observed. The deployed checkpoint
stays at the release hash. The best-ranked challenger is preserved separately
at `training/checkpoints/progression-ff.pt`.

Raw runs and candidate validator reports are under `docs/freedoom-experiments/`.
The official organizer wrapper, validator, submission dependencies, and
`DoomAgent` entry point are unchanged. The public default branch stays at
the original release.

## Reward and Recurrent-State Audit

The old Euclidean target can sit across a wall and penalize the detour needed
to reach it. It also changes at key and door events, so its summed reward cannot
be treated as a single policy-invariant potential. The targeted runs turn it off.
The 110-cell novelty run paid up to 23.76 novelty in a training episode, larger
than the 12-point exit reward. The combat preset caps it below 10. Both use
first-visit cells, and the small revisit cost only applies on re-entry, so
turning in place cannot generate either. Revisit costs can still discourage
necessary backtracking. The experiments use the scorer proxy for selection so
training reward cannot directly select a checkpoint.

Rollout hidden state and previous buttons are cleared on termination and
truncation. PPO uses contiguous sequences and masks hidden state at internal
boundaries. Chunk-start states come from the collection policy and can be stale
across later PPO epochs. The official wrapper returns the last available
observation on truncation, so bootstrapping on timeouts is approximate. Neither
effect was isolated here. No deployed architecture or state handling was changed.

## Reproduce

Use the Python 3.13 setup in the main README. The previous feedforward and
no-novelty initialization weights can be regenerated with the documented
first-round runs in `training/README.md`.

```sh
python -m training.diagnose --weights submission/weights/best.pt --output runs/baseline-freedoom.json
python -m training.check_maps
python -m training.train --updates 24 --eval-every 12 --feedforward --init-weights runs/feedforward/best.pt --start-stage 3 --absolute-stage-schedule --episode-ticks 2100 --learning-rate .00018 --reward-config training/progression-reward.json --run runs/targeted-legacy
python -m training.train --updates 36 --eval-every 12 --feedforward --init-weights runs/feedforward/best.pt --maps diverse --start-stage 3 --absolute-stage-schedule --episode-ticks 2400 --learning-rate .00018 --reward-config training/progression-reward.json --run runs/diverse-ff
python -m training.train --updates 36 --eval-every 12 --init-weights runs/no-novelty/best.pt --maps diverse --start-stage 3 --absolute-stage-schedule --episode-ticks 2400 --learning-rate .00018 --reward-config training/progression-reward.json --run runs/diverse-gru
python -m training.train --updates 24 --eval-every 12 --feedforward --init-weights runs/feedforward/best.pt --maps diverse --start-stage 5 --combat-mix .25 --episode-ticks 2400 --learning-rate .00018 --reward-config training/combat-reward.json --run runs/combat-ff
python -m training.compare --split test --candidate release=submission/weights/best.pt --candidate targeted-legacy=runs/targeted-legacy/best.pt --output runs/paired-test.json
```
