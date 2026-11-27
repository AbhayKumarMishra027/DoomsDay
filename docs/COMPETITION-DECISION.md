# Competition deployment decision

**Recommendation: Final DAgger (`dagger-round-3.pt`).** This is a post-hoc
competition-utility decision, not a pass under the earlier research rule and
not a claim about the hidden leaderboard. No parameter or rollout was changed.

## Frozen research result (unchanged)

The [frozen rule](competition-evidence/SELECTION.md) and
[original report](competition-evidence/report/REPORT.md) still retain
imitation-v1. Every challenger failed exactly one of the checks:

| Challenger | Failed condition | Measured reason |
| --- | --- | --- |
| DAgger Round 1 | More public progression events | 2 public traversals versus 3; exits, keys and unlocks tied at zero |
| DAgger Round 2 | Positive lower 95% bound for the independent public proxy | +8.27, interval [-0.54, +15.99] |
| Final DAgger | More public progression events | 2 public traversals versus 3; exits, keys and unlocks tied at zero |
| Combat specialist | More public progression events | 0 public traversals versus 3; exits, keys and unlocks tied at zero |
| Combined40 | Positive lower 95% bound for the independent public proxy | +6.84, interval [-3.29, +19.58] |

All other checks passed: positive procedural proxy interval, positive harder-weighted
point gains, exit floor, survival floor, combat floor, and better Tier 3/4
procedural progression. Public traverse counts were conservative observed
portal crossings, not score terms. A negative interval endpoint is uncertainty,
not evidence that the mean declined.

## Competition utility (post-hoc)

The organizers say that reaching the exit has the largest value and that
harder tiers carry more weight ([evaluation guide](EVALUATION.md)). They
do not publish the tier counts, coefficients, or hidden map distribution.
Only the fresh procedural and MAP21-MAP32 episode rows contribute to the
sensitivity analysis. MAP01-MAP10 and previously reserved MAP17-MAP20 remain
historical comparisons, not independent inputs.

Group the measured episode terms as exit (including efficiency), progression
(keys, opened doors and unlocked doors), combat (kills, HP loss and death),
and area. The balanced proxy is the exact previous score. The exit-heavy,
progression-heavy and combat-heavy cases double their respective group; area
is held fixed. Effective tier weights (map share times tier importance) are
equal [1,1,1,1], linear [1,2,3,4], steep [1,2,4,8], or gauntlet [1,2,4,16].
Vary the public-like mixture mass over 0%, 25%, 50%, 75% and 100%; public
maps are not labeled as official tiers. This is model sensitivity, not a
claim about the public fraction of the official suite.

The projection is a per-episode expected local score **conditional on each
assumption**, not an estimate of the absolute leaderboard score. The central
illustration is balanced scoring, linear tier mass, and 25% unclassified
public-like exposure. Intervals use 30,000 joint paired map resamples;
procedural resampling stays within tiers, and each public layout and its two
seeds stay paired. These intervals omit uncertainty about the hidden map mix,
reward function, and the post-hoc model choice.

| Central score | Imitation-v1 | Round 2 | Final DAgger |
| --- | ---: | ---: | ---: |
| Conditional expected score | -1.25 | 54.07 | 58.88 |
| Gain vs. imitation-v1, paired 95% interval | reference | +55.32 [42.35, 69.89] | +60.14 [44.02, 75.18] |

Final minus Round 2 is **+4.82 [-19.59, +27.36]** centrally: the two are
not statistically separated. The point-estimate gains versus imitation-v1
remain positive for both candidates throughout the grid. With at most 50%
public-like exposure their lower bounds are positive in every modeled
scenario. Of 68 nonduplicate scenarios, Final leads 41 and Round 2 leads 27;
among the 36 harder-weighted scenarios at 0-50% public-like mass, Round 2
leads 21 and Final leads 15. Counts depend on the scenario grid and are not
probabilities of winning.

| Final minus Round 2 at 25% public-like exposure | Balanced | Exit-heavy | Progression-heavy | Combat-heavy |
| --- | ---: | ---: | ---: | ---: |
| Equal | +6.49 | +17.44 | +5.71 | +5.70 |
| Linear | +4.82 | +16.26 | +3.16 | +3.37 |
| Steep | -0.23 | +8.32 | -2.97 | -2.31 |
| Gauntlet | -6.09 | -0.51 | -10.32 | -8.94 |

Final merits the competition recommendation because it leads the central
exit-priority case and completed 11/24 fresh maps versus Round 2's 8/24 and
the incumbent's 0/24. Final completed 5/6 Tier 2 and 2/6 Tier 3 episodes.
Both DAgger candidates survived all 24. Round 2 is the credible alternative
if the scorer is dominated by Tier 4 partial progression: its Tier 4 score
was 76.22 versus 53.35 for Final, with six locks opened and nine observed
door traversals. No policy completed a Tier 4 gauntlet.

On untouched Freedoom II, Final had two observed traversals vs. imitation-v1's
three, six doors opened vs. seven, and no exits/keys/unlocks for either.
The paired traversal delta was -0.04 per episode with bootstrap interval
[-0.12, 0.00]. This is a real observed deficit but small; it does not outweigh
Final's measured public proxy gain +8.58 [0.46, 16.11], survival 9/24 vs. 3/24,
kills 23 vs. 13, damage 76.58 vs. 111.42 per episode, and large procedural gain.
Round 2's public +8.27 [-0.54, 15.99] is inconclusive, not deterioration.

## Reproduce and recover

```sh
mkdir /path/to/new-empty-output
python docs/competition-evidence/rescore.py --evidence docs/competition-evidence/report/results.json --directory /path/to/new-empty-output
git lfs fsck --objects --pointers
python -m pytest -q
python validate.py --device cpu
```

See [all 80 scenario rows with paired intervals](competition-evidence/SCENARIOS.csv).
The deployed fallback is commit `4afb3d134303714b4427eafbb9c5da2940b3a880`,
local tag `fallback/imitation-v1-4afb3d1`, activated via
`submission/weights/imitation-v1.pt`. The branch retains that original file.
Inspect the fallback without rewriting main:

```sh
git worktree add --detach ../DoomsDay-imitation-fallback 4afb3d134303714b4427eafbb9c5da2940b3a880
git -C ../DoomsDay-imitation-fallback lfs checkout
```

Final DAgger was copied byte-for-byte from `3011503` and retains the native
temperature 0.55, action RNG seed 1729, and existing inference implementation.
Checkpoint SHA-256: `285db5b8430733a13a4f8b8dcaa55e01103510a93d57982258af0b08b0739e71`.
No public ref has been promoted and this branch is not a submission.
