# DoomsDay champion selection

**Deployment selection: Imitation-v1.** Minimum-gain research nominee: **DAgger R1**.

Six pinned existing checkpoints; 336 new standard episodes, 679 seconds wall time. Raw episode actions used the official observation-only DoomAgent. The original head-to-head per-tic replay, 128-unit coverage, exact score formula, and survival definition were reused. CPU p50/p99 measure the direct act call, not RPC. Diagnostic latency used RPC and is not comparable.

No suite was pooled with another or retuned. MAP21-MAP32 had no earlier usage in the audited local history; external unlogged runs are not verifiable. MAP17-MAP20 was previously viewed. Fresh procedural layouts use shared room-building primitives but disjoint layout seeds/topologies, and are not organizer maps. Profiles change tier weighting only; the base episode score remains unchanged.

## Generalization and deployment decision

- **Keep imitation-v1 deployed.** None of the five challengers passed the frozen rule. Round 2 and Combined40 recorded more public traversal events but their paired public proxy intervals included zero. Round 1, final DAgger and the combat specialist had positive public proxy intervals, but traversed fewer doors than the incumbent. No candidate reached a public exit or picked up a public key on MAP21-MAP32.
- **Round 2 transfers to hard procedural progression.** It survived 24/24, exited 8/24 and led the steep profile (73.79 vs. 6.73). On Tier 4 alone it collected six keys, recorded six lock opens, traversed nine doors, and led the proxy (76.22 vs. 16.97). No checkpoint finished a Tier 4 gauntlet.
- **Round 2's public transfer is narrower.** It survived 10/24 vs. 3/24, took 70.42 vs. 111.42 mean damage and traversed four doors vs. three. Its score delta was +8.27, 95% interval -0.54 to +15.99; mean coverage fell from 9.46 to 8.29. On the previously reserved comparison its score was 18.89 vs. 5.49 with 0/8 exits; the paired difference there also spans zero.
- **Round 1 won the public proxy and the point-estimate minimum-gain ranking, not the deployment test.** Its public gain was +13.01 [+2.04, +23.29], but it traversed two doors vs. three for imitation-v1 and had one procedural exit, on Tier 1. The combat specialist had the strongest public survival (14/24) and no public traversals. Survival gains alone did not settle selection.
- **Final DAgger led procedural completion.** Its 11/24 exits included five Tier 2 and two Tier 3 exits; its uniform and linear proxies ranked first. It traversed two doors on the untouched WAD maps, one fewer than imitation-v1. Round 2 and final DAgger are the strongest candidates for a further independent progression test, not promotions.

The standardized tournament ran 336 episodes in 679 seconds, plus 16 legacy-protocol episode reruns within that wall time. The score sums, terminal conditions, map and seed pairing, WAD geometry and hashes, checkpoint hashes, and Git LFS integrity were checked. Since no new policy qualified, no submission branch was prepared, no brief was changed, and no fresh-clone release validation or full test suite was claimed for a new release. Public main stayed at 4afb3d134303714b4427eafbb9c5da2940b3a880.

## Prior diagnostic: MAP01-MAP10

| Model | Survival | Kills | Opens | Score | Score excluding MAP05/06 |
| --- | --- | --- | --- | --- | --- |
| Imitation-v1 | 20% | 50 | 11 | 7.9615 | 2.8920 |
| DAgger R1 | 65% | 63 | 6 | 24.1632 | 29.2040 |
| DAgger R2 | 40% | 110 | 21 | 31.8313 | 28.4765 |
| Final DAgger | 35% | 98 | 18 | 21.4670 | 19.4766 |
| Combat specialist | 45% | 93 | 19 | 27.9101 | 20.6138 |
| Combined40 | 25% | 99 | 25 | 25.9940 | 23.9415 |

After excluding MAP05/06, Round 2 vs imitation-v1: proxy +25.58 [+11.88, +41.32]; kills/ep +3.56 [+1.25, +6.31]. This sensitivity check is not a holdout.

## Previously reserved MAP17-MAP20

| Model | Exits | Survival | Kills | Keys | Open / crossed | Unlocks | Cells/ep | Damage/ep | HP left | Proxy | CPU median / p99 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Imitation-v1 | 0/8 | 25.0% | 33 | 0 | 0 / 0 | 0 | 14.25 | 84.25 | 26.50 | 5.4893 | 4.06 / 9.32 |
| DAgger R1 | 0/8 | 50.0% | 33 | 0 | 1 / 0 | 0 | 19.88 | 77.38 | 41.75 | 16.9798 | 1.80 / 3.75 |
| DAgger R2 | 0/8 | 37.5% | 27 | 0 | 5 / 1 | 0 | 21.88 | 81.38 | 39.38 | 18.8878 | 1.82 / 3.70 |
| Final DAgger | 0/8 | 25.0% | 29 | 0 | 2 / 1 | 0 | 15.38 | 92.62 | 25.75 | 7.3232 | 1.76 / 3.91 |
| Combat specialist | 0/8 | 50.0% | 26 | 0 | 0 / 0 | 0 | 13.88 | 76.12 | 33.50 | 7.4125 | 1.83 / 3.64 |
| Combined40 | 0/8 | 25.0% | 30 | 0 | 5 / 2 | 0 | 18.12 | 103.62 | 17.50 | 8.7155 | 5.65 / 10.36 |

## Untouched public MAP21-MAP32

| Model | Exits | Survival | Kills | Keys | Open / crossed | Unlocks | Cells/ep | Damage/ep | HP left | Proxy | CPU median / p99 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Imitation-v1 | 0/24 | 12.5% | 13 | 0 | 7 / 3 | 0 | 9.46 | 111.42 | 8.42 | -13.7983 | 4.57 / 12.78 |
| DAgger R1 | 0/24 | 45.8% | 30 | 0 | 6 / 2 | 0 | 10.54 | 76.33 | 41.83 | -0.7920 | 1.87 / 5.04 |
| DAgger R2 | 0/24 | 41.7% | 20 | 0 | 9 / 4 | 0 | 8.29 | 70.42 | 47.75 | -5.5239 | 1.87 / 5.70 |
| Final DAgger | 0/24 | 37.5% | 23 | 0 | 6 / 2 | 0 | 9.29 | 76.58 | 39.92 | -5.2173 | 1.92 / 4.89 |
| Combat specialist | 0/24 | 58.3% | 21 | 0 | 3 / 0 | 0 | 7.21 | 52.92 | 62.71 | -3.0620 | 1.93 / 4.70 |
| Combined40 | 0/24 | 8.3% | 34 | 0 | 10 / 6 | 0 | 13.00 | 113.79 | 5.96 | -6.9614 | 6.62 / 14.67 |

## Fresh procedural

| Model | Exits | Survival | Kills | Keys | Open / crossed | Unlocks | Cells/ep | Damage/ep | HP left | Proxy | CPU median / p99 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Imitation-v1 | 0/24 | 45.8% | 30 | 3 | 2 / 0 | 1 | 7.21 | 75.25 | 34.46 | -4.4633 | 4.67 / 11.65 |
| DAgger R1 | 1/24 | 95.8% | 54 | 6 | 4 / 3 | 2 | 14.08 | 21.83 | 83.12 | 28.4891 | 1.14 / 5.18 |
| DAgger R2 | 8/24 | 100.0% | 76 | 10 | 19 / 15 | 10 | 19.54 | 21.92 | 87.42 | 79.7256 | 1.10 / 3.59 |
| Final DAgger | 11/24 | 100.0% | 67 | 13 | 14 / 10 | 6 | 15.33 | 19.83 | 84.88 | 88.2727 | 1.56 / 3.86 |
| Combat specialist | 0/24 | 100.0% | 54 | 12 | 4 / 3 | 0 | 16.17 | 18.17 | 87.58 | 30.3417 | 1.29 / 3.03 |
| Combined40 | 4/24 | 100.0% | 60 | 11 | 11 / 6 | 5 | 15.71 | 21.67 | 85.67 | 51.9163 | 4.99 / 12.09 |

## Procedural tier and weighting sensitivity

The three fixed profiles are uniform [1,1,1,1], linear [1,2,3,4], and steep [1,2,4,8]. Each tier has three layouts and two paired seeds. Public WAD levels have no assigned official tier.

| Model | T1 | T2 | T3 | T4 | Uniform | Linear | Steep |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Imitation-v1 | -27.241 | -11.377 | 3.799 | 16.966 | -4.463 | 2.926 | 6.728 |
| DAgger R1 | 30.215 | 24.592 | 24.233 | 34.917 | 28.489 | 29.176 | 30.378 |
| DAgger R2 | 113.586 | 66.460 | 62.640 | 76.217 | 79.726 | 73.929 | 73.787 |
| Final DAgger | 95.083 | 119.953 | 84.705 | 53.350 | 88.273 | 80.250 | 73.374 |
| Combat specialist | 22.883 | 27.558 | 32.642 | 38.283 | 30.342 | 32.906 | 34.322 |
| Combined40 | 75.607 | 24.875 | 59.108 | 48.075 | 51.916 | 49.498 | 49.759 |

## Paired map-bootstrap deltas

Candidate minus deployed; 20,000 paired layout draws, both seeds kept together, procedural resampling stratified by tier. Unadjusted exploratory 95% intervals. Survival is in percentage points; combat, cells, and progression are per episode.

### reserved

| Model | Proxy | Survival | Kills | Cells | Progression |
| --- | --- | --- | --- | --- | --- |
| DAgger R1 | +11.49 [-4.09, +37.84] | +25.00 [+0.00, +75.00] | +0.00 [-1.88, +1.50] | +5.62 [-0.38, +12.00] | +0.00 [+0.00, +0.00] |
| DAgger R2 | +13.40 [-11.50, +42.22] | +12.50 [-37.50, +75.00] | -0.75 [-5.62, +2.12] | +7.62 [+2.75, +12.38] | +0.12 [+0.00, +0.38] |
| Final DAgger | +1.83 [-11.52, +11.95] | +0.00 [+0.00, +0.00] | -0.50 [-5.00, +2.75] | +1.12 [-0.50, +2.75] | +0.12 [+0.00, +0.38] |
| Combat specialist | +1.92 [-14.29, +29.48] | +25.00 [+0.00, +75.00] | -0.88 [-3.00, +0.88] | -0.38 [-11.00, +7.38] | +0.00 [+0.00, +0.00] |
| Combined40 | +3.23 [-15.35, +21.80] | +0.00 [+0.00, +0.00] | -0.38 [-3.25, +2.25] | +3.88 [+0.75, +8.25] | +0.25 [+0.00, +0.75] |

### untouched-public

| Model | Proxy | Survival | Kills | Cells | Progression |
| --- | --- | --- | --- | --- | --- |
| DAgger R1 | +13.01 [+2.04, +23.29] | +33.33 [+8.33, +58.33] | +0.71 [-0.04, +1.67] | +1.08 [-3.79, +6.33] | -0.04 [-0.29, +0.21] |
| DAgger R2 | +8.27 [-0.54, +15.99] | +29.17 [+8.33, +54.17] | +0.29 [-0.17, +0.79] | -1.17 [-6.17, +3.12] | +0.04 [-0.08, +0.17] |
| Final DAgger | +8.58 [+0.46, +16.11] | +25.00 [+4.17, +45.83] | +0.42 [+0.00, +0.92] | -0.17 [-3.04, +2.62] | -0.04 [-0.12, +0.00] |
| Combat specialist | +10.74 [+0.90, +19.62] | +45.83 [+20.83, +70.83] | +0.33 [-0.04, +0.75] | -2.25 [-7.96, +2.79] | -0.12 [-0.33, +0.00] |
| Combined40 | +6.84 [-3.29, +19.58] | -4.17 [-25.00, +16.67] | +0.88 [-0.12, +2.17] | +3.54 [-2.71, +12.46] | +0.12 [+0.00, +0.33] |

### procedural

| Model | Proxy | Survival | Kills | Cells | Progression |
| --- | --- | --- | --- | --- | --- |
| DAgger R1 | +32.95 [+17.48, +49.27] | +50.00 [+29.17, +70.83] | +1.00 [+0.62, +1.38] | +6.88 [+4.08, +9.67] | +0.33 [-0.08, +0.71] |
| DAgger R2 | +84.19 [+62.81, +108.20] | +54.17 [+33.33, +75.00] | +1.92 [+1.58, +2.25] | +12.33 [+10.58, +14.17] | +1.62 [+1.12, +2.08] |
| Final DAgger | +92.74 [+68.03, +115.15] | +54.17 [+33.33, +75.00] | +1.54 [+1.04, +2.04] | +8.12 [+5.96, +10.25] | +1.50 [+1.12, +1.88] |
| Combat specialist | +34.80 [+25.98, +44.18] | +54.17 [+33.33, +75.00] | +1.00 [+0.75, +1.25] | +8.96 [+6.88, +11.17] | +0.46 [+0.25, +0.62] |
| Combined40 | +56.38 [+47.15, +65.05] | +54.17 [+33.33, +75.00] | +1.25 [+0.96, +1.54] | +8.50 [+6.75, +10.38] | +0.92 [+0.71, +1.12] |

## Previously reserved: exact legacy settings

Rounds 1 and 2 additionally used the old V2 evaluator for a direct comparison to archived rows. Exit, survival, kills and keys matched their standard rerun. Legacy door and cell definitions and profiles differ from the standardized table.

| Model | Source | Exits | Survived | Kills | Doors | Legacy progression score |
| --- | --- | --- | --- | --- | --- | --- |
| Imitation-v1 | archived | 0 | 2 | 33 | 0 | 13.260 |
| DAgger R1 | new legacy protocol | 0 | 4 | 33 | 1 | 19.443 |
| DAgger R2 | new legacy protocol | 0 | 3 | 27 | 5 | 15.140 |
| Final DAgger | archived | 0 | 2 | 29 | 2 | 12.140 |
| Combat specialist | archived | 0 | 4 | 26 | 0 | 11.877 |
| Combined40 | archived | 0 | 2 | 30 | 5 | 12.960 |

## Frozen selection checks

| Candidate | Min. independent gain | Hard progress delta | Failed checks |
| --- | --- | --- | --- |
| DAgger R1 | +13.01 | +0.42 | public_progress |
| DAgger R2 | +8.27 | +2.50 | public_proxy_ci |
| Final DAgger | +8.58 | +1.83 | public_progress |
| Combat specialist | +10.74 | +0.67 | public_progress |
| Combined40 | +6.84 | +1.42 | public_proxy_ci |

[Frozen rule](../SELECTION.md) · [Reproduction](../REPRODUCE.md) · [Per-episode CSV](EPISODES.csv) · [Paired intervals CSV](PAIRED.csv) · [Full JSON](results.json)
