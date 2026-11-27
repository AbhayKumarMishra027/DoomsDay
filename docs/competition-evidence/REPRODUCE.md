# Reproduce champion selection

Run from the repository root in WSL/Linux using Python 3.13, CPU PyTorch,
ViZDoom 1.3.3, and the organizer wrapper from the deployed source. The
previous local benchmark directories and the pinned LFS weights must be
present. Run `git lfs fsck --objects --pointers` on the host with Git LFS.

```bash
T=runs/final-champion-3011503
PY=$HOME/.local/share/doomsday-venv/bin/python
export PYTHONPATH="$PWD:$PWD/env" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" "$T/make_holdout.py" --repo . --output "$T/repro-holdout"
"$PY" "$T/verify_tools.py" --suite "$T/repro-holdout"
bash "$T/run.sh" "$T/repro-holdout" "$T/repro-raw" "$PY"
"$PY" "$T/summarize.py" --suite "$T/repro-holdout" --runs "$T/repro-raw" --output "$T/repro-report"
```

Measured runs used `holdout`, `measured`, and `report` in place of the
reproduction paths. To regenerate the report from existing episodes, use the
last command with `holdout`, `measured`, and a new output folder. Use a new
directory for each run. An earlier `frozen` directory is an unused mechanical
probe attempt; no policy ran against it. The generator stages evaluation-only WADs; it
must not import or load candidate policies. Model weight SHA-256s, action
temperatures, the input manifest hash, and hardware metadata are in
`report/results.json`. The public IWAD is the same content-verified WAD
as the previous benchmark.

## Cohorts and scoring

- Known diagnostic: original MAP01-MAP10 data and a sensitivity check without
  MAP05/06. This suite is not reevaluated or counted as independent.
- Previously reserved: MAP17-MAP20 with seeds 487 and 809 and cap 4200.
  R1 and R2 also use the old `trace`/V2 profiles for direct comparison to
  the four archived `docs/v2-combat-runs/final-*.json` rows.
- Audited public holdout: MAP21-MAP32 with seeds 1409 and 2027 and cap 4200.
- Fresh procedural: three distinct seeded layouts per tier, seeds 301 and 907;
  caps 1800, 2600, 3400, and 4200. Local layouts are not official hidden maps.
  Source enemy placement is retained in evaluation; only the separate
  mechanical reachability probes use copies without monsters.
- Each episode uses four game tics per action, native seeded action sampling,
  vanilla skill 3, and the original benchmark's tic-sampled 128 by 128
  coverage, event scoring and health-loss penalties. Exit and death time use
  actual elapsed tics divided by the corresponding episode cap. Survival is
  non-death (including a reached tick cap). Traversal is a separate, guarded
  observed door portal crossing diagnostic and never modifies the score.
- The local evaluator loads the official staged `DoomAgent`, pins each
  contender to one CPU on a distinct physical core, and calls only
  `reset()` and `act(observation)`. RGB and depth buffers are zeroed because
  the pinned architectures do not read them. Model-only timings exclude IPC.
- Bootstrap intervals resample paired map clusters (20,000 draws). Both seeds
  remain paired; the procedural draws preserve tier counts. The local tier
  weights are sensitivity profiles, not the organizer's hidden formula.

`holdout/map-audit.json` records what is and is not verified;
`holdout/manifest.json` has layouts, WAD hashes, seeds and clear-probe lengths.
`measured/*/trajectories.jsonl.gz` contains raw decision actions and timing;
`report/EPISODES.csv`, `PAIRED.csv`, `LEADERBOARD.csv`, and
`PROCEDURAL-TIERS.csv` hold the numerical tables.
