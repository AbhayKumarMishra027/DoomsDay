# DoomsDay

This candidate branch activates the existing Final DAgger checkpoint.
The deployed imitation-v1 and earlier release weights remain available.
The [competition decision](docs/COMPETITION-DECISION.md) separates the
post-hoc deployment recommendation from the unchanged frozen research result.
The [two-page candidate brief](docs/competition-brief.pdf) summarizes the
architecture, training and measured results.

DoomsDay is a neural ViZDoom agent for Yugaantar DevForge Track 1. Final DAgger uses
a circular ray encoder, masked entity attention, vitals and previous buttons in a
feedforward policy. It learns from original demonstrations and corrective labels on
learner rollouts, and uses only official observations for its nine-button output.

## Run

Use Python 3.13 and Git LFS. Linux is recommended for the official validator and its
CPU affinity and peak-RAM measurements.

```sh
git lfs install
git lfs pull
uv sync --python 3.13
uv run python validate.py --device cpu
uv run pytest -q
```

For CPU-only Linux without the CUDA packages from the default PyTorch index:

```sh
uv venv --python 3.13
uv pip install --index https://download.pytorch.org/whl/cpu torch==2.15.0
uv pip install -e ./env pytest
.venv/bin/python validate.py --device cpu
```

The organizer's image can also be used with `python validate.py --docker` on a host where
Docker and the official image are available. The submission adds no runtime packages to that image.

## Train and evaluate

```sh
uv run python -m training.train --updates 100 --eval-every 5
uv run python -m training.train --updates 200 --eval-every 5 --resume
uv run python -m training.benchmark --output runs/test.json
```

Pass `--run` and `--weights` to isolate experiments, and pass `--weights` to the benchmark
to inspect a specific checkpoint. `--feedforward` removes the GRU and `--no-novelty` disables
the training-only coverage bonus. `--reward-config` accepts a JSON object with overrides for
the fields in `training/rewards.py`. Resume restores parameters, optimizer, curriculum and RNG
state, and starts fresh engine episodes. The `--updates` horizon controls the learning-rate
schedule, so extending it changes the schedule. CUDA is selected automatically when available.

The curriculum generates 20 training maps across five stages. Selection uses 10 separately
seeded maps and the final benchmark uses a third split. Maps vary by room count, size,
orientation, spawn heading, enemies and key placement. All splits share the same procedural
family. A separate benchmark can take public WADs with `--map path.wad#MAP02`.

Training records reward components, exit rate, progression, combat, damage and grid coverage
in `runs/main/metrics.jsonl`. The candidate with the best tier-weighted selection proxy
is saved to `runs/main/best.pt` alongside its action temperature. The candidate
decoders are greedy selection and seeded sampling from the learned distributions.
Coverage counts 64-unit world cells in training
and evaluation tooling only. The proxy is a local metric with exit as its largest term.
The organizer's hidden weights and maps are unavailable.

## Repository

- `submission/` contains the neural policy, entry point and LFS checkpoint.
- `training/` contains the generator, reward code, PPO and evaluation commands.
- `env/`, `validate.py` and `docs/CONTRACT.md` come from the organizer's initial implementation.
- `docs/JURY.md` covers architecture trade-offs and a beginner Hinglish walkthrough.
- `docs/project-brief.pdf` and `docs/benchmark.json` contain the submission brief and measured benchmark.
- `docs/selection.json` and `docs/training-runs/` contain checkpoint comparisons and training logs.

The active checkpoint consumes local spatial telemetry without an explicit world map,
navigation script, or engine access. Earlier archived checkpoints also tested recurrent
memory. Training uses vanilla engine dynamics with custom maps.

## Historical PPO Results

Three runs each collected 46,080 decisions. The early PPO release blended 25% recurrent logits
with 75% feedforward logits. It was the strongest recurrent candidate on the development
proxy (35.56), below the feedforward-only control (37.88).

Across 20 final procedural episodes, the agent reached 4 exits, survived 15 episodes,
collected 6 keys and unlocked 2 doors. Model-side CPU inference averaged 1.79 ms per
decision. On 4 public Freedoom episodes, it reached 0 exits and averaged 2.25 kills.
These runs show partial transfer. The hidden leaderboard score is unavailable.

See [Freedoom progression experiments](docs/EXPERIMENTS.md) for the trajectory
diagnosis, diverse map checks and paired checkpoint comparisons.
The [visit-memory experiment](docs/VISIT-MEMORY.md) adds a targeted exploration
curriculum and a three-way comparison with both prior checkpoints.
The [competition imitation candidate](docs/IMITATION.md) documents measured
gains from demonstrations, with an [updated project brief](docs/imitation-brief.pdf).
The [V2 combat and DAgger study](docs/COMBAT-V2.md) archives a separate research
candidate, without altering the deployed entry point or its weights.
