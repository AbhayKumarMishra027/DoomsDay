# Training and Benchmarking

Start at the repository root with Python 3.13, PyTorch, and the official editable
`doom-env` package installed. The trainer uses one PyTorch CPU thread, chooses CUDA
when available, and batches inference across six ViZDoom instances by default.

## Reproduce the main run

```sh
python -m training.train --updates 60 --eval-every 5 --greedy-until 17 --stop-after 17 --run runs/linux --weights runs/linux/best.pt
python -m training.train --updates 60 --eval-every 5 --resume --run runs/linux --weights runs/linux/best.pt
```

The main experiment resumed from update 17 when seeded sampling entered checkpoint
selection. Resume starts fresh engine episodes and restores the last committed update
in the local training checkpoint. The seed controls layout generation, engine seeds,
policy initialization, sample draws, and PPO minibatch order. Numerical results can
vary across operating systems and accelerator backends.

## Ablations

```sh
python -m training.train --updates 60 --eval-every 5 --feedforward --run runs/feedforward --weights runs/feedforward/best.pt
python -m training.train --updates 60 --eval-every 5 --no-novelty --run runs/no-novelty --weights runs/no-novelty/best.pt
```

These runs share the rollout budget, map seeds, development scenarios and scoring
configuration. Curriculum advancement is performance-dependent, so the stage timing
can differ. The first 17 updates of the main experiment used greedy selection only.
The no-novelty model still receives the other progression and survival shaping terms.

## Evaluate

```sh
python -m training.select --recurrent runs/linux/best.pt --control runs/feedforward/best.pt --alternate runs/no-novelty/best.pt --report docs/selection.json
python -m training.benchmark --seed 41 --seed 97 --output docs/benchmark.json
python -m training.benchmark --map 'maps/two_rooms.wad#MAP01'
python -m pip install -r training/requirements-brief.txt
python -m training.brief
```

Selection caps are 700 tics for tiers 1 and 2, and 1,400 tics for tiers 3 to 5.
The final benchmark uses 2,100 tics. Test maps are generated from separate seeds.
The benchmark logs coverage and event counters outside the agent. The proxy is
documented in `training/rewards.py`; it approximates public scoring priorities.
Selection compares the two recurrent checkpoints and fixed logit blends with the
feedforward control. The standalone feedforward result is reported as an ablation.
