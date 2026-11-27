# Frozen selection rule

Freeze inputs before evaluation. Do not change the six checkpoints, temperatures,
blend weights, layouts, episode seeds or score components after seeing outcomes.
The two independent cohorts are audited MAP21-MAP32 and the 12 new procedural
layouts. The reserved and diagnostic comparisons do not select the champion.

For a challenger to displace imitation-v1, require all of:

- Positive 95% paired map-bootstrap lower bound for the established proxy in
  both independent cohorts; positive point gains under procedural linear and
  steep harder-tier weighting.
- No exit-rate loss, survival within 5 percentage points and mean kills within
  0.5 of the deployed policy in each independent cohort.
- More public progression events (exits, keys, lock opens and observed actual
  door traversals), and more such progression events across procedural Tiers 3
  and 4. Doors opened alone do not pass this gate.

If multiple candidates qualify, rank by the smaller of their two independent
proxy gains (public uniform and procedural steep). If none qualifies, keep the
deployment unchanged. The same minimum-gain rule can nominate a future research
candidate without treating the nomination as approval to deploy.

Confidence intervals are unadjusted exploratory map-cluster intervals, retaining
both paired episode seeds. The procedural bootstrap resamples within each tier
so no draw can change the tier composition or profile definitions.
