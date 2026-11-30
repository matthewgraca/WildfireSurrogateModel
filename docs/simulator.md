# MTT simulator

The MTT side of the simulator work: assembling and running
FireBehaviorModels (MTT) baseline simulations from the real-data product, then
scoring them against the real observed spread.

```text
wildfire.simulator.mtt   assemble landscapes, ignitions, wind and weather, run MTT
wildfire.simulator.eval  read a baseline run and score it against the real product
```

## Build and run the simulations

`wildfire.runners.build_mtt` reads the real-data product, builds one MTT
simulation per fire (landscape grid, ignition from the first observed frame,
fire-duration mean gridded wind), optionally runs the MTT executable, and
writes the baseline tree.

```bash
# assemble only, print the plan
python -m wildfire.runners.build_mtt --limit 1 --dry-run
# assemble and run one fire
python -m wildfire.runners.build_mtt --fire-id V5NRT_2026_2026_12818 --mtt-exe <path to MTT>
```

`--mtt-exe` is required to actually run simulations; without it the builder
only assembles inputs (and `--dry-run` stops after printing them). The
executable defaults to the Windows vendor drop at
`vendor/FireBehaviorModels/bin` (`--mtt-bin-dir` overrides), and the sibling
`farsite-docker` checkout is the default `--farsite-repo`.

Output layout:

```text
<out>/
  manifest.json          # one entry per fire: status, run timing, data summary
  sample_thresholds.csv  # per-sample burn thresholds, from the manifest
  simulation_times.csv   # run timings
  fires/<fire_id>/       # MTT inputs and outputs for one fire
```

## Evaluate against the real data

`wildfire.runners.eval_mtt` reads that tree and the real product, matches each
fire's arrival field to the real labels, and writes metrics plus the same
per-fire figures the learned baseline produces. It shares the chains, the window
cuts and the aggregation with `eval_baseline` (`wildfire.baseline.evaluation`),
so `--eval-protocol six_day` (independent six-day windows, the default) and
`full_life` (one chain per fire) mean here exactly what they mean there; the
arrival thresholds are looked up per chain start, so either protocol slices the
same simulated field.

```bash
python -m wildfire.runners.eval_mtt \
  --baseline-dir /mnt/wildfire/surrogate-model/mtt-baseline \
  --real-data /mnt/wildfire/real-data/v5_wildfires_2026-10-08 \
  --eval-protocol six_day
```

Metric definitions are in [metrics](metrics.md); the figures are the
`wildfire.viz.baseline` set described in [visualizations](visualizations.md).
The adapter itself is `wildfire.simulator.eval`.
