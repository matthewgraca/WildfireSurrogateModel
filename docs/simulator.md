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

`--chains` adds one simulation per `six_day` chain (starts 0, 12, 24, …, length
`min(12, samples left)`, skipped below 4 steps) instead of scoring a single
fire-duration field against independent windows:

* the chain's ignition is its start sample's observed perimeter;
* its wind is the mean over the chain's own steps, placed in the start sample's
  135×135 frame (later windows are shifted into it, clipped at the frame edge);
* its landscape is the start window's bounding box cropped from the fire-level
  375 m raster (the LFPS ingest happens once per fire);
* `MTT_SIM_TIME` is 180 × chain length, so sample `k` of the chain is scored at
  180·(k+1) minutes. This means that given a chain of 12 hours per frame with 
  a step of 12 hours for a 144 hour chain, only 36 hours of burn is simulated. 
  This is fine since MTT has a tendency to overburn, as it doesn't account for 
  the diurnal patterns of fire spread intensity.

The whole-fire run is always kept alongside the chains: `full_life` and the
figures read it. A chain that cannot be built (empty ignition, uncovered
landscape) is recorded as failed and the fire's other windows still run.

Output layout:

```text
<out>/
  manifest.json                 # per-fire entries + the tool stack (python,
                                # pyproj, PROJ, rasterio, GDAL)
  sample_thresholds.csv         # whole-fire per-sample burn thresholds
  chain_sample_thresholds.csv   # per-chain-sample thresholds (--chains)
  simulation_times.csv          # run timings, one row per run
  fires/<fire_id>/              # MTT inputs and outputs for the whole fire
    chains.json                 # the fire entry incl. every chain (--chains)
    chains/<start>/             # one six_day chain: same files as the fire
```

## Evaluate against the real data

`wildfire.runners.eval_mtt` reads that tree and the real product, matches each
fire's arrival field to the real labels, and writes metrics plus the same
per-fire forecast GIFs the learned baseline produces. It shares the chains, the
window cuts and the aggregation with `eval_baseline`
(`wildfire.baseline.evaluation`), so `--eval-protocol six_day` (independent
six-day windows, the default) and `full_life` (one chain per fire) mean here
exactly what they mean there.

Which simulated field each protocol reads depends on the baseline:

| baseline | `six_day` (metrics and figures) | `full_life` |
|---|---|---|
| built with `--chains` | the chain's own arrival field at that window's start, burn clock reset to the chain start | the whole-fire run |
| default (full fire) | the whole-fire field sliced at each window's origin | the whole-fire run |

In chain mode a window whose chain failed is reported under
`metrics.json:skipped_windows` and the fire keeps its other windows.

```bash
python -m wildfire.runners.eval_mtt \
  --baseline-dir /mnt/wildfire/surrogate-model/mtt-baseline \
  --real-data /mnt/wildfire/real-data/v5_wildfires_2026-10-08 \
  --eval-protocol six_day
```

`--all-chains` draws every protocol chain of every selected fire (`--vis-only`
for pictures without scoring, `--chain-start` for one chain start), so this
runner replaces the old bulk chain visualizer.

Metric definitions are in [metrics](metrics.md); the per-fire figures are the
forecast GIFs described in [visualizations](visualizations.md).
The adapter itself is `wildfire.simulator.eval`.
