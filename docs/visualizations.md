# Visualizations

Every figure lives in `wildfire.viz`:

| module | figures |
|---|---|
| `wildfire.viz.basic` | `save_frame` (channel grid), `save_comparison` (prediction/truth pair) |
| `wildfire.viz.maps` | `render_to_array` (figure → uint8 RGB), `render_fat_montage` (final arrival maps, one column per sample) |
| `wildfire.viz.surrogate` | static input channels, mask rollout, final arrival map, plus the saving wrappers `save_input_channels_figure`, `save_rollout_figure`, `save_final_arrival_figure` and `save_ablation_visuals` |
| `wildfire.viz.diagnostics` | `plot_static_channels` (landscape bands + wind quiver), `plot_burn_process` (input/target at each step) |
| `wildfire.viz.report` | training curves and the per-scene / overall metrics tables as one PNG |
| `wildfire.viz.baseline` | the real-data baseline's footprint classifier (TensorBoard) and the duration-metric panels |
| `wildfire.viz.forecast`, `wildfire.viz.bundles` | per-fire forecast GIFs: one bundle per chain (raw inputs, start perimeter, truth, forecast) and several bundles as one animation |
| `wildfire.viz.realfire` | real-fire rollout: input-channel dumps, arrival map, basemap GIF (the sample builder/step are `wildfire.surrogate.rollout`) |
| `wildfire.viz.compare` | surrogate-vs-real comparison: per-step GIF, arrival maps, combined basemap, timeline |

Import direction is one-way: `wildfire.viz` reads from `core`, `surrogate`,
`baseline` and `metrics`; nothing in those imports `wildfire.viz`.

## Real-data baseline figures

The per-fire figures are the forecast-GIF suite of `wildfire.viz.forecast`,
written from the bundles the model is scored on (`wildfire.viz.bundles`): each
chain's raw canvas inputs and start perimeter, the observed truth and the
forecast masks, so the picture and the metrics cannot disagree. Fires come from
a seeded sample (`--num-visuals`, default 5), one named fire
(`--fire-name "Claremont" --year 2020`, or `--fire-id`), or every selected fire
(`--all-fires`, or `--all-chains` in the MTT baseline).

| file | content |
|---|---|
| `bundles/<fire_id>_s<start>.npz` | one chain: raw inputs, start perimeter, observed truth, forecast masks |
| `<fire_id>_s<start>.gif` | that chain frame by frame: forecast vs observed perimeter over the inputs, with per-frame growth and IoU scores |
| `<fire_id>_s<start>.png` | that chain's last frame |
| `<fire_id>_all.gif` | every chain as one animation (`--single`, whose last frame is also written as `.png`) |

```text
<out>/
  metrics.json            # config, per-fire metrics, summary, per_fire_extra, figures
  per_fire.csv            # one row per scored fire
  duration_metrics.png    # from plot_duration_metrics (see metrics.md)
  fires/<name>_<fire_id>/
    bundles/<fire_id>_s<start>.npz
    <fire_id>_s<start>.gif
    <fire_id>_s<start>.png
```

The MTT baseline's evaluation writes the same set from its arrival fields
(`wildfire.runners.eval_mtt`, where `--chain-start` keeps one chain start). The
forecast panel and the acre row are titled with the bundle's label: `VIIRS
Model` for the learned baseline, `MTT` for the simulator. A real product that
lacks any field the renderer draws skips the figures and still writes the
metrics.

## Surrogate figures

`eval_surrogate` writes, per scene: `input_channels/` (the static landscape
channels), `mask/` (the predicted/truth/error mask rollout) and `fat/` (the
final arrival-time map), plus `metrics_table.png` (per-scene and overall
summaries) and `training_curves.png`.

`ablation` writes, per ablated channel, a mask / truth / predicted-FAT triptych
per sample.

`examine_data` draws the burn process at each time step
(`plot_burn_process`) and the static channels (`plot_static_channels`).

## Real-fire figures

`infer_real` writes `results/input_channels.{npz,png}`, `results/arrival_map.*`
and `results/spread.gif` (rollout over a basemap, the real reference perimeter
and the ignition marker) — `wildfire.viz.realfire`. The per-step comparison
against a real product is `wildfire.viz.compare`, driven by
`compare_spread` ([guide](comparison.md)).

## TensorBoard image tags

**MTT surrogate** (and its fine-tune), every `viz_every` epochs
(`viz_every`/`viz_samples_per_scene` in the config):

| tag | content |
|---|---|
| `viz/<scene>/fat_montage` | predicted (top) vs ground-truth (bottom) final arrival-time maps for the tracked samples of that scene, one column per sample, one shared `[0, 1]` scale |

**Real-data baseline**, every `viz_every` epochs (`--viz-every`, default 5):

| tag | content |
|---|---|
| `viz/val/fat_montage` | predicted (top) vs real (bottom) final arrival-time maps for the tracked fires, one column each, one shared hour scale — the same montage the MTT run logs |
| `viz/fire/<fire_id>/direct` | that fire's final footprint cell by cell: yellow = true positive, blue = false positive, red = false negative, gray = fire at the forecast start |
| `IOU/fire/<fire_id>` | the tracked fire's final-step IoU, so hard fires stand out of the average |

Two things to read the baseline images with in mind: the tracked chains are the
*training-time* validation chains (`val_chain_len` steps), not the full-life
rollouts of the metrics section, and the montage's colour scale is one full
chain (`chain_len × 12 h`), so a fire whose window ends before it stops burning
never reaches red.

## Commands

```bash
python -m wildfire.runners.eval_surrogate <experiment dir> --num_samples 10
python -m wildfire.runners.eval_baseline --run-dir <run dir> --real-data <root>
python -m wildfire.runners.eval_mtt --baseline-dir <baseline> --real-data <root>
python -m wildfire.runners.ablation <experiment dir>
python -m wildfire.runners.examine_data --sample 3
python -m wildfire.runners.plot_duration_metrics --run-dir <run dir>
```
