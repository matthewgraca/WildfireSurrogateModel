# Visualizations

Every figure lives in `wildfire.viz`:

| module | figures |
|---|---|
| `wildfire.viz.basic` | `save_frame` (channel grid), `save_comparison` (prediction/truth pair) |
| `wildfire.viz.maps` | `render_to_array` (figure → uint8 RGB), `render_fat_montage` (final arrival maps, one column per sample) |
| `wildfire.viz.surrogate` | static input channels, mask rollout, final arrival map, plus the saving wrappers `save_input_channels_figure`, `save_rollout_figure`, `save_final_arrival_figure` and `save_ablation_visuals` |
| `wildfire.viz.diagnostics` | `plot_static_channels` (landscape bands + wind quiver), `plot_burn_process` (input/target at each step) |
| `wildfire.viz.report` | training curves and the per-scene / overall metrics tables as one PNG |
| `wildfire.viz.baseline` | the real-data baseline's per-fire figures and the duration-metric panels |
| `wildfire.viz.realfire` | real-fire rollout: input-channel dumps, arrival map, basemap GIF (the sample builder/step are `wildfire.surrogate.rollout`) |
| `wildfire.viz.compare` | surrogate-vs-real comparison: per-step GIF, arrival maps, combined basemap, timeline |

Import direction is one-way: `wildfire.viz` reads from `core`, `surrogate`,
`baseline` and `metrics`; nothing in those imports `wildfire.viz`.

## Real-data baseline figures

Per fire, all over the elevation under the fire (from the real data's `elev`
channel — no basemap or API call), for a seeded sample of fires
(`--num-visuals`, default 5) or one named fire
(`--fire-name "Claremont" --year 2020`, or `--fire-id`):

| file | content |
|---|---|
| `final_arrival_comparison.png` | real vs predicted fire arrival time on terrain, `YlOrRd` on one shared hour scale (start of the fire yellow → end red) |
| `wind_coherence.png` | the same pair with the rollout-mean wind (terrain-adjusted `wn_*`, else HRRR `u10/v10`) as a quiver field |
| `direct_comparison.png` | final real vs predicted footprint cell-by-cell: yellow = true positive, blue = false positive, red = false negative, gray = the fire already burning at the forecast start |

```text
<out>/
  metrics.json            # config, per-fire metrics, summary, per_fire_extra, figures
  per_fire.csv            # one row per scored fire
  duration_metrics.png    # from plot_duration_metrics (see metrics.md)
  fires/<name>_<fire_id>/
    final_arrival_comparison.png
    wind_coherence.png
    direct_comparison.png
```

The MTT baseline's evaluation writes the same set from its arrival fields
(`wildfire.runners.eval_mtt`).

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
