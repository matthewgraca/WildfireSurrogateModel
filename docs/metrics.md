# Metrics

Every metric lives in `wildfire.metrics`:

| module | content |
|---|---|
| `wildfire.metrics.masks` | `iou(pred, truth, valid)`, `binary_metrics(...)` — cell-wise binary scores over a validity mask |
| `wildfire.metrics.real` | the real-data metric registry, `FireRollout`, per-fire scoring (`compute_metrics`), duration summaries |
| `wildfire.metrics.surrogate` | `rollout_metrics` (evaluation) and `ablation_metrics` (channel ablation) for MTT rollouts |

## Real-data metrics (modular)

Each fire is rolled forward from its first observed perimeter to the end of its
recorded life, then scored per fire. Four metrics are reported by default:

- **`final_iou`** — the final model footprint against the fire's final burned
  footprint (every perimeter unioned to the last timestep),
- **`avg_step_iou`** — mean per-step IoU over the whole rollout,
- **`precision_final`** — of the cells the model calls burned at the end, the
  fraction that really burned,
- **`recall_final`** — of the cells that really burned, the fraction the model
  found.

The precision/recall pair is there because `final_iou` alone is ambiguous: once
the predicted union engulfs the fire, IoU degenerates into a ratio of true to
predicted area, so a long rollout looks "worse" purely because its truth is
small. Reported together, the pair separates over-prediction (precision
collapses, recall stays high) from missed spread (the reverse).

All four are averaged over the validation set and written to
`<out>/metrics.json` (+ `<out>/per_fire.csv`, and `<out>/per_window.csv` under
the default `six_day` protocol). Evaluation is **deterministic**:
`eval_baseline` disables cuDNN autotuning and enables deterministic kernels,
because a timing-based convolution-algorithm choice otherwise flips cells whose
probability sits at the 0.5 mask threshold — measured at 43 of 109 val fires, up
to ±153 cells and 0.014 IoU per fire, while the set-wide mean moved only 4e-4.
With the pin, two invocations of the same checkpoint reproduce `per_fire.csv`
exactly. Training keeps autotuning on (it is a speed win) and does not claim
bit-reproducibility.

Other registered metrics slot in with `--metrics name,name` (or `--metrics
all`): `median_step_iou`, `dice_final`, `growth_ratio`,
`persistence_final_iou`, `arrival_mae_hours`. Add one without touching the
runner:

```python
from wildfire.metrics import real as rm

@rm.register_metric("my_metric", "what it measures")
def _my_metric(rollout: rm.FireRollout) -> float:
    ...
```

Absolute IoU alone is a weak signal on this product (a large fire filling the
window scores high even when it is mostly false positives, and 60 % of samples
have exactly zero growth), which is why the precision/recall,
`persistence_final_iou` and `growth_ratio` companions are one flag away.

## Aggregate analysis: metric vs fire length

`wildfire.runners.plot_duration_metrics` turns an evaluation directory into one
figure and a printed table: each metric's **median over quantile bins of fire
length**, with the inter-quartile range as the bar (binned by
`wildfire.viz.baseline.duration_bin_summary`, drawn by
`wildfire.viz.baseline.render_duration_metrics`). It deliberately draws no
per-fire scatter — 100+ points overplot into noise, and the bins carry both the
trend and the spread.

```bash
python -m wildfire.runners.plot_duration_metrics --run-dir <run dir>   # uses run/real_eval
python -m wildfire.runners.plot_duration_metrics --eval-dir <run>/real_eval --bins 8
```

Default series are `avg_step_iou`, `precision_final`, `recall_final`; `--metrics`
takes any columns `per_fire.csv` has (so re-run `eval_baseline --metrics all`
first if you want others). `final_iou` is available but not plotted by default:
once the predicted union engulfs a fire it degenerates into a ratio of true to
predicted area, which the precision/recall pair explains directly. On the
109-fire v5 validation set the shape is: step IoU declining gently, precision
peaking at mid durations and collapsing on the longest fires (~0.13 beyond 100
steps) while recall climbs to 1.00 — the model progressively filling the window.

## Surrogate rollout metrics

`wildfire.runners.eval_surrogate` scores each rollout with
`wildfire.metrics.surrogate.rollout_metrics`: mean squared error and MAE of the
arrival-time channel, plus IoU/Dice/precision/recall of the binarized mask
(threshold 0.5), averaged over rollout steps. `wildfire.runners.ablation` uses
`ablation_metrics` (IoU, F1, precision, recall) for the channel-mean ablation
study.
