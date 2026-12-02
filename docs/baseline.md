# Real-data baseline (`wildfire.baseline`)

The **real-data baseline** trains the same MK-UNet from scratch on the v5
wildfire chains (`/mnt/wildfire/real-data/v5_wildfires_*`) — no MTT trials, no
pretrained weights. It is the reference point the MTT baseline and the
fine-tune are compared against.

Everything that reads the real product lives in the **`wildfire.baseline`**
package, so the MTT side (`wildfire.core`, `wildfire.surrogate`) stays
independent of it. The dependency is one-way: `wildfire.baseline` imports the
shared MK-UNet, the scheduled sampler and `ScalarRNG` from `wildfire.core`, and
reads metrics from `wildfire.metrics`; nothing in `wildfire.core` or
`wildfire.surrogate` imports `wildfire.baseline`.

| module | role |
|---|---|
| `wildfire.baseline.rollout` | the canvas chain builder: cuts one window of `canvas/<fire_id>.nc` into chain steps |
| `wildfire.baseline.dataset` | chains, channel selection, normalization, torch dataset, collation |
| `wildfire.baseline.evaluation` | the `six_day` / `full_life` protocols, window cuts and per-fire aggregation |
| `wildfire.baseline.product` | fires.csv/samples.csv parsing, chain alignment for the spread comparison, arrival maps |
| `wildfire.baseline.trainer` | scheduled-sampling training on chains |
| `wildfire.baseline.infer` | autoregressive rollout + the model builder |
| `wildfire.baseline.tb` | TensorBoard scalars and per-fire figures |
| `wildfire.baseline.transforms` | per-channel z-score normalization |

Metrics live in `wildfire.metrics.real` ([guide](metrics.md)); the per-fire
figures are the forecast GIFs of `wildfire.viz.forecast`/`wildfire.viz.bundles`
([guide](visualizations.md)).

Two runners do the whole flow:

```bash
# 1. train (scheduled sampling, epoch-varying chains)
python -m wildfire.runners.train_baseline --config configs/baseline/train.yaml \
  --output-dir /mnt/wildfire/surrogate-model/real-baseline

# 2. metrics + visualizations on the validation split
python -m wildfire.runners.eval_baseline --run-dir /mnt/wildfire/surrogate-model/real-baseline \
  --real-data /mnt/wildfire/real-data/v5_wildfires_2026-10-08
```

Related guides: [throughput and the decompressed mirror](performance.md),
[metrics](metrics.md), [figures](visualizations.md),
[resuming and TensorBoard](monitoring.md).

## Data contract

One 12-hour sample per step, 135×135 windows (see the dataset's `README.md` and
`CANVAS.md`). `wildfire.baseline.rollout` reads the product's canvas
(`canvas/<fire_id>.nc`, an HDF5 file with one field per channel on the fire's
own grid) and cuts **chains**: a contiguous run of samples that every step reads
at the *start* sample's window, so the forecast, its inputs and the ground truth
sit on one fixed grid and nothing is shifted. Every cell of the window is
scoreable (`scored` is all True); a cell the product has no data for stays NaN
and the dataset fills it after normalizing. Per step it stores the state
*before* the step, that step's inputs with the forecast's information cutoff
applied (satellite observations zeroed from step 1 on, `wfpi`/`vhi` held at the
forecast start, weather frozen at the 36-48 h step beyond an HRRR forecast's
reach), and the cumulative burned truth.

A missing canvas or `status/<fire_id>.json` is a hard error: there is no
fallback to shifting `samples/<fire_id>.npz` into the start window, which left
the cells a later window did not cover as NaN and let a window read the fire's
later direction (`CANVAS.md`: Palisades six-day IoU 0.570 with the shift versus
0.076 without).

| item | value |
|---|---|
| channels (default) | every channel in `channels.json` except `fbfm_mode` = 54. `fbfm_mode` is the one channel the product ships without normalization statistics, and it is a *nominal* FBFM40 code (32 codes between 91 and 189 in a 6-fire sample), so z-scoring it would invent distances between fuel classes. The seven `fbfm_*` composition channels carry its *group* — the code's group matches `argmax` of those fractions in 96.7 % of 12.1 M cells — but 32 codes collapse into 7 groups, so the within-group detail is not in the default input; include `fbfm_mode` explicitly (with statistics, or one-hot encoded) if you want it |
| model input | those 54 channels + one step-time channel (`hours / 24`) = **55** |
| normalization | `norm_cache/04c547cd280a3e4d.json` z-scores, `log1p` for the channels flagged `log` |
| static channels | the same value at every step: one landscape per fire on its canvas |
| chain seed | the fire's first sample whose perimeter exceeds the 20-cell pre-fire FEDS placeholder (`wildfire.baseline.product.ARTIFACT_THRESHOLD`), read from `samples/<fire_id>.npz` |
| architecture | the MK-UNet body/widths of the MTT surrogate (`channels=[16,32,64,96,160]`), input stem widened to 55 channels, one sigmoid mask output (0.33 M params, same as the MTT checkpoint) |

Training follows `ROLLOUT.md`: each epoch every fire is cut into back-to-back
12-step (6-day) chains from a random start, plus a 50 % chance each of a chain
from the fire's first real sample and from a growing step; a step is given the
model's own forecast with probability `1/(1+exp(-k*(epoch-t0)))` (teacher-forced
early, half and half at `t0`, self-driven late); no gradient flows back through
the mask handed to the next step; burned land never unburned. Validation during
training is one deterministic 12-step chain per val fire, reported as `val_loss`
(checkpoint selection) and `val_iou`.

## Evaluation protocols

`eval_baseline` and `eval_mtt` cut, score and aggregate through
`wildfire.baseline.evaluation`, so both report the same columns for the same
protocol (`--eval-protocol`):

- **`six_day`** (default) — independent six-day windows at samples 0, 12, 24,
  … Each window is a forecast issued from an observed perimeter, so it cannot
  read the fire's later direction; this is the overall comparable number. Fires
  with no window of at least 4 steps are skipped (they still score under
  `full_life`). `metrics.json` carries `per_window` (plus `summary`, the
  set-wide number over windows, and `summary_per_fire`, the mean of the per-fire
  means) and a `per_window.csv` row per window.
- **`full_life`** — one chain per fire, from its first real sample to its last,
  for a per-fire trajectory. `per_window` is `{}` and no `per_window.csv` is
  written.

`per_fire.csv` has one row per fire either way: metadata and cell counts from
the fire's first window, `n_windows`, and the metrics averaged over its windows
(`n_steps` is the fire's sample count under `six_day` and the chain length under
`full_life`). Figures are always drawn from a **full-life** rollout, whichever
protocol scored the numbers.

Useful flags: `--split-key val|train|test|all` (default `val`), `--max-fires N`,
`--metrics-only`, `--vis-only`, `--eval-protocol six_day|full_life`,
`--limit-fires N` (training smoke test),
`--chain-len`, `--batch-size`, `--num-workers`, `--epochs`, `--amp/--no-amp`,
`--data-cache DIR`, `--device`.
