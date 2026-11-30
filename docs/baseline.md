# Real-data baseline (`wildfire.baseline`)

The **real-data baseline** trains the same MK-UNet from scratch on the v5
wildfire chains (`/mnt/wildfire/real-data/v5_wildfires_*`) — no MTT trials, no
pretrained weights. It is the reference point the MTT baseline and the
fine-tune are compared against.

Everything that reads the real product lives in the **`wildfire.baseline`**
package, so the MTT side (`wildfire.core`, `wildfire.surrogate`) stays
independent of it. The dependency is one-way: `wildfire.baseline` imports the
shared MK-UNet, `shift_window`, the scheduled sampler and `ScalarRNG` from
`wildfire.core`, and reads metrics from `wildfire.metrics`; nothing in
`wildfire.core` or `wildfire.surrogate` imports `wildfire.baseline`.

| module | role |
|---|---|
| `wildfire.baseline.product` | fires.csv/samples.csv parsing, chains, crop alignment, arrival maps |
| `wildfire.baseline.dataset` | chains, channel selection, normalization, torch dataset, collation |
| `wildfire.baseline.trainer` | scheduled-sampling training on chains |
| `wildfire.baseline.infer` | full-life autoregressive rollout + the model builder |
| `wildfire.baseline.tb` | TensorBoard scalars and per-fire figures |
| `wildfire.baseline.transforms` | per-channel z-score normalization |

Metrics live in `wildfire.metrics.real` ([guide](metrics.md)); the figures in
`wildfire.viz.baseline` ([guide](visualizations.md)).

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
`ROLLOUT.md`). `wildfire.baseline.dataset` reads the product directly and
builds **chains**: a contiguous run of samples laid out in its *start* sample's
window, with every later sample's inputs and labels shifted into that window
(`row0`/`col0` make the shift exact) and cells no window covers left as NaN
inputs and unscored. Per step it stores the state *before* the step, that step's
own meteorology/terrain/time, the cumulative burned truth, and the scorable
cells; the satellite-observation channels (`frp`, `n_detections`,
`new_fire_pixels`) are zeroed from step 1 on, because a forecast does not have
them.

| item | value |
|---|---|
| channels (default) | every channel in `channels.json` except `fbfm_mode` = 54. `fbfm_mode` is the one channel the product ships without normalization statistics, and it is a *nominal* FBFM40 code (32 codes between 91 and 189 in a 6-fire sample), so z-scoring it would invent distances between fuel classes. The seven `fbfm_*` composition channels carry its *group* — the code's group matches `argmax` of those fractions in 96.7 % of 12.1 M cells — but 32 codes collapse into 7 groups, so the within-group detail is not in the default input; include `fbfm_mode` explicitly (with statistics, or one-hot encoded) if you want it |
| model input | those 54 channels + one step-time channel (`hours / 24`) = **55** |
| normalization | `norm_cache/04c547cd280a3e4d.json` z-scores, `log1p` for the channels flagged `log` |
| static channels | read from the chain's start window (one landscape per fire), so terrain is never mean-filled |
| chain seed | the fire's first sample whose perimeter exceeds the 20-cell pre-fire FEDS placeholder (`wildfire.baseline.product.ARTIFACT_THRESHOLD`) |
| architecture | the MK-UNet body/widths of the MTT surrogate (`channels=[16,32,64,96,160]`), input stem widened to 55 channels, one sigmoid mask output (0.33 M params, same as the MTT checkpoint) |

Training follows `ROLLOUT.md`: each epoch every fire is cut into back-to-back
12-step (6-day) chains from a random start, plus a 50 % chance each of a chain
from the fire's first real sample and from a growing step; a step is given the
model's own forecast with probability `1/(1+exp(-k*(epoch-t0)))` (teacher-forced
early, half and half at `t0`, self-driven late); no gradient flows back through
the mask handed to the next step; burned land never unburned. Validation during
training is one deterministic 12-step chain per val fire, reported as `val_loss`
(checkpoint selection) and `val_iou`.

Useful flags: `--split-key val|train|test|all` (default `val`), `--max-fires N`,
`--metrics-only`, `--vis-only`, `--limit-fires N` (training smoke test),
`--chain-len`, `--batch-size`, `--num-workers`, `--epochs`, `--amp/--no-amp`,
`--data-cache DIR`, `--device`.
