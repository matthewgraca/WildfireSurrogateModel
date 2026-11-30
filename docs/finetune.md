# Fine-tune (stage 2)

The **fine-tune** continues the MTT-trained surrogate from its weights, adding
terrain-aware scenes. It is not the real-data baseline — for that see
[the real-data baseline](baseline.md). The code is
`wildfire.finetune.train`, which is a thin wrapper over
`wildfire.surrogate.train.train`.

## Deltas from `configs/surrogate/train.yaml`

`configs/finetune/train.yaml` differs in exactly three ways:

| delta | why |
|---|---|
| lower learning rate (`1.0e-4`) | warm start: the pretrained features are a good prior, so large early updates would wipe them |
| `finetune.init_checkpoint` set | the checkpoint whose **weights** are loaded (fresh optimizer, epoch counter at 0) |
| extra terrain-aware scenes mixed with the original as an anchor | the new regime (per-cell WindNinja wind, terrain) plus enough old data that the model does not forget the uniform-wind regime |

## Run

```bash
python -m wildfire.runners.train_finetune \
  --config configs/finetune/train.yaml --output-dir runs/finetune
```

`--config` defaults to `configs/finetune/train.yaml`, `--output-dir` to
`runs/finetune`. The runner refuses to start if the config has no
`finetune.init_checkpoint`: a stage-2 run without pretrained weights is a
from-scratch run, which is `train_surrogate`'s job.

The trainer, callbacks, scheduled sampling and TensorBoard logging are the
surrogate's (see [surrogate training](surrogate.md) and
[monitoring](monitoring.md)).
