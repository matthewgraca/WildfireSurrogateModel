# WildfireSurrogateModel

Surrogate models for wildfire spread: an MK-UNet trained on MTT-generated
Farsite trials (`wildfire.surrogate`), a stage-2 fine-tune of it on
terrain-aware scenes (`wildfire.finetune`), and a real-data baseline trained on
real CAL FIRE / NASA FEDS spread chains (`wildfire.baseline`) — with the MTT
simulator runner (`wildfire.simulator`), every figure (`wildfire.viz`), every
metric (`wildfire.metrics`) and every CLI (`wildfire.runners`) as their own
package.

## Quick start

```bash
conda env create -f environment.yml
conda activate wildfire_env
pip install -e .
python -m wildfire.runners.train_surrogate
```

PyTorch usually needs a CUDA-matched reinstall; see
[docs/installation.md](docs/installation.md).

## The seven concerns

| concern | code | config | docs | runner |
|---|---|---|---|---|
| MTT-trained surrogate | `src/wildfire/surrogate/` | `configs/surrogate/train.yaml` | [surrogate.md](docs/surrogate.md) | `python -m wildfire.runners.train_surrogate` |
| fine-tune (stage 2) | `src/wildfire/finetune/` | `configs/finetune/train.yaml` | [finetune.md](docs/finetune.md) | `python -m wildfire.runners.train_finetune` |
| real-data baseline | `src/wildfire/baseline/` | `configs/baseline/train.yaml` | [baseline.md](docs/baseline.md) | `python -m wildfire.runners.train_baseline` / `eval_baseline` |
| MTT simulator runner | `src/wildfire/simulator/` | — | [simulator.md](docs/simulator.md) | `python -m wildfire.runners.build_mtt` / `eval_mtt` |
| visualizations | `src/wildfire/viz/` | — | [visualizations.md](docs/visualizations.md) | inside every evaluation runner |
| metrics | `src/wildfire/metrics/` | — | [metrics.md](docs/metrics.md) | inside every evaluation runner |
| model runners | `src/wildfire/runners/`, `src/wildfire/core/` | `configs/inference/*.toml` | [inference.md](docs/inference.md), [comparison.md](docs/comparison.md) | `python -m wildfire.runners.<name>` |

`wildfire.core` holds the shared pieces (architecture, losses, callbacks,
checkpoints, scheduled sampler, padding/cropping, RNG, viz selection).

## Documentation

| Guide | Contents |
|---|---|
| [Installation](docs/installation.md) | environment, PyTorch, editable install |
| [Surrogate training](docs/surrogate.md) | MTT data layout, the `scenes:` config, the DataLoader pipeline |
| [Fine-tune](docs/finetune.md) | stage-2 fine-tune: pretrained weights, lower LR, extra scenes |
| [Real-data baseline](docs/baseline.md) | chains, training/evaluation flow, data contract |
| [MTT simulator](docs/simulator.md) | baseline assembly, `--mtt-exe`, evaluation against the real product |
| [Metrics](docs/metrics.md) | metric definitions, the registry, duration analysis |
| [Visualizations](docs/visualizations.md) | every figure module, TensorBoard image tags |
| [Real-fire inference](docs/inference.md) | end-to-end rollout on a real CAL FIRE fire |
| [Real-spread comparison](docs/comparison.md) | per-step IoU against NASA FEDS/VIIRS perimeters |
| [Monitoring and resuming](docs/monitoring.md) | checkpoint/resume semantics, TensorBoard |
| [Performance](docs/performance.md) | throughput measurements, decompressed sample mirror |

## Repository layout

| path | contents |
|---|---|
| `src/wildfire/core/` | shared model, training machinery, config, spatial helpers |
| `src/wildfire/surrogate/` | MTT loader, burn process, trainer, rollout, `train()` |
| `src/wildfire/finetune/` | the stage-2 fine-tune entry point |
| `src/wildfire/baseline/` | real-data chains, trainer, inference, TensorBoard |
| `src/wildfire/simulator/` | MTT assembly/run helpers and the MTT-vs-real adapter |
| `src/wildfire/viz/`, `src/wildfire/metrics/` | every figure, every metric |
| `src/wildfire/runners/` | one CLI module per workflow |
| `configs/` | surrogate/finetune/baseline YAML and inference TOMLs |
| `tests/` | pytest suite, mirroring `src/wildfire` (fixtures under `tests/fixtures/`) |
| `tools/` | shell helpers (e.g. `run_experiment.sh`) |

`environment.yml` lists the direct dependencies; `environment.lock.yml` is the
pinned export of the environment the runs were made in. `vendor/` holds the
local Windows MTT drop (`vendor/FireBehaviorModels/`) and is gitignored.
