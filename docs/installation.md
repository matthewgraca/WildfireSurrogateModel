# Installation

## Environment

```bash
conda env create -f environment.yml
conda activate wildfire_env
pip install -e .
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 # or thru here: https://pytorch.org/get-started/locally/
```

`environment.yml` lists the direct dependencies; `environment.lock.yml` is the
fully pinned export of the environment the runs were made in (platform-specific,
use it to reproduce exactly).

The package requires Python ≥ 3.14 (`pyproject.toml`) and installs the single
import package `wildfire`, with one subpackage per concern (`core`, `surrogate`,
`finetune`, `baseline`, `simulator`, `viz`, `metrics`, `runners`). See the
[README](../README.md) for the map.

## Imports

With the editable install (`pip install -e .`) everything imports as
`wildfire.<subpackage>.<module>`. The test suite gets `src/` and the repository
root from `pyproject.toml`'s `[tool.pytest.ini_options] pythonpath`, so
`python -m pytest` works without setting `PYTHONPATH`. Every CLI runs as a
module, e.g.:

```bash
python -m wildfire.runners.train_surrogate --help
```
