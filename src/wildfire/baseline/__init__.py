"""The real-data baseline — not the MTT fine-tune (see ``wildfire.finetune``).

Everything that reads the real wildfire product (``v5_wildfires_*``: FEDS
perimeters on VIIRS, HRRR weather, LANDFIRE fuels, 135x135 windows, 12 h steps)
lives here:

* :mod:`wildfire.baseline.product` — fires.csv/samples.csv parsing, chain
  loading, crop alignment and the arrival maps,
* :mod:`wildfire.baseline.dataset` — chains, normalization, torch dataset,
  collation,
* :mod:`wildfire.baseline.trainer` — scheduled-sampling training on chains,
* :mod:`wildfire.baseline.infer` — full-life autoregressive rollout and the
  model builder,
* :mod:`wildfire.baseline.tb` — TensorBoard scalars and fire figures,
* :mod:`wildfire.baseline.transforms` — per-channel z-score normalization.

Dependency direction is one way: ``baseline`` imports the shared primitives in
``wildfire.core`` (the MK-UNet and its symmetric pad-to-multiple rule, the
scheduled sampler, ``ScalarRNG``) and reads metrics from ``wildfire.metrics``;
``wildfire.core`` and ``wildfire.surrogate`` never import ``baseline``.
"""
