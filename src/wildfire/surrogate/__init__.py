"""The MTT-trained surrogate.

:mod:`wildfire.surrogate.loader` reads MTT trial collections,
:mod:`wildfire.surrogate.burn` is the forward burn process,
:mod:`wildfire.surrogate.trainer` the scheduled-sampling training loop, and
:mod:`wildfire.surrogate.train` the stage-2-neutral ``train()`` entry point
(``wildfire.finetune`` wraps it with the fine-tune contract).
"""
