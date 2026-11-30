"""Stage-2 fine-tune of the MTT surrogate: same trainer, pretrained weights,
extra terrain-aware scenes. This is not the real-data baseline (wildfire.baseline)."""
from pathlib import Path

from wildfire.surrogate.train import train as _train

DEFAULT_CONFIG = Path(__file__).parents[3] / "configs" / "finetune" / "train.yaml"


def run(config_path=None, output_dir="runs/finetune"):
    return _train(config_path or DEFAULT_CONFIG, output_dir,
                  require_init_checkpoint=True)
