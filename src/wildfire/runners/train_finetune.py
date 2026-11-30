"""train_finetune - stage-2 fine-tune of the MTT surrogate.

Usage:
    python -m wildfire.runners.train_finetune
    python -m wildfire.runners.train_finetune --config configs/finetune/train.yaml --output-dir runs/finetune
"""

import argparse

from wildfire.finetune.train import run


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune the surrogate from a pretrained checkpoint")
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config file (default: configs/finetune/train.yaml)')
    parser.add_argument('--output-dir', type=str, default='runs/finetune',
                        help='Directory to save checkpoints and training logs (default: runs/finetune)')
    args = parser.parse_args()
    run(args.config, args.output_dir)


if __name__ == "__main__":
    main()
