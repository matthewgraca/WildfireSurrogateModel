"""train_surrogate - train the MTT-trained surrogate from scratch.

Usage:
    python -m wildfire.runners.train_surrogate
    python -m wildfire.runners.train_surrogate --config configs/surrogate/train.yaml --output-dir runs/surrogate
"""

import argparse

from wildfire.surrogate.train import train


def main():
    parser = argparse.ArgumentParser(description="Train wildfire surrogate model")
    parser.add_argument('--output-dir', type=str, default='.',
                        help='Directory to save checkpoints and training logs (default: current directory)')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config file (default: configs/surrogate/train.yaml)')
    args = parser.parse_args()
    train(args.config, args.output_dir)


if __name__ == "__main__":
    main()
