"""
examine_data - visualize what the model sees at each discrete time step.

Shows the fire mask (channel 0) and arrival time (channel 1) after applying
the burn process at each t, using the normalized (transformed) data that
the model actually receives during training.

Usage:
    python -m wildfire.runners.examine_data
    python -m wildfire.runners.examine_data --sample 3 --num_steps 12
    python -m wildfire.runners.examine_data --output ./tmp/data_viz.png
"""

import argparse
from pathlib import Path

import numpy as np
from torch.utils.data import Subset

from wildfire.core.config import load_config
from wildfire.surrogate.burn import ForwardBurnProcess
from wildfire.surrogate.dataset import build_multiscene_dataset
from wildfire.surrogate.transforms import MinMaxPerChannel
from wildfire.viz.diagnostics import plot_burn_process, plot_static_channels


def main():
    parser = argparse.ArgumentParser(description="Visualize burn process at each time step")
    parser.add_argument("--sample", type=int, default=0, help="Sample index from test set")
    parser.add_argument("--num_steps", type=int, default=8, help="Number of time steps to show")
    parser.add_argument("--dt", type=float, default=None, help="Time step size (default: from config)")
    parser.add_argument("--max_t", type=float, default=None, help="Maximum time (default: from config)")
    parser.add_argument("--config", type=str, default=None, help="Path to config file")
    parser.add_argument("--output", type=str, default="./tmp/examine_data.png", help="Output path")
    args = parser.parse_args()

    config = load_config(args.config)
    args.dt = args.dt if args.dt is not None else config['dt']
    args.max_t = args.max_t if args.max_t is not None else config['max_t']

    # Load test set (same stratified per-scene split as training)
    dataset = build_multiscene_dataset(config)
    _, val_indices, _ = dataset.stratified_split(val_frac=0.2, seed=42)
    test_set = Subset(dataset, val_indices)

    transform = MinMaxPerChannel(dataset.min_val, dataset.max_val)
    burner = ForwardBurnProcess()

    # Get sample and transform
    sample = test_set[args.sample]
    sample_transformed = transform(sample)

    print(f"Sample {args.sample} from test set")
    print(f"  Raw arrival time range: [{sample[1].min():.2f}, {sample[1].max():.2f}]")
    print(f"  Normalized arrival time range: [{sample_transformed[1].min():.4f}, {sample_transformed[1].max():.4f}]")
    print(f"  dt = {args.dt:.6f}, max_t = {args.max_t}")
    print()

    # Select time steps to visualize
    all_times = np.arange(args.dt, args.max_t, args.dt)
    if len(all_times) > args.num_steps:
        indices = np.linspace(0, len(all_times) - 1, args.num_steps, dtype=int)
        times = all_times[indices]
    else:
        times = all_times
    plot_burn_process(burner, sample_transformed, times, Path(args.output))

    # --- Static channels visualization ---
    output_path = Path(args.output)
    static_output = output_path.parent / (output_path.stem + "_channels" + output_path.suffix)
    plot_static_channels(sample, static_output)
    print(f"  Saved: {static_output}")


if __name__ == "__main__":
    main()
