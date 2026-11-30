"""
ablation - Mean ablation study on input features.

For each feature channel, replaces it with its training set mean and measures
the impact on model performance. A large IoU drop indicates the feature
important; no change means the model ignores it.

Usage:
    python -m wildfire.runners.ablation /mnt/wildfire/surrogate-model/experiment
    python -m wildfire.runners.ablation /mnt/wildfire/surrogate-model/experiment --num_samples 20
"""

import argparse
import copy
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset
from tqdm import tqdm

from wildfire.core.arrays import crop_to_original, pad_to_multiple_center
from wildfire.core.config import load_config
from wildfire.core.models import MK_UNet_Regression
from wildfire.metrics.surrogate import ablation_metrics
from wildfire.surrogate.burn import ForwardBurnProcess
from wildfire.surrogate.dataset import build_multiscene_dataset
from wildfire.surrogate.simulator import ForwardBurnSimulator, fire_burn_step
from wildfire.surrogate.transforms import MinMaxPerChannel
from wildfire.viz.surrogate import save_ablation_visuals


CHANNEL_NAMES = [
    "Fire Mask",          # 0
    "Fire Arrival Time",  # 1
    "Elevation",          # 2
    "Slope",              # 3
    "Aspect",             # 4
    "Fuel Model (FBFM40)",# 5
    "Canopy Cover",       # 6
    "Stand Height",       # 7
    "Canopy Base Height", # 8
    "Canopy Bulk Density",# 9
    "Wind U",             # 10
    "Wind V",             # 11
    "Foliar Moisture",    # 12
    "Time",               # 13 (virtual — appended by step function)
]

# Channels to ablate (all 13 including mask and FAT)
ABLATION_CHANNELS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]


def load_model(checkpoint_path, device):
    """Load model from checkpoint."""
    model = MK_UNet_Regression(
        in_channels=14, out_channels=1,
        channels=[16, 32, 64, 96, 160],
        final_activation='sigmoid'
    )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model'])
    model.to(device)
    model.eval()
    return model


def compute_channel_means(dataset, train_indices):
    """Compute per-channel mean from the training set."""
    means = torch.zeros(13)
    count = 0
    for idx in train_indices:
        sample = dataset[idx]
        means += sample.mean(dim=(1, 2))
        count += 1
    means /= count
    return means


def fire_burn_step_no_time(t, model, inputs, dt=None):
    """fire_burn_step with time channel ablated (set to constant 0)."""
    return fire_burn_step(0, model, inputs, dt=dt)


def fire_burn_step_binarize_fat(t, model, inputs, dt=None):
    """fire_burn_step that binarizes FAT before and after model (removes temporal gradient)."""
    inputs = copy.deepcopy(inputs)
    # Binarize FAT before model sees it: burned = 1, unburned = 0
    mask = inputs[0, 0]
    inputs[0, 1] = (mask > 0).float()
    # Now run normal step (model sees binarized FAT)
    inputs = torch.cat((inputs, torch.full((1, 1, 500, 500), t, device=inputs.device)), dim=1)
    inputs, crop = pad_to_multiple_center(inputs, 32)
    with torch.no_grad():
        pred = model(inputs)
        if isinstance(pred, (list, tuple)):
            pred = pred[0]
        pred_mask = (crop_to_original(pred[0, 0].detach(), crop) > 0.5).float()
        inputs = crop_to_original(inputs, crop)
        inputs[0, 0] = pred_mask
        # FAT update: just binarize (no temporal values)
        inputs[0, 1] = pred_mask
    return inputs[:, :13]


def run_inference_ablated(model, sample, transform, device, dt, max_t,
                          ablate_channel=None, channel_mean=None, ablate_time=False,
                          binarize_fat=False):
    """Run inference with an optional channel ablated (replaced with its mean)."""
    # Keep original sample for ground truth
    sample_original = sample

    if ablate_channel is not None and channel_mean is not None:
        sample = sample.clone()
        sample[ablate_channel] = channel_mean

    if binarize_fat:
        # Don't modify the initial sample — let burn initialization work
        # normally with real FAT values. The step function will binarize FAT
        # at each autoregressive step so the model never sees temporal gradient.
        pass

    burner = ForwardBurnProcess()
    sample_original_transformed = transform(sample_original)

    # Ground truth from ORIGINAL (unablated) sample
    times = np.arange(dt, max_t, dt)
    gt_history = []
    for t in times:
        burned = burner(sample_original_transformed, t)
        gt_history.append(transform.inverse(burned))
    gt_history.append(sample_original)

    # Run simulator with appropriate step function
    if ablate_time:
        step_fn = fire_burn_step_no_time
    elif binarize_fat:
        step_fn = fire_burn_step_binarize_fat
    else:
        step_fn = fire_burn_step
    sample_batched = sample.unsqueeze(0).to(device)
    simulator = ForwardBurnSimulator(
        data=sample_batched, model=model, step=step_fn,
        transform=transform, dt=dt * max_t, max_t=max_t, t0=dt * max_t
    )
    pred_history = simulator.run_to(max_t, return_history=True)
    pred_history = [p.squeeze(0).cpu() for p in pred_history]

    return pred_history, gt_history




def evaluate_condition(model, test_set, transform, device, dt, max_t, num_samples,
                       ablate_channel=None, channel_mean=None, ablate_time=False,
                       binarize_fat=False, label="", output_dir=None):
    """Evaluate model on test set with optional ablation and visualization."""
    all_metrics = {'iou': [], 'f1': [], 'precision': [], 'recall': []}

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)

    for i in tqdm(range(num_samples), desc=f"  {label:<23s}", leave=True):
        sample = test_set[i]
        pred_history, gt_history = run_inference_ablated(
            model, sample, transform, device, dt, max_t,
            ablate_channel=ablate_channel, channel_mean=channel_mean,
            ablate_time=ablate_time, binarize_fat=binarize_fat
        )
        min_len = min(len(pred_history), len(gt_history))
        m = ablation_metrics(pred_history[:min_len], gt_history[:min_len])
        for k in all_metrics:
            all_metrics[k].append(m[k])

        # Save visualization if output_dir is provided
        if output_dir is not None:
            save_ablation_visuals(pred_history[:min_len], gt_history[:min_len], i, output_dir)

    avg = {k: float(np.mean(v)) for k, v in all_metrics.items()}
    print(f"  {'':25s} IoU={avg['iou']:.4f}  F1={avg['f1']:.4f}  Prec={avg['precision']:.4f}  Recall={avg['recall']:.4f}")
    return avg


def main():
    parser = argparse.ArgumentParser(description="Mean ablation study on input features")
    parser.add_argument('experiment_dir', type=str,
                        help='Experiment directory (auto-detects best checkpoint)')
    parser.add_argument('--num_samples', type=int, default=10,
                        help='Number of test samples to evaluate')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config file (default: configs/surrogate/train.yaml)')
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    dt = config['dt']
    max_t = config['max_t']

    # Find best checkpoint
    ckpt_dir = os.path.join(args.experiment_dir, 'checkpoints')
    ckpt_files = sorted(Path(ckpt_dir).glob("best-model-*.pt"))
    if not ckpt_files:
        print(f"Error: No checkpoints found in {ckpt_dir}")
        sys.exit(1)

    def parse_val_loss(p):
        try:
            return float(p.stem.split('-')[-1])
        except ValueError:
            return float('inf')

    checkpoint_path = str(min(ckpt_files, key=parse_val_loss))

    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")

    # Load model
    model = load_model(checkpoint_path, device)

    # Load dataset with same stratified per-scene split as training
    dataset = build_multiscene_dataset(config)
    train_indices, val_indices, _ = dataset.stratified_split(val_frac=0.2, seed=42)
    train_set = Subset(dataset, train_indices)
    test_set = Subset(dataset, val_indices)

    transform = MinMaxPerChannel(dataset.min_val, dataset.max_val)

    num_samples = min(args.num_samples, len(test_set))
    print(f"Samples: {num_samples} from test set")
    print()

    # Compute per-channel means from training set
    print("Computing training set channel means...")
    channel_means = compute_channel_means(dataset, train_set.indices)
    print()

    # --- Baseline (no ablation) ---
    print("=" * 70)
    print(" ABLATION STUDY")
    print("=" * 70)

    ablation_dir = os.path.join(args.experiment_dir, "ablation")
    os.makedirs(ablation_dir, exist_ok=True)

    baseline = evaluate_condition(
        model, test_set, transform, device, dt, max_t, num_samples,
        label="Baseline (no ablation)",
        output_dir=os.path.join(ablation_dir, "baseline")
    )

    # --- Ablation per channel ---
    results = [("Baseline", baseline)]

    for ch in ABLATION_CHANNELS:
        folder_name = CHANNEL_NAMES[ch].lower().replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
        ch_output_dir = os.path.join(ablation_dir, folder_name)

        if ch == 13:
            avg = evaluate_condition(
                model, test_set, transform, device, dt, max_t, num_samples,
                ablate_time=True,
                label=CHANNEL_NAMES[ch],
                output_dir=ch_output_dir
            )
        elif ch == 1:
            # FAT ablation: binarize to remove temporal gradient, keep spatial signal
            avg = evaluate_condition(
                model, test_set, transform, device, dt, max_t, num_samples,
                binarize_fat=True,
                label=CHANNEL_NAMES[ch] + " (binary)",
                output_dir=ch_output_dir
            )
        else:
            avg = evaluate_condition(
                model, test_set, transform, device, dt, max_t, num_samples,
                ablate_channel=ch, channel_mean=channel_means[ch],
                label=CHANNEL_NAMES[ch],
                output_dir=ch_output_dir
            )
        results.append((CHANNEL_NAMES[ch], avg))

    # --- Save CSV ---
    csv_path = os.path.join(args.experiment_dir, "ablation_results.csv")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['condition', 'iou', 'f1', 'precision', 'recall'])
        for name, metrics in results:
            writer.writerow([name, metrics['iou'], metrics['f1'], metrics['precision'], metrics['recall']])
    print(f"\n  CSV saved: {csv_path}")

    # --- Bar chart (residuals relative to baseline) ---
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Compute residuals (ablated IoU - baseline IoU); negative = feature is important
    ablated_results = [(name, metrics) for name, metrics in results if name != "Baseline"]
    # Sort by residual (most negative = most important, at top)
    ablated_sorted = sorted(ablated_results, key=lambda x: x[1]['iou'] - baseline['iou'])

    names = [r[0] for r in ablated_sorted]
    residuals = [r[1]['iou'] - baseline['iou'] for r in ablated_sorted]

    # Color: green for negative (important), red for positive (hurts performance when present)
    colors = ['#D32F2F' if r >= 0 else '#388E3C' for r in residuals]

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(range(len(names)), residuals, color=colors)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel('ΔIoU (ablated − baseline)')
    ax.axvline(x=0, color='black', linewidth=0.8, linestyle='-')
    ax.set_title(f'Mean Ablation Study — Feature Importance\nBaseline IoU = {baseline["iou"]:.4f} (negative = feature is important)')
    ax.grid(True, axis='x', alpha=0.3)

    # Add value labels (on baseline side to avoid clipping)
    for bar, res in zip(bars, residuals):
        if res < 0:
            # Negative bar extends left, place text on right of baseline
            ax.text(0.002, bar.get_y() + bar.get_height()/2,
                    f'{res:+.4f}', va='center', ha='left', fontsize=9)
        else:
            # Positive bar extends right, place text on left of baseline
            ax.text(-0.002, bar.get_y() + bar.get_height()/2,
                    f'{res:+.4f}', va='center', ha='right', fontsize=9)

    fig.tight_layout()
    chart_path = os.path.join(args.experiment_dir, "ablation_chart.png")
    fig.savefig(chart_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Chart saved: {chart_path}")


if __name__ == "__main__":
    main()
