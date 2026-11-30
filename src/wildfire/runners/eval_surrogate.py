"""
eval_surrogate - post-training evaluation of the MTT-trained surrogate.

Loads a trained checkpoint, runs autoregressive inference on test samples,
produces visual comparisons (predicted vs ground truth fire arrival maps),
plots training curves from TensorBoard logs, and reports quantitative metrics
as formatted tables.

Usage:
    python -m wildfire.runners.eval_surrogate --checkpoint ./checkpoints/best-model-99-0.01.pt
    python -m wildfire.runners.eval_surrogate --checkpoint ./checkpoints/best-model-99-0.01.pt --num_samples 20
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from wildfire.core.config import load_config
from wildfire.core.models import MK_UNet_Regression
from wildfire.metrics.surrogate import rollout_metrics
from wildfire.surrogate.burn import ForwardBurnProcess
from wildfire.surrogate.dataset import build_multiscene_dataset
from wildfire.surrogate.simulator import ForwardBurnSimulator, fire_burn_step
from wildfire.surrogate.transforms import MinMaxPerChannel
from wildfire.viz.report import (
    build_per_scene_summary_table,
    build_summary_table,
    build_training_table,
    plot_training_curves,
    save_metrics_table_image,
)
from wildfire.viz.surrogate import (
    save_final_arrival_figure,
    save_input_channels_figure,
    save_rollout_figure,
)


def load_model(checkpoint_path, device, in_channels=14):
    """Load model from checkpoint."""
    model = MK_UNet_Regression(
        in_channels=in_channels,
        out_channels=1,
        channels=[16, 32, 64, 96, 160],
        final_activation='sigmoid'
    )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model'])
    model.to(device)
    model.eval()
    epoch = checkpoint.get('epoch', -1)
    return model, epoch


def get_test_dataset(config):
    """Load dataset and return the test split (same split as training).

    Mirrors the scene-building and validation-split logic in run.py so the
    evaluated test set matches what training held out.
    """
    dataset = build_multiscene_dataset(config)

    # Same stratified per-scene split as training (deterministic seed), so the
    # evaluated validation samples match what training held out, per scene.
    _, _, per_scene_val = dataset.stratified_split(val_frac=0.2, seed=42)

    transform = MinMaxPerChannel(dataset.min_val, dataset.max_val)
    return dataset, transform, per_scene_val


def run_inference(model, sample, transform, device, dt, max_t):
    """
    Run autoregressive rollout on a single sample.
    Returns predicted history and ground truth history at each time step.
    """
    burner = ForwardBurnProcess()

    # Transform the sample to normalized space (where t ∈ [0,1] is meaningful)
    sample_transformed = transform(sample)

    # Ground truth snapshots at each time step (burn in normalized space,
    # then inverse-transform to raw space to match pred_history)
    times = np.arange(dt, max_t, dt)
    gt_history = []
    for t in times:
        burned = burner(sample_transformed, t)
        gt_history.append(transform.inverse(burned))
    gt_history.append(sample)  # final state (raw)

    # Move sample to device and add batch dimension for inference
    # (simulator applies transform internally, expects raw data)
    sample_batched = sample.unsqueeze(0).to(device)

    # Predicted rollout using the simulator
    simulator = ForwardBurnSimulator(
        data=sample_batched,
        model=model,
        step=fire_burn_step,
        transform=transform,
        dt=dt * max_t,
        max_t=max_t,
        t0=dt * max_t
    )
    pred_history = simulator.run_to(max_t, return_history=True)

    # Remove batch dimension and move to CPU for metrics/visualization
    pred_history = [p.squeeze(0).cpu() for p in pred_history]

    return pred_history, gt_history, times




def main():
    parser = argparse.ArgumentParser(description="Evaluate trained wildfire model")
    parser.add_argument('experiment_dir', type=str, nargs='?', default=None,
                        help='Experiment directory (auto-detects checkpoint, logs, and outputs here)')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint (default: best checkpoint in experiment_dir/checkpoints/)')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Directory to save evaluation outputs (default: experiment_dir)')
    parser.add_argument('--logdir', type=str, default=None,
                        help='TensorBoard log directory (default: experiment_dir/training/)')
    parser.add_argument('--num_samples', type=int, default=10,
                        help='Number of test samples to evaluate')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config file (default: configs/surrogate/train.yaml)')
    parser.add_argument('--dt', type=float, default=None,
                        help='Time step for rollout (default: from config)')
    parser.add_argument('--max_t', type=float, default=None,
                        help='Maximum time for rollout (default: from config)')
    args = parser.parse_args()

    # Resolve paths from experiment_dir if provided
    exp_dir = args.experiment_dir

    if args.checkpoint is None:
        if exp_dir is None:
            parser.error("Either experiment_dir or --checkpoint is required")
        # Find best checkpoint (lowest val_loss in filename)
        ckpt_dir = os.path.join(exp_dir, 'checkpoints')
        if not os.path.isdir(ckpt_dir):
            parser.error(f"No checkpoints directory found at {ckpt_dir}")
        ckpt_files = sorted(Path(ckpt_dir).glob("best-model-*.pt"))
        if not ckpt_files:
            parser.error(f"No checkpoint files found in {ckpt_dir}")
        # Pick the one with the lowest val_loss (last in sorted order by epoch, or parse the loss)
        def parse_val_loss(p):
            try:
                return float(p.stem.split('-')[-1])
            except ValueError:
                return float('inf')
        checkpoint = str(min(ckpt_files, key=parse_val_loss))
    else:
        checkpoint = args.checkpoint

    output_dir = args.output_dir if args.output_dir is not None else (exp_dir if exp_dir else './evaluation_results')
    logdir = args.logdir if args.logdir is not None else (os.path.join(exp_dir, 'training') if exp_dir else './training')

    config = load_config(args.config)
    # CLI args override config if provided
    dt = args.dt if args.dt is not None else config['dt']
    max_t = args.max_t if args.max_t is not None else config['max_t']

    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # ─── Load Model ───────────────────────────────────────────────────────
    print(f"Checkpoint: {checkpoint}")
    model, ckpt_epoch = load_model(checkpoint, device, in_channels=config['in_channels'])
    print(f"Loaded epoch: {ckpt_epoch}")

    # ─── Load Data ────────────────────────────────────────────────────────
    print("\nLoading dataset...")
    full_dataset, transform, per_scene_val = get_test_dataset(config)
    print(f"  Dataset size:  {len(full_dataset)}")
    for scene_name, idxs in per_scene_val.items():
        print(f"  Val[{scene_name}]: {len(idxs)}")

    # ─── Training Curves ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(" TRAINING CURVES")
    print("=" * 60)

    curves_path, train_data, val_data = plot_training_curves(logdir, output_dir)
    if curves_path and train_data and val_data:
        print(build_training_table(train_data, val_data))
        print(f"\n  Saved: {curves_path}")
    else:
        print("  No training logs found.")

    # ─── Inference & Metrics (per scene) ──────────────────────────────────
    print("\n" + "=" * 60)
    print(f" INFERENCE (up to {args.num_samples} val samples per scene)")
    print("=" * 60)

    all_metrics = []
    metrics_by_scene = {}

    for scene_name, val_idxs in per_scene_val.items():
        n_scene = min(args.num_samples, len(val_idxs))
        metrics_by_scene[scene_name] = []
        if n_scene == 0:
            print(f"\n  Scene '{scene_name}': no validation samples, skipping.")
            continue
        print(f"\n  Scene '{scene_name}' ({n_scene} samples):")

        # Per-scene visualization subfolders keep outputs organized.
        mask_dir = os.path.join(output_dir, scene_name, "mask")
        fat_dir = os.path.join(output_dir, scene_name, "fat")
        input_dir = os.path.join(output_dir, scene_name, "input_channels")

        for j in range(n_scene):
            global_idx = val_idxs[j]
            sample = full_dataset[global_idx]  # raw; run_inference transforms internally
            print(f"    [{j + 1:3d}/{n_scene}] Running rollout...", end=" ", flush=True)

            pred_history, gt_history, times = run_inference(
                model, sample, transform, device, dt, max_t
            )

            min_len = min(len(pred_history), len(gt_history))
            metrics = rollout_metrics(pred_history[:min_len], gt_history[:min_len])

            all_metrics.append(metrics)
            metrics_by_scene[scene_name].append(metrics)

            print(f"IoU={metrics['iou']:.4f}  Dice={metrics['dice']:.4f}  "
                  f"MAE_arr={metrics['mae_arrival']:.4f}")

            save_rollout_figure(pred_history, gt_history, j, mask_dir)
            save_final_arrival_figure(pred_history, gt_history, j, fat_dir)
            save_input_channels_figure(sample, j, input_dir)

    # ─── Per-Scene Summary (the new-regime signal) ────────────────────────
    print("\n" + "=" * 60)
    print(" PER-SCENE SUMMARY")
    print("=" * 60)
    print(build_per_scene_summary_table(metrics_by_scene))

    # ─── Overall Summary Table ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(" SUMMARY (across all evaluated samples)")
    print("=" * 60)
    print(build_summary_table(all_metrics))

    # ─── Save to Disk ─────────────────────────────────────────────────────
    table_path = save_metrics_table_image(
        all_metrics, metrics_by_scene,
        os.path.join(output_dir, "metrics_table.png"),
        checkpoint=checkpoint, ckpt_epoch=ckpt_epoch, dt=dt, max_t=max_t,
    )

    print(f"\n  Results saved:")
    print(f"    Metrics table:  {table_path}")
    print(f"    Visuals:        {output_dir}/<scene>/")


if __name__ == "__main__":
    main()
