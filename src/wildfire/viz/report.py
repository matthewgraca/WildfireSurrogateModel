"""Training-report figures and text tables for the surrogate evaluation:
loss curves and the per-scene / overall metric summary."""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def plot_training_curves(logdir, output_dir):
    """Load TensorBoard logs and plot training/validation loss curves.
    Automatically detects and plots per-channel losses if available."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        print("  [!] tensorboard not installed, skipping training curve plot")
        return None, None, None

    train_dir = os.path.join(logdir, "train")
    val_dir = os.path.join(logdir, "val")

    if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
        print(f"  [!] Training logs not found at {logdir}")
        return None, None, None

    train_acc = EventAccumulator(train_dir)
    train_acc.Reload()
    val_acc = EventAccumulator(val_dir)
    val_acc.Reload()

    train_scalars = train_acc.Scalars("Loss")
    val_scalars = val_acc.Scalars("Loss")

    train_steps = [s.step for s in train_scalars]
    train_values = [s.value for s in train_scalars]
    val_steps = [s.step for s in val_scalars]
    val_values = [s.value for s in val_scalars]

    # Detect per-component losses
    available_tags = train_acc.Tags().get('scalars', [])
    val_tags = val_acc.Tags().get('scalars', [])

    # FireSenseNetLoss components
    fire_components = ['Loss/bce', 'Loss/dice', 'Loss/focal']
    has_fire_components = any(tag in available_tags for tag in fire_components)

    # Legacy HybridLoss components
    legacy_components = ['Loss/mask_bce', 'Loss/arrival_mse']
    has_legacy_components = any(tag in available_tags for tag in legacy_components)

    # DistanceMapLoss components
    dml_components = ['Loss/ce', 'Loss/penalty']
    has_dml_components = any(tag in available_tags for tag in dml_components)

    if has_fire_components:
        # Plot combined + 3 FireSenseNet components
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        # Combined loss
        axes[0].plot(train_steps, train_values, label='Train', linewidth=1.5)
        axes[0].plot(val_steps, val_values, label='Val', linewidth=1.5)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Combined Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        component_info = [
            ('Loss/bce', 'Weighted BCE', 'Loss'),
            ('Loss/dice', 'Dice Loss', 'Loss'),
            ('Loss/focal', 'Focal Loss', 'Loss'),
        ]
        for idx, (tag, title, ylabel) in enumerate(component_info):
            ax = axes[idx + 1]
            if tag in available_tags:
                train_data = train_acc.Scalars(tag)
                ax.plot([s.step for s in train_data], [s.value for s in train_data], label='Train', linewidth=1.5)
            if tag in val_tags:
                val_data = val_acc.Scalars(tag)
                ax.plot([s.step for s in val_data], [s.value for s in val_data], label='Val', linewidth=1.5)
            ax.set_xlabel('Epoch')
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.legend()
            ax.grid(True, alpha=0.3)

        fig.suptitle('Training & Validation Loss', fontsize=13)
        fig.tight_layout()

    elif has_legacy_components:
        # Plot combined + legacy per-channel on separate subplots
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Combined loss
        axes[0].plot(train_steps, train_values, label='Train', linewidth=1.5)
        axes[0].plot(val_steps, val_values, label='Val', linewidth=1.5)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Combined Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Mask BCE
        if 'Loss/mask_bce' in available_tags:
            train_mask = train_acc.Scalars("Loss/mask_bce")
            val_mask = val_acc.Scalars("Loss/mask_bce") if 'Loss/mask_bce' in val_tags else []
            axes[1].plot([s.step for s in train_mask], [s.value for s in train_mask], label='Train', linewidth=1.5)
            if val_mask:
                axes[1].plot([s.step for s in val_mask], [s.value for s in val_mask], label='Val', linewidth=1.5)
            axes[1].set_xlabel('Epoch')
            axes[1].set_ylabel('BCE')
            axes[1].set_title('Mask Loss (BCE)')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

        # Arrival MSE
        if 'Loss/arrival_mse' in available_tags:
            train_arr = train_acc.Scalars("Loss/arrival_mse")
            val_arr = val_acc.Scalars("Loss/arrival_mse") if 'Loss/arrival_mse' in val_tags else []
            axes[2].plot([s.step for s in train_arr], [s.value for s in train_arr], label='Train', linewidth=1.5)
            if val_arr:
                axes[2].plot([s.step for s in val_arr], [s.value for s in val_arr], label='Val', linewidth=1.5)
            axes[2].set_xlabel('Epoch')
            axes[2].set_ylabel('MSE')
            axes[2].set_title('Arrival Time Loss (MSE)')
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)

        fig.suptitle('Training & Validation Loss', fontsize=13)
        fig.tight_layout()

    elif has_dml_components:
        # Plot combined + 2 DistanceMapLoss components
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Combined loss
        axes[0].plot(train_steps, train_values, label='Train', linewidth=1.5)
        axes[0].plot(val_steps, val_values, label='Val', linewidth=1.5)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Combined Loss (Distance Map)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        component_info = [
            ('Loss/ce', 'Cross-Entropy (unweighted)', 'Loss'),
            ('Loss/penalty', 'Boundary Penalty Term', 'Loss'),
        ]
        for idx, (tag, title, ylabel) in enumerate(component_info):
            ax = axes[idx + 1]
            if tag in available_tags:
                train_data = train_acc.Scalars(tag)
                ax.plot([s.step for s in train_data], [s.value for s in train_data], label='Train', linewidth=1.5)
            if tag in val_tags:
                val_data = val_acc.Scalars(tag)
                ax.plot([s.step for s in val_data], [s.value for s in val_data], label='Val', linewidth=1.5)
            ax.set_xlabel('Epoch')
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.legend()
            ax.grid(True, alpha=0.3)

        fig.suptitle('Training & Validation Loss', fontsize=13)
        fig.tight_layout()
    else:
        # Single combined plot (legacy / BCELoss only)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(train_steps, train_values, label='Train Loss', linewidth=1.5)
        ax.plot(val_steps, val_values, label='Val Loss', linewidth=1.5)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Training & Validation Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)

        if len(train_values) > 0 and max(train_values) / (min(train_values) + 1e-10) > 100:
            ax.set_yscale('log')

    filepath = os.path.join(output_dir, "training_curves.png")
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close(fig)

    return filepath, (train_steps, train_values), (val_steps, val_values)


def format_table(headers, rows, col_width=14):
    """Format a list of rows into an aligned text table."""
    sep = "+" + "+".join(["-" * (col_width + 2)] * len(headers)) + "+"
    header_row = "|" + "|".join(f" {h:^{col_width}} " for h in headers) + "|"
    lines = [sep, header_row, sep]
    for row in rows:
        formatted = []
        for val in row:
            if isinstance(val, float):
                formatted.append(f" {val:>{col_width}.6f} ")
            else:
                formatted.append(f" {str(val):>{col_width}} ")
        lines.append("|" + "|".join(formatted) + "|")
    lines.append(sep)
    return "\n".join(lines)




def _summary_table_rows(all_metrics):
    """Return (headers, rows) for the overall summary table."""
    headers = ["Metric", "Mean", "Std", "Min", "Max"]
    keys = ['mse_arrival', 'mae_arrival',
            'iou', 'dice', 'precision', 'recall']
    rows = []
    for key in keys:
        values = [m[key] for m in all_metrics]
        rows.append([key, np.mean(values), np.std(values), np.min(values), np.max(values)])
    return headers, rows


def build_summary_table(all_metrics):
    """Build a summary table with mean and std across all samples."""
    return format_table(*_summary_table_rows(all_metrics))


def _per_scene_summary_table_rows(metrics_by_scene):
    """Return (headers, rows) comparing key metrics across scenes (one row per scene).

    ``metrics_by_scene`` maps scene name -> list of per-sample metric dicts.
    This is the table that isolates new-regime (terrain-aware) performance.
    """
    headers = ["Scene", "N", "IoU", "Dice", "Precision", "Recall", "MAE Arrival"]
    keys = ['iou', 'dice', 'precision', 'recall', 'mae_arrival']
    rows = []
    for scene_name, metrics in metrics_by_scene.items():
        if not metrics:
            rows.append([scene_name, 0, *(float('nan') for _ in keys)])
            continue
        row = [scene_name, len(metrics)]
        for key in keys:
            row.append(float(np.mean([m[key] for m in metrics])))
        rows.append(row)
    return headers, rows


def build_per_scene_summary_table(metrics_by_scene):
    """Build a text table comparing key metrics across scenes (one row per scene)."""
    return format_table(*_per_scene_summary_table_rows(metrics_by_scene))


def build_training_table(train_data, val_data):
    """Build a table summarizing training curve stats."""
    train_steps, train_values = train_data
    val_steps, val_values = val_data

    headers = ["Statistic", "Train Loss", "Val Loss"]
    rows = [
        ["Total Epochs", len(train_steps), len(val_steps)],
        ["Final", train_values[-1], val_values[-1]],
        ["Best", min(train_values), min(val_values)],
        ["Best Epoch", train_steps[int(np.argmin(train_values))],
                       val_steps[int(np.argmin(val_values))]],
        ["Δ (final)", train_values[-1] - val_values[-1], "—"],
    ]
    return format_table(headers, rows)


def save_metrics_table_image(all_metrics, metrics_by_scene, filepath,
                             checkpoint=None, ckpt_epoch=None, dt=None, max_t=None):
    """Render the per-scene and overall summary tables as a single PNG image.

    Replaces the previous metrics.csv / summary.txt outputs.
    """
    scene_headers, scene_rows = _per_scene_summary_table_rows(metrics_by_scene)
    sum_headers, sum_rows = _summary_table_rows(all_metrics)

    def fmt(v):
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    ratios = [max(len(scene_rows), 1), len(sum_rows)]
    fig, axes = plt.subplots(2, 1, figsize=(10, 0.55 * (sum(ratios) + 2) + 1.8),
                             gridspec_kw={"height_ratios": ratios})

    meta = []
    if checkpoint:
        meta.append(f"checkpoint: {os.path.basename(checkpoint)}")
    if ckpt_epoch is not None:
        meta.append(f"epoch: {ckpt_epoch}")
    if dt is not None and max_t is not None:
        meta.append(f"dt: {dt}, max_t: {max_t}")
    title = f"Evaluation Results ({len(all_metrics)} samples)"
    if meta:
        title += "  —  " + "  |  ".join(meta)
    fig.suptitle(title, fontsize=13)

    for ax, panel_title, headers, rows in (
        (axes[0], "PER-SCENE SUMMARY", scene_headers, scene_rows),
        (axes[1], "OVERALL SUMMARY", sum_headers, sum_rows),
    ):
        ax.axis("off")
        ax.set_title(panel_title, fontsize=12, loc="left", pad=10)
        table = ax.table(
            cellText=[[fmt(v) for v in row] for row in rows],
            colLabels=headers,
            loc="center",
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        for (r, _), cell in table.get_celld().items():
            if r == 0:
                cell.set_facecolor("#333333")
                cell.set_text_props(color="white", fontweight="bold")
            elif r % 2 == 0:
                cell.set_facecolor("#f0f0f0")

    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return filepath


