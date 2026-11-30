"""Raster helpers shared by every figure module: figure -> uint8 array,
and the per-scene montage used by the surrogate and baseline TensorBoard
callbacks."""
import io

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image


def render_to_array(fig, dpi):
    """Rasterize an open figure to a uint8 RGB (H, W, 3) array, then close it.

    Public because ``wildfire.viz.baseline`` reuses it to log real-data figures to
    TensorBoard (``SummaryWriter.add_image`` needs the HWC uint8 form).
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def render_fat_montage(pred_fats, gt_fats, sample_ids, title="", dpi=50):
    """Snapshot of final arrival-time maps for a set of samples.

    Two rows (predicted, ground truth) with one column per sample. All cells
    share a fixed [0, 1] color scale (normalized arrival time) so predicted
    and ground truth are directly comparable. Unburned pixels (FAT == 0)
    render as blank.

    Args:
        pred_fats: sequence of final predicted FAT maps (H, W), tensors or
            ndarrays, normalized time units.
        gt_fats: matching sequence of ground-truth FAT maps.
        sample_ids: one label per sample (used as cell titles).
        title: optional figure title (e.g. scene name and epoch).
        dpi: rasterization resolution of the returned image.

    Returns:
        uint8 (H, W, 3) RGB array.
    """
    if len(pred_fats) != len(gt_fats):
        raise ValueError(
            f"pred_fats ({len(pred_fats)}) and gt_fats ({len(gt_fats)}) must match"
        )
    if len(pred_fats) == 0:
        raise ValueError("render_fat_montage requires at least one sample")

    def _to_np(x):
        return x.numpy() if isinstance(x, torch.Tensor) else x

    n = len(pred_fats)
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 7), squeeze=False)

    for col in range(n):
        pred = _to_np(pred_fats[col])
        gt = _to_np(gt_fats[col])
        for ax, fat in ((axes[0, col], pred), (axes[1, col], gt)):
            ax.imshow(
                np.where(fat == 0, np.nan, fat),
                cmap='YlOrRd', vmin=0, vmax=1, aspect='equal',
            )
            ax.axis('off')
        axes[0, col].set_title(f"sample {sample_ids[col]:02d}", fontsize=9)

    axes[0, 0].set_ylabel("Predicted", fontsize=10)
    axes[1, 0].set_ylabel("Ground Truth", fontsize=10)

    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()

    return render_to_array(fig, dpi)
