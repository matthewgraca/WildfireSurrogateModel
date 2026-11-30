"""Rollout metrics for MTT-surrogate evaluation and the channel ablation."""

import numpy as np
import torch


def rollout_metrics(pred_frames, gt_frames):
    """
    Compute metrics between predicted and ground truth frame sequences.
    Compares channel 0 (fire mask) and channel 1 (arrival time).
    """
    metrics = {
        'mse_arrival': [],
        'mae_arrival': [],
        'iou': [],
        'dice': [],
        'precision': [],
        'recall': [],
    }

    for pred, gt in zip(pred_frames, gt_frames):
        pred_mask = pred[0].numpy() if isinstance(pred, torch.Tensor) else pred[0]
        gt_mask = gt[0].numpy() if isinstance(gt, torch.Tensor) else gt[0]
        pred_arr = pred[1].numpy() if isinstance(pred, torch.Tensor) else pred[1]
        gt_arr = gt[1].numpy() if isinstance(gt, torch.Tensor) else gt[1]

        # MSE / MAE on continuous values
        metrics['mse_arrival'].append(float(np.mean((pred_arr - gt_arr) ** 2)))
        metrics['mae_arrival'].append(float(np.mean(np.abs(pred_arr - gt_arr))))

        # Binarize masks (threshold at 0.5) for classification metrics
        pred_binary = (pred_mask > 0.5).astype(np.float32)
        gt_binary = (gt_mask > 0.5).astype(np.float32)

        intersection = float((pred_binary * gt_binary).sum())
        union = float(((pred_binary + gt_binary) > 0).sum())
        pred_sum = float(pred_binary.sum())
        gt_sum = float(gt_binary.sum())

        iou = intersection / (union + 1e-8)
        dice = 2 * intersection / (pred_sum + gt_sum + 1e-8)
        precision = intersection / (pred_sum + 1e-8)
        recall = intersection / (gt_sum + 1e-8)

        metrics['iou'].append(iou)
        metrics['dice'].append(dice)
        metrics['precision'].append(precision)
        metrics['recall'].append(recall)

    # Average over time steps
    return {k: float(np.mean(v)) for k, v in metrics.items()}



def ablation_metrics(pred_frames, gt_frames):
    """Compute IoU, F1, Precision, Recall averaged across time steps."""
    ious, f1s, precisions, recalls = [], [], [], []

    for pred, gt in zip(pred_frames, gt_frames):
        pred_mask = pred[0].numpy() if isinstance(pred, torch.Tensor) else pred[0]
        gt_mask = gt[0].numpy() if isinstance(gt, torch.Tensor) else gt[0]

        pred_binary = (pred_mask > 0.5).astype(np.float32)
        gt_binary = (gt_mask > 0.5).astype(np.float32)

        intersection = float((pred_binary * gt_binary).sum())
        union = float(((pred_binary + gt_binary) > 0).sum())
        pred_sum = float(pred_binary.sum())
        gt_sum = float(gt_binary.sum())

        iou = intersection / (union + 1e-8)
        precision = intersection / (pred_sum + 1e-8)
        recall = intersection / (gt_sum + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        ious.append(iou)
        f1s.append(f1)
        precisions.append(precision)
        recalls.append(recall)

    return {
        'iou': float(np.mean(ious)),
        'f1': float(np.mean(f1s)),
        'precision': float(np.mean(precisions)),
        'recall': float(np.mean(recalls)),
    }


