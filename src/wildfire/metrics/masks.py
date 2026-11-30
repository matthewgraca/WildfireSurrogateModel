"""Binary-mask metrics over a validity mask."""

import numpy as np

_EPS = 1e-9


def iou(pred, truth, valid) -> float:
    """Cell-wise IoU restricted to ``valid`` (0.0 when the union is empty)."""
    pred_b = np.asarray(pred, dtype=bool)
    truth_b = np.asarray(truth, dtype=bool)
    union = ((pred_b | truth_b) & valid).sum()
    if union < _EPS:
        return 0.0
    inter = ((pred_b & truth_b) & valid).sum()
    return float(inter / union)


def binary_metrics(pred, truth, valid) -> dict:
    """IoU, Dice, precision and recall for two binary masks over ``valid``."""
    pred_b = np.asarray(pred, dtype=bool)
    truth_b = np.asarray(truth, dtype=bool)
    v = np.asarray(valid, dtype=bool)
    inter = np.logical_and(np.logical_and(pred_b, truth_b), v).sum()
    union = np.logical_and(np.logical_or(pred_b, truth_b), v).sum()
    p = np.logical_and(pred_b, v).sum()
    t = np.logical_and(truth_b, v).sum()
    iou = inter / union if union > _EPS else 0.0
    dice = 2.0 * inter / (p + t) if (p + t) > _EPS else 0.0
    precision = inter / p if p > _EPS else 0.0
    recall = inter / t if t > _EPS else 0.0
    return {"iou": float(iou), "dice": float(dice),
            "precision": float(precision), "recall": float(recall)}

