"""Tests for the shared evaluation protocol layer."""

import numpy as np
import pytest

from wildfire.baseline.evaluation import score_windows
from wildfire.metrics.real import FireRollout

WIN = 135


def _rollout(fire_id, start, truth_cells=4, pred_cells=None, n_steps=2):
    """A square fire where ``pred`` is ``truth`` minus its outer ring."""
    pred_cells = truth_cells if pred_cells is None else pred_cells
    truth = np.zeros((WIN, WIN), bool)
    truth[10:10 + truth_cells, 10:10 + truth_cells] = True
    pred = np.zeros((WIN, WIN), bool)
    pred[10:10 + pred_cells, 10:10 + pred_cells] = True
    return FireRollout(
        fire_id=fire_id, name=fire_id, year=2020, state="CA", county="",
        start_step=start, n_steps=n_steps,
        pred=[pred.copy() for _ in range(n_steps)],
        truth=[truth.copy() for _ in range(n_steps)],
        scored=[np.ones((WIN, WIN), bool) for _ in range(n_steps)],
        perim0=truth.copy(),
        extent_hours=np.arange(1, n_steps + 1) * 12.0,
        t_hours=np.arange(n_steps) * 12.0,
        pred_arrival_hours=np.zeros((WIN, WIN), np.float32),
        truth_arrival_hours=np.zeros((WIN, WIN), np.float32),
        elev=np.zeros((WIN, WIN), np.float32))


def test_score_windows_aggregates_per_window_and_per_fire():
    names = ("final_iou", "avg_step_iou")
    entries = [("F", 0, _rollout("F", 0, truth_cells=4)),
               ("F", 12, _rollout("F", 12, truth_cells=8, pred_cells=4)),
               ("G", 0, _rollout("G", 0, truth_cells=6))]
    out = score_windows(entries, names)

    assert sorted(out["per_window"]) == ["F@0", "F@12", "G@0"]
    assert out["per_window"]["F@0"]["final_iou"] == pytest.approx(1.0)
    # 4x4 of the 8x8 truth burned: 16 / 64
    assert out["per_window"]["F@12"]["final_iou"] == pytest.approx(0.25)

    # a fire's score is the mean over its own windows, not over all windows
    assert out["per_fire"]["F"]["final_iou"] == pytest.approx(0.625)
    assert out["per_fire"]["F"]["final_iou"] == pytest.approx(np.mean(
        [out["per_window"]["F@0"]["final_iou"],
         out["per_window"]["F@12"]["final_iou"]]))
    assert out["per_fire"]["G"]["final_iou"] == pytest.approx(1.0)

    # the set-wide summary counts windows; the per-fire one counts fires
    assert out["summary"]["final_iou"]["n"] == 3
    assert out["summary"]["final_iou"]["mean"] == pytest.approx(0.75)
    assert out["summary_per_fire"]["final_iou"]["n"] == 2
    assert out["summary_per_fire"]["final_iou"]["mean"] == pytest.approx(0.8125)
