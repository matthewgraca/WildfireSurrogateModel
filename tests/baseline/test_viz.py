"""Tests for the baseline footprint classifier and duration analyses
(wildfire.viz.baseline) and the bundle/GIF writer (wildfire.viz.bundles)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from wildfire.viz import baseline as rv
from wildfire.viz import bundles as bviz
from wildfire.viz import forecast as fviz
from wildfire.baseline.infer import rollout_fire


class ConstMaskModel(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        return [torch.full((x.shape[0], 1, x.shape[2], x.shape[3]), self.value)]


@pytest.fixture()
def rollout(real_store):
    return rollout_fire(ConstMaskModel(0.9), real_store,
                        "V5_2020_2020_00002", device=torch.device("cpu"))


def test_direct_comparison_array_uses_the_class_palette(rollout):
    arr = rv.render_direct_comparison_array(
        rollout.pred[-1], rollout.truth[-1], rollout.scored[-1],
        rollout.perim0, title="t")
    assert arr.dtype == np.uint8 and arr.ndim == 3 and arr.shape[2] == 3
    px = arr.reshape(-1, 3)
    for color in (rv.COLOR_TP, rv.COLOR_FP, rv.COLOR_FN, rv.COLOR_START):
        rgb = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)])
        assert (np.abs(px - rgb).sum(axis=1) == 0).sum() > 10


def test_classify_masks_without_coverage_keeps_every_cell():
    pred = np.zeros((2, 2), bool)
    truth = np.zeros((2, 2), bool)
    pred[0, 0] = truth[0, 0] = True     # TP
    pred[0, 1] = True                   # FP
    truth[1, 0] = True                  # FN
    classes = rv.classify_masks(pred, truth, None, np.zeros((2, 2), bool))
    assert classes.tolist() == [[2, 3], [4, 0]]


def test_classify_final_separates_all_four_classes():
    from wildfire.metrics.real import FireRollout

    shape = (3, 3)
    valid = np.ones(shape, bool)
    truth = np.zeros(shape, bool)
    pred = np.zeros(shape, bool)
    start = np.zeros(shape, bool)
    truth[0, 0] = pred[0, 0] = start[0, 0] = True    # seed: TP recolored to start
    truth[0, 1] = pred[0, 1] = True                  # true positive
    pred[0, 2] = True                                # false positive
    truth[1, 0] = True                               # false negative
    r = FireRollout(
        fire_id="F", name="F", year=2020, state="CA", county="X", start_step=0,
        n_steps=1, pred=[pred], truth=[truth], scored=[valid], perim0=start,
        extent_hours=np.array([12.0]), t_hours=np.array([0.0]),
        pred_arrival_hours=np.full(shape, np.nan, np.float32),
        truth_arrival_hours=np.full(shape, np.nan, np.float32),
        elev=np.zeros(shape, np.float32),
    )
    classes = rv.classify_final(r)
    assert classes[0, 0] == 1        # start wins over true positive
    assert classes[0, 1] == 2
    assert classes[0, 2] == 3
    assert classes[1, 0] == 4
    assert classes[1, 1] == 0        # never burned


def test_unscored_cells_are_not_classified():
    """A prediction outside the real data's coverage must not become a class."""
    from wildfire.metrics.real import FireRollout

    shape = (2, 2)
    r = FireRollout(
        fire_id="F", name="F", year=2020, state="CA", county="X", start_step=0,
        n_steps=1,
        pred=[np.ones(shape, bool)], truth=[np.zeros(shape, bool)],
        scored=[np.array([[True, False], [False, False]])],
        perim0=np.zeros(shape, bool),
        extent_hours=np.array([12.0]), t_hours=np.array([0.0]),
        pred_arrival_hours=np.full(shape, np.nan, np.float32),
        truth_arrival_hours=np.full(shape, np.nan, np.float32),
        elev=np.zeros(shape, np.float32),
    )
    classes = rv.classify_final(r)
    assert classes[0, 0] == 3        # scored false positive
    assert (classes[~np.array([[True, False], [False, False]])] == 0).all()


def test_render_rollouts_writes_the_model_forecast_bundle(real_store,
                                                         renderer_real_root,
                                                         tmp_path):
    """The bundle carries the model's masks over the chain's raw canvas fields."""
    rollout = rollout_fire(ConstMaskModel(0.9), real_store,
                           "V5_2020_2020_00002", device=torch.device("cpu"))
    out = tmp_path / "fig"
    rendered = bviz.render_rollouts(renderer_real_root, [rollout], out)
    stem = f"{rollout.fire_id}_s{rollout.start_step:02d}"
    bundle = out / "bundles" / f"{stem}.npz"
    gif = out / f"{stem}.gif"
    assert rendered == {"dir": out, "bundles": [bundle], "gifs": [gif],
                        "animation": None}
    assert gif.is_file() and gif.with_suffix(".png").is_file()
    with np.load(bundle) as z:
        np.testing.assert_array_equal(z["forecast"], np.stack(rollout.pred))
    assert fviz.model_label(fviz.load(bundle)) == "VIIRS Model"


# ---------------------------------------------------------------------------
# aggregate analysis: metric vs fire length
# ---------------------------------------------------------------------------
def test_duration_bin_summary_bins_medians_and_spearman():
    n_steps = np.array([10, 10, 20, 20, 30, 30, 40, 40], dtype=float)
    series = {"m": np.array([1.0, 3.0, 2.0, 4.0, 5.0, 7.0, 6.0, 8.0])}
    s = rv.duration_bin_summary(series, n_steps, bins=2)

    assert [b["n"] for b in s["bins"]] == [4, 4]
    assert s["bins"][0]["lo"] == 10.0 and s["bins"][1]["hi"] == 40.0
    # first half {1,2,3,4}: median 2.5, quartiles 1.75 / 3.25
    assert s["bins"][0]["m"]["median"] == pytest.approx(2.5)
    assert s["bins"][0]["m"]["q1"] == pytest.approx(1.75)
    assert s["bins"][0]["m"]["q3"] == pytest.approx(3.25)
    # second half {5,6,7,8}
    assert s["bins"][1]["m"]["median"] == pytest.approx(6.5)
    # monotone-ish series (ties in both variables) -> strong positive rank correlation
    rho, p = s["spearman"]["m"]
    assert rho > 0.8 and p < 0.05


def test_duration_bin_summary_single_bin_and_empty():
    s = rv.duration_bin_summary({"m": np.array([1.0, 2.0])},
                                np.array([5.0, 9.0]), bins=1)
    assert len(s["bins"]) == 1 and s["bins"][0]["n"] == 2
    with pytest.raises(ValueError, match="at least one fire"):
        rv.duration_bin_summary({"m": np.array([])}, np.array([]))


def test_duration_metrics_figure_has_one_series_per_metric(tmp_path):
    rng = np.random.default_rng(0)
    n_steps = np.linspace(11, 174, 60)
    series = {name: rng.uniform(0, 1, n_steps.size)
              for name in ("avg_step_iou", "precision_final", "recall_final")}
    s = rv.duration_bin_summary(series, n_steps, bins=4)
    path = rv.render_duration_metrics(s, tmp_path / "d.png", title="t")
    assert Path(path).is_file() and Path(path).stat().st_size > 5000

    fig = rv.duration_metrics_figure(s, title="t")
    ax = fig.axes[0]
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert len(labels) == 3
    assert all("ρ" in text for text in labels)
    # no per-fire scatter: only the binned medians are drawn as data
    assert ax.get_xscale() == "log"
