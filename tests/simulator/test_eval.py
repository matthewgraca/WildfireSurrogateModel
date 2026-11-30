"""Tests for the MTT baseline vs real-data evaluation (wildfire.simulator.eval).

The synthetic real root from ``conftest`` grows a fire in 18-row bands per
12-hour step. A baseline whose arrival minutes are ``band * 180`` therefore
reproduces the product's cumulative labels exactly at every threshold the
generator writes (``180*(step+1)``) — any off-by-one in the step/threshold
mapping, the window origin, or the south-up orientation breaks that equality.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wildfire.simulator import eval as me
from wildfire.viz import baseline as rv
from wildfire.baseline.dataset import RealDataStore
from wildfire.metrics.real import FireRollout
from wildfire.simulator import mtt as mb

WIN = 135
BAND_DEG = 180.0          # minutes per arrival band in the synthetic field


def _band_grid(size=260):
    """Same field as ``conftest._arrival_grid``: 18-row band per step."""
    rows, cols = np.mgrid[0:size, 0:size]
    arr = np.full((size, size), -1, dtype=np.int16)
    inside = (rows >= 60) & (rows < 150) & (cols >= 60) & (cols < 130)
    arr[inside] = ((rows[inside] - 60) // 18)
    return arr


@pytest.fixture()
def mtt_root(real_root, tmp_path):
    """A baseline tree whose arrival field is the fixture's exact growth."""
    bands = _band_grid()
    minutes = np.where(bands >= 0, bands * BAND_DEG, -1.0).astype(np.float32)
    samples = pd.read_csv(real_root / "samples.csv")
    fires = pd.read_csv(real_root / "fires.csv")
    root = tmp_path / "baseline"
    (root / "fires").mkdir(parents=True)
    rows, manifest_fires = [], {}
    for fire_id in fires["fire_id"]:
        steps = samples[samples["fire_id"] == fire_id].sort_values("step")
        # The fixture's lat0/lon0 are not the product's centre convention, so
        # the union window is computed from the row/col corners directly (the
        # evaluation never reads lat0/lon0).
        row0 = int(steps["row0"].min())
        col0 = int(steps["col0"].min())
        n_rows = int(steps["row0"].max()) - row0 + WIN
        n_cols = int(steps["col0"].max()) - col0 + WIN
        first = steps.iloc[0]
        lat0 = float(first["lat0"]) + (row0 - int(first["row0"])) * mb.CELL_DEG
        lon0 = float(first["lon0"]) + (col0 - int(first["col0"])) * mb.CELL_DEG
        fire_dir = root / "fires" / fire_id
        fire_dir.mkdir()
        union = minutes[row0:row0 + n_rows, col0:col0 + n_cols]
        np.savez_compressed(fire_dir / "arrival_datagrid.npz", arrival=union,
                            lat0=lat0, lon0=lon0, res_deg=mb.CELL_DEG,
                            orientation="row0=south")
        for row in steps.itertuples():
            rows.append({
                "fire_id": fire_id, "sample_index": 0, "step": int(row.step),
                "t_input": row.t_input, "t_label": row.t_label,
                "window_origin_row": int(row.row0) - row0,
                "window_origin_col": int(row.col0) - col0,
                "burn_minutes": mb.MINUTES_PER_STEP * (int(row.step) + 1),
                # a Windows path from the generating box: must not be used
                "arrival_tif": f"E:\\Research\\mtt-baseline\\fires\\{fire_id}\\"
                               "mtt_MTT_ArrivalTime.tif",
            })
        manifest_fires[fire_id] = {
            "status": "ok",
            "data": {"n_samples": len(steps), "union_rows": n_rows,
                     "union_cols": n_cols, "sim_minutes":
                     mb.MINUTES_PER_STEP * len(steps)},
            "landscape": {"filled_fraction": 0.0},
            "run": {"seconds": 1.5},
            "edge_burn_cells": 0,
            "arrival_datagrid": {"path": f"E:\\Research\\...\\{fire_id}\\"
                                         "arrival_datagrid.npz"},
        }
    pd.DataFrame(rows).to_csv(root / "sample_thresholds.csv", index=False)
    with open(root / "manifest.json", "w") as f:
        json.dump({"generated": "2026-11-16T00:00:00",
                   "params": {"mtt": {"sim_minutes_per_sample": 180}},
                   "fires": manifest_fires}, f)
    return root


@pytest.fixture()
def mtt_base(mtt_root):
    return me.read_baseline(mtt_root)


@pytest.fixture()
def store(real_root):
    # "perimeter" first: the chain's channel 0 is the fire-state slot.
    return RealDataStore(
        real_root, channels=["perimeter", "elev", "fbfm_mode", "wn_u10", "wn_v10"],
        norm_stats=real_root / "norm_cache" / "stats.json",
        load_norm_stats=False)


def test_read_baseline_requires_the_tree_layout(mtt_base):
    assert mtt_base.fire_ids() == ["V5_2020_2020_00001", "V5_2020_2020_00002"]
    assert mtt_base.simulated() == mtt_base.fire_ids()
    # the manifest's Windows path is provenance; the file comes from the layout
    arrival = mtt_base.arrival("V5_2020_2020_00001")
    # origins (10,20) (11,21) (12,21) (12,22) -> 137 x 137 union window
    assert arrival.dtype == np.float32 and arrival.shape == (137, 137)
    assert mtt_base.arrival("V5_2020_2020_00002").shape == (195, 135)


def test_arrival_rejects_a_flipped_orientation(mtt_root, mtt_base):
    path = mtt_root / "fires" / "V5_2020_2020_00002" / "arrival_datagrid.npz"
    with np.load(path) as z:
        payload = {k: z[k] for k in z.files}
    payload["orientation"] = np.array("row0=north")
    np.savez_compressed(path, **payload)
    with pytest.raises(me.MttBaselineError, match="orientation"):
        me.read_baseline(mtt_root).arrival("V5_2020_2020_00002")


def test_nonburnable_mask_covers_no_data_and_nb_classes():
    fuel = np.array([[101, 91, 186], [0, 98, np.nan]], dtype=np.float32)
    mask = me.nonburnable_mask(fuel)
    assert mask.tolist() == [[False, True, False], [True, True, True]]
    assert me.NONBURNABLE_FUELS == frozenset({0, 91, 92, 93, 98, 99})


def test_elevation_and_wind_are_the_requested_channels(mtt_base, store):
    # The fixture's elev is static (read from the chain start = sample 1: 110 m)
    # and its wind varies per step (wn_u10 = 5+j, wn_v10 = -1-j for j=1..3), so
    # a mean over the chain stays inside [6, 8] / [-4, -2]. Reading the state
    # mask instead (the bug this pins) would give 0/1 for both.
    rollout = me.build_rollout(store, mtt_base, "V5_2020_2020_00001")
    assert rollout.elev.dtype == np.float32
    np.testing.assert_allclose(rollout.elev, 110.0)
    assert 6.0 <= float(np.nanmin(rollout.wind_u)) <= float(np.nanmax(rollout.wind_u)) <= 8.0
    assert -4.0 <= float(np.nanmin(rollout.wind_v)) <= float(np.nanmax(rollout.wind_v)) <= -2.0


def test_store_must_keep_perimeter_first(mtt_base, real_root):
    bad = RealDataStore(real_root, channels=["elev", "wn_u10"],
                        load_norm_stats=False)
    with pytest.raises(me.MttBaselineError, match="first channel"):
        me.build_rollout(bad, mtt_base, "V5_2020_2020_00001")


def test_rollout_carries_the_nonburnable_fuel_mask(mtt_base, store):
    # the fixture's fbfm_mode is 3.0 (not a fuel code) -> nothing non-burnable
    rollout = me.build_rollout(store, mtt_base, "V5_2020_2020_00001")
    assert rollout.nonburnable.shape == (WIN, WIN)
    assert not rollout.nonburnable.any()
    assert rollout.meta["nonburnable_cells"] == 0


def test_burn_minutes_clock_matches_the_generator():
    # 6 burn h per 24 wall h == 180 burn min per 12 wall h
    assert mb.MINUTES_PER_STEP / mb.WALL_HOURS_PER_STEP == \
        me.BURN_MINUTES_PER_WALL_HOUR
    assert me.burn_minutes_to_wall_hours(180) == pytest.approx(12.0)
    assert me.burn_minutes_to_wall_hours(7920) == pytest.approx(528.0)


def test_rollout_reproduces_the_real_growth_exactly(mtt_base, store):
    rollout = me.build_rollout(store, mtt_base, "V5_2020_2020_00001")
    # fire A's first sample is the pre-fire placeholder, so the chain starts at 1
    assert rollout.start_step == 1
    assert rollout.n_steps == 3
    assert rollout.pred_label == "MTT" and rollout.start_label == "simulation"
    assert rollout.meta["burn_minutes"] == [360.0, 540.0, 720.0]
    for pred, truth in zip(rollout.pred, rollout.truth):
        assert pred.dtype == bool and pred.shape == (WIN, WIN)
        np.testing.assert_array_equal(pred, truth)
    assert np.nanmax(rollout.pred_arrival_hours) == pytest.approx(48.0)
    # the chain starts at sample 1, whose window sits at union offset (1, 1)
    field = np.load(mtt_base.root / "fires" / "V5_2020_2020_00001" /
                    "arrival_datagrid.npz")["arrival"][1:1 + WIN, 1:1 + WIN]
    finite = np.isfinite(rollout.pred_arrival_hours)
    np.testing.assert_allclose(
        rollout.pred_arrival_hours[finite],
        field[finite] / me.BURN_MINUTES_PER_WALL_HOUR, rtol=0, atol=1e-5)


def test_rollout_scores_perfectly(mtt_base, store):
    from wildfire.metrics import real as rm

    rollout = me.build_rollout(store, mtt_base, "V5_2020_2020_00001")
    names = ("final_iou", "avg_step_iou", "precision_final", "recall_final")
    metrics = rm.compute_metrics(rollout, names)
    for name in names:
        assert metrics[name] == pytest.approx(1.0), name


def test_rollout_handles_a_drifting_window(mtt_base, store):
    # fire B's third sample jumps 60 rows north; the chain is still cut at the
    # start window, so the accumulated truth must match the MTT field there.
    from wildfire.metrics import real as rm

    rollout = me.build_rollout(store, mtt_base, "V5_2020_2020_00002")
    assert rollout.n_steps == 3
    metrics = rm.compute_metrics(rollout, ("final_iou", "avg_step_iou"))
    assert metrics["final_iou"] == pytest.approx(1.0)
    assert metrics["avg_step_iou"] == pytest.approx(1.0)


def test_rollout_meta_carries_the_baseline_provenance(mtt_base, store):
    rollout = me.build_rollout(store, mtt_base, "V5_2020_2020_00001")
    assert rollout.meta["sim_minutes"] == 4 * mb.MINUTES_PER_STEP
    assert rollout.meta["mtt_seconds"] == 1.5
    assert rollout.meta["filled_fraction"] == 0.0
    assert rollout.meta["edge_burn_cells"] == 0
    assert rollout.meta["arrival_minutes_max"] == pytest.approx(720.0)


def test_window_outside_the_arrival_grid_is_an_error(mtt_root, mtt_base, store):
    table = pd.read_csv(mtt_root / "sample_thresholds.csv")
    sel = (table["fire_id"] == "V5_2020_2020_00001") & (table["step"] == 1)
    table.loc[sel, "window_origin_row"] = 500        # past the union grid
    table.to_csv(mtt_root / "sample_thresholds.csv", index=False)
    base = me.read_baseline(mtt_root)
    with pytest.raises(me.MttBaselineError, match="outside the arrival grid"):
        me.build_rollout(store, base, "V5_2020_2020_00001")


def test_missing_step_row_is_an_error(mtt_root, mtt_base, store):
    table = pd.read_csv(mtt_root / "sample_thresholds.csv")
    table = table[~((table["fire_id"] == "V5_2020_2020_00001") &
                    (table["step"] == 2))]
    table.to_csv(mtt_root / "sample_thresholds.csv", index=False)
    base = me.read_baseline(mtt_root)
    with pytest.raises(me.MttBaselineError, match="threshold row"):
        me.build_rollout(store, base, "V5_2020_2020_00001")


def test_mtt_figures_are_written(mtt_base, store, tmp_path):
    rollout = me.build_rollout(store, mtt_base, "V5_2020_2020_00002")
    paths = [
        rv.render_final_arrival_comparison(rollout, tmp_path / "a.png",
                                           "final_iou=1.000"),
        rv.render_wind_coherence(rollout, tmp_path / "w.png"),
        rv.render_direct_comparison(rollout, tmp_path / "d.png"),
    ]
    for path in paths:
        p = Path(path)
        assert p.is_file() and p.stat().st_size > 5000
    # the MTT wording reaches the figures; the learned baseline keeps "Model"
    assert rv._titles(rollout)[1].startswith("simulation start sample")
    default = FireRollout(
        fire_id="X", name="X", year=2020, state="CA", county="",
        start_step=0, n_steps=1, pred=[np.zeros((WIN, WIN), bool)],
        truth=[np.zeros((WIN, WIN), bool)], scored=[np.ones((WIN, WIN), bool)],
        perim0=np.zeros((WIN, WIN), bool), extent_hours=np.array([12.0]),
        t_hours=np.array([0.0]), pred_arrival_hours=np.zeros((WIN, WIN)),
        truth_arrival_hours=np.zeros((WIN, WIN)), elev=np.zeros((WIN, WIN)))
    assert default.pred_label == "Model"
    assert rv._titles(default)[1].startswith("forecast start sample")


def test_figures_paint_nonburnable_fuels_black(mtt_base, store, tmp_path):
    from PIL import Image

    rollout = me.build_rollout(store, mtt_base, "V5_2020_2020_00002")
    plain = rv.render_final_arrival_comparison(rollout, tmp_path / "plain.png")
    rollout.nonburnable = np.zeros((WIN, WIN), dtype=bool)
    rollout.nonburnable[10:40, 10:40] = True
    marked = rv.render_final_arrival_comparison(rollout, tmp_path / "marked.png")

    def black_px(path):
        img = np.asarray(Image.open(path).convert("RGB"))
        return int((img.max(axis=2) < 10).sum())

    assert black_px(plain) < black_px(marked)
