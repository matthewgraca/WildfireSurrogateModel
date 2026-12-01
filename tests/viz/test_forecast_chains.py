"""Tests for the six-day chain visualizations (wildfire.runners.viz_mtt_chains).

The fixture real root grows a fire in 18-row bands per 12-hour step, so a chain
arrival field whose minutes are ``band * 180`` must reproduce the chain's
running truth at every threshold the tree records (``180*(step+1)``). That is
the contract the visualizer shares with ``wildfire.simulator.eval``: a picture
that disagrees with the metrics is a bug in one of them.
"""

import json
import shutil

import h5py
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from wildfire.baseline import rollout as chain_ops
from wildfire.runners import viz_mtt_chains as vm
from wildfire.viz import bundles as bviz

WIN = 135
CANVAS = 260
CELL_DEG = 0.003
BAND_MIN = 180.0
FIRE = "V5_2020_2020_00001"
START, LEN = 0, 4
ROW0, COL0 = 10, 20          # fire's first sample window: the chain's frame


def _band_grid(size=CANVAS):
    """The fixture canvas's growth: one 18-row band per step, five steps."""
    rows, cols = np.mgrid[0:size, 0:size]
    band = np.full((size, size), -1, dtype=np.int16)
    inside = (rows >= 60) & (rows < 150) & (cols >= 60) & (cols < 130)
    band[inside] = (rows[inside] - 60) // 18
    return band


@pytest.fixture()
def viz_tree(real_root, tmp_path):
    """A copy of the fixture real root with every channel the renderer draws."""
    root = tmp_path / "real"
    shutil.copytree(real_root, root)
    channels = json.loads((root / "channels.json").read_text())
    first = len(channels)
    for k, name in enumerate(("rh2", "cc", "wfpi", "fbfm_nonburnable",
                              "lc_water_barren")):
        channels.append({"index": first + k, "name": name,
                         "product": "test", "cadence": "window_mean"})
    (root / "channels.json").write_text(json.dumps(channels))
    for path in sorted((root / "canvas").glob("*.nc")):
        status = json.loads((root / "status" / f"{path.stem}.json").read_text())
        n = len(status["samples"])
        with h5py.File(path, "a") as f:
            size = f["elev"].shape[0]
            # (frames, side, side) where the chains cut per frame, else static
            f.create_dataset("rh2", data=np.full((n, size, size), 35.0, np.float32))
            f.create_dataset("wfpi", data=np.full((n, size, size), 0.4, np.float32))
            f.create_dataset("cc", data=np.full((size, size), 0.5, np.float32))
            f.create_dataset("fbfm_nonburnable", data=np.zeros((size, size), np.float32))
            f.create_dataset("lc_water_barren", data=np.zeros((size, size), np.float32))
    return root


@pytest.fixture()
def chain_base(viz_tree, tmp_path):
    """A chain-mode baseline tree: one simulated chain, fire A at start 0."""
    from wildfire.simulator import eval as mtt_eval

    root = tmp_path / "chain-baseline"
    chain_dir = root / "fires" / FIRE / "chains" / f"{START:03d}"
    chain_dir.mkdir(parents=True)
    band = _band_grid()
    minutes = np.where(band >= 0, band * BAND_MIN, -1.0).astype(np.float32)
    np.savez_compressed(chain_dir / "arrival_datagrid.npz",
                        arrival=minutes[ROW0:ROW0 + WIN, COL0:COL0 + WIN],
                        lat0=40.0 + ROW0 * CELL_DEG,
                        lon0=-120.0 + COL0 * CELL_DEG, res_deg=CELL_DEG,
                        orientation="row0=south")
    pd.DataFrame([{
        "fire_id": FIRE, "chain_start": START, "chain_len": LEN,
        "sample_index": k, "step": START + k, "step_in_chain": k,
        "t_input": "2020-08-01 00:00:00", "t_label": "2020-08-01 12:00:00",
        "burn_minutes": BAND_MIN * (k + 1), "window_origin_row": ROW0,
        "window_origin_col": COL0,
    } for k in range(LEN)]).to_csv(root / "chain_sample_thresholds.csv",
                                   index=False)
    pd.DataFrame([{
        "fire_id": FIRE, "sample_index": k, "step": k,
        "t_input": "2020-08-01 00:00:00", "t_label": "2020-08-01 12:00:00",
        "window_origin_row": ROW0, "window_origin_col": COL0,
        "burn_minutes": BAND_MIN * (k + 1),
    } for k in range(LEN)]).to_csv(root / "sample_thresholds.csv", index=False)
    manifest = {
        "generated": "2026-11-16T00:00:00", "mode": "chains",
        "fires": {FIRE: {
            "status": "ok",
            "data": {"n_samples": LEN, "chain_len": LEN,
                     "union_rows": WIN, "union_cols": WIN},
            "chains": {str(START): {
                "status": "ok",
                "data": {"chain_len": LEN, "union_rows": WIN,
                         "union_cols": WIN},
                "arrival_datagrid": {
                    "path": f"E:\\out\\fires\\{FIRE}\\chains\\000\\"
                            "arrival_datagrid.npz"},
            }},
        }},
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return mtt_eval.read_baseline(root)


def test_forecast_masks_follow_the_tree_thresholds(chain_base, viz_tree):
    masks, length = vm._forecast_masks(chain_base, FIRE, START)
    cd = chain_ops.chain_data(chain_ops.Chain(FIRE, START, LEN), viz_tree,
                              viz_tree / "canvas")
    assert length == LEN == cd.chain.length
    assert masks.shape == cd.truth.shape == (LEN, WIN, WIN)
    assert np.array_equal(masks, cd.truth)


def test_render_fire_writes_chain_gif_and_png(chain_base, viz_tree, tmp_path):
    out = tmp_path / "viz"
    gif = out / f"{FIRE}_s{START:02d}.gif"
    assert vm.render_fire(chain_base, viz_tree, FIRE, out, name="Alpha") == [gif]
    assert gif.is_file()
    assert gif.with_suffix(".png").is_file()
    assert (out / "bundles" / f"{FIRE}_s{START:02d}.npz").is_file()
    with Image.open(gif) as im:
        assert im.n_frames == LEN + 1


def test_render_sequence_drops_repeated_first_frame(chain_base, viz_tree, tmp_path):
    out = tmp_path / "viz"
    assert vm.render_fire(chain_base, viz_tree, FIRE, out, single=True) == \
        [out / f"{FIRE}_all.gif"]
    # --single writes the combined animation only, plus the last chain's PNG
    assert not (out / f"{FIRE}_s{START:02d}.gif").exists()
    assert not (out / f"{FIRE}_s{START:02d}.png").exists()
    assert (out / f"{FIRE}_all.png").is_file()
    bundle = out / "bundles" / f"{FIRE}_s{START:02d}.npz"
    gif = bviz.render_sequence([bundle, bundle], tmp_path / "twice.gif")
    assert gif == tmp_path / "twice.gif" and gif.is_file()
    assert gif.with_suffix(".png").is_file()
    with Image.open(gif) as im:
        assert im.n_frames == 2 * (LEN + 1) - 1
