"""Tests for the forecast bundle/GIF renderer (wildfire.viz.bundles).

The fixture real root grows a fire in 18-row bands per 12-hour step, so a chain
arrival field whose minutes are ``band * 180`` must reproduce the chain's
running truth at every threshold the tree records (``180*(step+1)``). That is
the contract the visualizer shares with ``wildfire.simulator.eval``: a picture
that disagrees with the metrics is a bug in one of them.
"""

import json

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from PIL import Image

from wildfire.baseline import rollout as chain_ops
from wildfire.baseline.dataset import RealDataStore
from wildfire.runners import eval_mtt
from wildfire.simulator import eval as mtt_eval
from wildfire.viz import bundles as bviz
from wildfire.viz import forecast as fviz

WIN = 135
CANVAS = 260
CELL_DEG = 0.003
BAND_MIN = 180.0
FIRE = "V5_2020_2020_00001"
START, LEN = 0, 4
ROW0, COL0 = 10, 20          # fire's first sample window: the chain's frame
CHANNELS = ["perimeter", "elev", "fbfm_mode", "wn_u10", "wn_v10"]


def _band_grid(size=CANVAS):
    """The fixture canvas's growth: one 18-row band per step, five steps."""
    rows, cols = np.mgrid[0:size, 0:size]
    band = np.full((size, size), -1, dtype=np.int16)
    inside = (rows >= 60) & (rows < 150) & (cols >= 60) & (cols < 130)
    band[inside] = (rows[inside] - 60) // 18
    return band


@pytest.fixture()
def store(renderer_real_root):
    """The chain's own channels, raw (the evaluation never normalizes)."""
    return RealDataStore(renderer_real_root, channels=CHANNELS,
                         load_norm_stats=False)


@pytest.fixture()
def chain_base(tmp_path):
    """A chain-mode baseline tree: one simulated chain, fire A at start 0."""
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


def test_forecast_masks_follow_the_tree_thresholds(chain_base, store,
                                                   renderer_real_root):
    rollout = mtt_eval.build_rollout(store, chain_base, FIRE, start=START,
                                     length=LEN)
    cd = chain_ops.chain_data(chain_ops.Chain(FIRE, START, LEN),
                              renderer_real_root,
                              renderer_real_root / "canvas")
    assert rollout.n_steps == LEN == cd.chain.length
    pred = np.stack(rollout.pred)
    assert pred.shape == cd.truth.shape == (LEN, WIN, WIN)
    assert np.array_equal(pred, cd.truth)


def test_render_rollouts_writes_chain_gif_and_png(chain_base, store,
                                                  renderer_real_root,
                                                  tmp_path):
    rollout = mtt_eval.build_rollout(store, chain_base, FIRE, start=START,
                                     length=LEN)
    out = tmp_path / "viz"
    rendered = bviz.render_rollouts(renderer_real_root, [rollout], out)
    bundle = out / "bundles" / f"{FIRE}_s{START:02d}.npz"
    gif = out / f"{FIRE}_s{START:02d}.gif"
    assert rendered == {"dir": out, "bundles": [bundle], "gifs": [gif],
                        "animation": None}
    assert bundle.is_file()
    assert gif.is_file()
    assert gif.with_suffix(".png").is_file()
    assert fviz.model_label(fviz.load(bundle)) == "MTT"
    with Image.open(gif) as im:
        assert im.n_frames == LEN + 1


def test_frame_titles_name_the_forecast_source(chain_base, store,
                                              renderer_real_root, tmp_path):
    """Panel and acre row say who forecast: the bundle's label, not "Model"."""
    rollout = mtt_eval.build_rollout(store, chain_base, FIRE, start=START,
                                     length=LEN)
    bundle = bviz.render_rollouts(renderer_real_root, [rollout],
                                  tmp_path / "viz")["bundles"][0]
    f = fviz.load(bundle)
    fig = fviz.frame_figure(f, 1, fviz.crop(f), fviz.relief(f["elev"]))
    texts = [t.get_text() for t in fig.texts]
    plt.close(fig)
    assert "MTT forecast" in texts and "MTT" in texts
    assert not any("Model" in text for text in texts)


def test_render_sequence_drops_repeated_first_frame(chain_base, store,
                                                    renderer_real_root,
                                                    tmp_path):
    rollout = mtt_eval.build_rollout(store, chain_base, FIRE, start=START,
                                     length=LEN)
    out = tmp_path / "viz"
    rendered = bviz.render_rollouts(renderer_real_root, [rollout], out,
                                    single=True)
    # --single writes the combined animation only, plus the last chain's PNG
    assert rendered["gifs"] == []
    assert rendered["animation"] == out / f"{FIRE}_all.gif"
    assert not (out / f"{FIRE}_s{START:02d}.gif").exists()
    assert not (out / f"{FIRE}_s{START:02d}.png").exists()
    assert (out / f"{FIRE}_all.png").is_file()
    bundle = out / "bundles" / f"{FIRE}_s{START:02d}.npz"
    gif = bviz.render_sequence([bundle, bundle], tmp_path / "twice.gif")
    assert gif == tmp_path / "twice.gif" and gif.is_file()
    assert gif.with_suffix(".png").is_file()
    with Image.open(gif) as im:
        assert im.n_frames == 2 * (LEN + 1) - 1


def test_eval_mtt_vis_only_writes_the_folded_gif(chain_base,
                                                 renderer_real_root,
                                                 tmp_path):
    out = tmp_path / "eval"
    code = eval_mtt.main([
        "--baseline-dir", str(chain_base.root),
        "--real-data", str(renderer_real_root),
        "--output-dir", str(out),
        "--max-fires", "1", "--vis-only", "--single", "--all-chains",
    ])
    assert code == 0
    gif = out / "fires" / f"Alpha_{FIRE}" / f"{FIRE}_all.gif"
    assert gif.is_file()
    assert gif.with_suffix(".png").is_file()
    assert (out / "fires" / f"Alpha_{FIRE}" / "bundles" /
            f"{FIRE}_s{START:02d}.npz").is_file()


def test_eval_mtt_chain_start_keeps_one_chain(chain_base, renderer_real_root,
                                             tmp_path):
    out = tmp_path / "eval"
    code = eval_mtt.main([
        "--baseline-dir", str(chain_base.root),
        "--real-data", str(renderer_real_root),
        "--out", str(out),                       # the folded --out alias
        "--max-fires", "1", "--vis-only", "--chain-start", str(START),
    ])
    assert code == 0
    gif = out / "fires" / f"Alpha_{FIRE}" / f"{FIRE}_s{START:02d}.gif"
    assert gif.is_file() and gif.with_suffix(".png").is_file()
    assert not (out / "fires" / f"Alpha_{FIRE}" / f"{FIRE}_all.gif").exists()
