import json
import shutil
from datetime import datetime, timedelta

import h5py
import numpy as np
import pandas as pd
import pytest

from wildfire.surrogate.loader import WildfireDataLoader, TrialFileLoader, TrialCollection
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"

# --- real-data (v5 wildfires) fixture --------------------------------------
# A tiny synthetic root with the same layout as the real product: two fires, a
# per-sample window origin, growing perimeters, a pre-fire FEDS placeholder on
# one fire, a large window drift on the other, and the per-fire canvas the
# chains are cut from (the npz samples are derived from it, so the two agree).
WIN = 135
CELL_DEG = 0.003
CANVAS_SIZE = 260
REAL_CHANNELS = [
    ("perimeter", "feds_perimeter", "at_input"),
    ("frp", "viirs_frp", "at_input"),
    ("n_detections", "viirs_frp", "at_input"),
    ("new_fire_pixels", "viirs_frp", "at_input"),
    ("u10", "hrrr", "window_mean"),
    ("v10", "hrrr", "window_mean"),
    ("hours_since_start", "time", "at_input"),
    ("elev", "landfire", "static"),
    ("slope_mean", "landfire", "static"),
    ("fbfm_mode", "landfire", "static"),
    ("wn_u10", "windninja", "window_mean"),
    ("wn_v10", "windninja", "window_mean"),
]
# (fire_id, name, state, county, [(row0, col0), ...])
REAL_FIRES = [
    ("V5_2020_2020_00001", "Alpha", "CA", "Test", [(10, 20), (11, 21), (12, 21), (12, 22)]),
    # third sample's window jumps 60 rows north: the chains still cut every
    # step from the start window, so its cells are real data at every step
    ("V5_2020_2020_00002", "Beta", "OR", "Test", [(10, 20), (10, 20), (70, 20)]),
]


def _arrival_grid(size=CANVAS_SIZE):
    """Fire-grid first-burn step: band of 18 rows per step, step 0 = seed."""
    rows, cols = np.mgrid[0:size, 0:size]
    arr = np.full((size, size), -1, dtype=np.int16)
    inside = (rows >= 60) & (rows < 60 + 90) & (cols >= 60) & (cols < 60 + 70)
    arr[inside] = ((rows[inside] - 60) // 18)
    return arr


def _window(arr, row0, col0, fill=-1):
    """Slice a fire-grid array into a 135x135 sample window."""
    out = np.full((WIN, WIN), fill, dtype=arr.dtype)
    r0, r1 = row0, row0 + WIN
    c0, c1 = col0, col0 + WIN
    src = arr[max(r0, 0):min(r1, arr.shape[0]), max(c0, 0):min(c1, arr.shape[1])]
    out[:src.shape[0], :src.shape[1]] = src
    return out


@pytest.fixture(scope="session")
def real_root(tmp_path_factory):
    """A synthetic real-data root: tables, canvas, status and npz samples."""
    root = tmp_path_factory.mktemp("real_data")
    for sub in ("samples", "canvas", "status"):
        (root / sub).mkdir()
    arrival = _arrival_grid()
    lat = 40.0 + np.arange(CANVAS_SIZE) * CELL_DEG
    lon = -120.0 + np.arange(CANVAS_SIZE) * CELL_DEG

    with open(root / "channels.json", "w") as f:
        json.dump([{"index": i, "name": n, "product": p, "cadence": c}
                   for i, (n, p, c) in enumerate(REAL_CHANNELS)], f)
    stats = {n: {"mean": 0.0, "std": 1.0, "log": n in ("frp", "n_detections", "new_fire_pixels")}
             for n, _, _ in REAL_CHANNELS if n != "fbfm_mode"}
    (root / "norm_cache").mkdir()
    with open(root / "norm_cache" / "stats.json", "w") as f:
        json.dump(stats, f)

    rows = []
    for fire_id, name, state, county, origins in REAL_FIRES:
        n = len(origins)
        is_a = fire_id.endswith("00001")
        # Canvas: frames 0..n of the fire's perimeter plus one field per channel.
        perimeter = np.stack(
            [((arrival >= 0) & (arrival <= j)).astype(np.float32)
             for j in range(n + 1)])
        if is_a:
            # FEDS pre-fire placeholder: 5 cells, not the real ignition
            perimeter[0] = 0.0
            perimeter[0, 61, 61:66] = 1.0
        steps = np.arange(n, dtype=np.float32)
        canvas = {"lat": lat, "lon": lon, "perimeter": perimeter}
        for ch, values in (("frp", 3.0), ("n_detections", 2.0),
                           ("new_fire_pixels", 1.0), ("v10", -2.0),
                           ("u10", 4.0 + steps), ("hours_since_start", 12.0 * steps),
                           ("wn_u10", 5.0 + steps), ("wn_v10", -1.0 - steps)):
            canvas[ch] = np.full((n, CANVAS_SIZE, CANVAS_SIZE),
                                 np.broadcast_to(np.asarray(values, np.float32),
                                                 (n,))[:, None, None],
                                 dtype=np.float32)
        for ch, values in (("elev", 110.0 if is_a else 100.0),
                           ("slope_mean", 6.0 if is_a else 5.0),
                           ("fbfm_mode", 3.0)):
            canvas[ch] = np.full((CANVAS_SIZE, CANVAS_SIZE), values,
                                 dtype=np.float32)
        with h5py.File(root / "canvas" / f"{fire_id}.nc", "w") as f:
            for ch, values in canvas.items():
                f.create_dataset(ch, data=values)

        X = np.zeros((n, WIN, WIN, len(REAL_CHANNELS)), dtype=np.float32)
        y = np.zeros((n, WIN, WIN), dtype=np.uint8)
        for j, (row0, col0) in enumerate(origins):
            for c, (ch, _product, _cadence) in enumerate(REAL_CHANNELS):
                field = canvas[ch]
                X[j, :, :, c] = _window(field[j] if field.ndim == 3 else field,
                                        row0, col0)
            y[j] = (_window(canvas["perimeter"][j + 1], row0, col0) > 0.5)
        np.savez(root / "samples" / f"{fire_id}.npz", X=X, y=y)

        samples = []
        for j, (row0, col0) in enumerate(origins):
            t_in = datetime(2020, 8, 1) + timedelta(hours=12 * j)
            samples.append({
                "sample_index": len(rows) + j, "fire_id": fire_id, "step": j,
                "t_input": t_in.strftime("%Y-%m-%d %H:%M:%S"),
                "t_label": (t_in + timedelta(hours=12)).strftime("%Y-%m-%d %H:%M:%S"),
                "growth_px": 0 if j == 0 else 10, "category": "steady",
                "row0": row0, "col0": col0,
                "lat0": 40.0 + row0 * CELL_DEG, "lon0": -120.0 + col0 * CELL_DEG,
            })
        rows.extend(samples)
        (root / "status" / f"{fire_id}.json").write_text(
            json.dumps({"samples": samples}, indent=2))
    pd.DataFrame(rows).to_csv(root / "samples.csv", index=False)
    pd.DataFrame([
        {"fire_id": fid, "name": name, "state": state, "county": county,
         "n_samples": len(origins), "incident_number": f"2020-TEST-{i:06d}",
         "centroid_lat": 40.0, "centroid_lon": -120.0}
        for i, (fid, name, state, county, origins) in enumerate(REAL_FIRES)
    ]).to_csv(root / "fires.csv", index=False)
    with open(root / "split_frozen_test.json", "w") as f:
        json.dump({"train": [REAL_FIRES[0][0]], "val": [REAL_FIRES[1][0]],
                   "test": []}, f)
    return root


@pytest.fixture(scope="session")
def real_store(real_root):
    from wildfire.baseline.dataset import RealDataStore

    return RealDataStore(real_root, norm_stats=real_root / "norm_cache" / "stats.json")


@pytest.fixture()
def renderer_real_root(real_root, tmp_path):
    """A copy of the fixture real root with every channel the renderer draws.

    The forecast-GIF bundles are written from the raw canvas fields, so a root
    that only carries the model's channels cannot be rendered at all.
    """
    root = tmp_path / "real"
    shutil.copytree(real_root, root)
    channels = json.loads((root / "channels.json").read_text())
    first = len(channels)
    for k, name in enumerate(("rh2", "wfpi", "cc", "fbfm_nonburnable",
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


@pytest.fixture(scope="session")
def dataloader():
    trials = TrialCollection(
        TrialFileLoader(),
        trials_dir=str(FIXTURES / "mtt" / "trials"),
    )
    return WildfireDataLoader(
        trials,
        landscape_path=str(FIXTURES / "landscape" / "palisades.tif"),
        ignitions_dir=str(FIXTURES / "mtt" / "ignitions"),
    )
