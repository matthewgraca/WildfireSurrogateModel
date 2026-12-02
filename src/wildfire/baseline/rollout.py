"""How the 12-hour samples of one fire are lined up into a six-day chain.

A chain starts at one sample of a fire and runs up to 12 steps of 12 hours. Every step is cut from the fire's
canvas at the SAME window, the window of the starting sample, so the forecast, the inputs and the ground truth
of all 12 steps sit on one fixed 135 x 135 grid (row 0 is the south edge, cells are 300 m).

What each step holds. A forecast is made at the start, so no step may read anything that was only known later:
    perimeter     the observed perimeter at step 1, zero afterwards: write your model's previous forecast there
                  (save_bundle stores it that way: step k holds the forecast after step k - 1)
    fire power    frp, n_detections and new_fire_pixels are satellite observations: real at step 1, zero afterwards
    weather       each step's own 12-hour weather up to +48 h, the reach of an HRRR forecast. Every later step
                  reads the weather of the last forecast step (36 to 48 h), frozen. For RRFS operations pass
                  hold_weather_after_h=84: RRFS forecasts reach 84 hours, so the weather is frozen from the
                  72 to 84 h step instead. None gives every step its own weather. Sunlight is frozen with the
                  weather because it comes from HRRR's radiation.
    wfpi, vhi     the maps at the forecast start, at every step. In the dataset each step carries the fire
                  potential forecast issued the day before THAT step and the newest vegetation health week,
                  both later than the start.
                  Two choices for wfpi. One: repeat the first day's map for all six days, which is what
                  this code does. Two: give each later day the forecast for that day that was available at
                  the start (USGS issues wfpi seven days ahead). The dataset does not hold those maps, so
                  they would have to be added.
                  Like training on HRRR analysis hours instead of HRRR forecasts, repeating the first day
                  is a choice made for convenience: it is what the dataset holds. At inference time both
                  can be lined up properly: the weather from the HRRR or RRFS forecast issued at the start,
                  and wfpi from the USGS forecast issued at the start for each of the six days.
    the rest      terrain, fuels, canopy, land cover and the Sentinel-2 indices do not change; day of year,
                  hour and hours since the fire's start are the clock and are each step's own
    ground truth  everything observed burned by the end of the step: the start perimeter joined with every
                  label so far (land does not unburn)

Files read (pass the two folders to chain_data):
    <root>/channels.json and <root>/status/<fire_id>.json   the channel names and the sample rows
    <canvas_root>/<fire_id>.nc                               the fire's canvas
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

SIDE = 135
STEPS = 12
FIRE_POWER = ("frp", "n_detections", "new_fire_pixels")
WEATHER = ("u10", "v10", "ws10", "gust", "wind_steadiness", "wn_u10", "wn_v10", "wn_ws10",
           "t2m", "sh2", "rh2", "t2m_trend", "rh2_trend", "precip_12h", "solar_slope_12h", "solar_flat_12h")
HELD_AT_START = ("wfpi", "vhi")


@dataclass
class Chain:
    fire_id: str
    start: int
    length: int


@dataclass
class ChainData:
    chain: Chain
    names: tuple
    raw: np.ndarray
    truth: np.ndarray
    start: np.ndarray
    growth: list
    frame: tuple
    t_inputs: list
    t_labels: list
    lat: np.ndarray
    lon: np.ndarray


def sample_rows(fire_id: str, root) -> list[dict]:
    st = json.loads((Path(root) / "status" / f"{fire_id}.json").read_text())
    return sorted(st["samples"], key=lambda r: r["step"])


def channel_names(root) -> tuple:
    return tuple(c["name"] for c in json.loads((Path(root) / "channels.json").read_text()))


def evaluation_windows(n_samples: int, fire_id: str, stride: int = STEPS, min_steps: int = 4) -> list[Chain]:
    return [Chain(fire_id, s, min(STEPS, n_samples - s)) for s in range(0, n_samples, stride)
            if min(STEPS, n_samples - s) >= min_steps]


def cut_canvas(fire_id: str, lo: int, hi: int, frame: tuple, names: tuple, canvas_root):
    r0, c0 = int(frame[0]), int(frame[1])
    n = hi - lo
    with h5py.File(Path(canvas_root) / f"{fire_id}.nc", "r") as f:
        X = np.empty((n, SIDE, SIDE, len(names)), np.float32)
        for j, name in enumerate(names):
            v = f[name]
            X[..., j] = v[r0:r0 + SIDE, c0:c0 + SIDE][None] if v.ndim == 2 else v[lo:hi, r0:r0 + SIDE, c0:c0 + SIDE]
        y = f["perimeter"][lo + 1:hi + 1, r0:r0 + SIDE, c0:c0 + SIDE] > 0.5
        lat, lon = f["lat"][r0:r0 + SIDE], f["lon"][c0:c0 + SIDE]
    if y.shape[0] < n:
        y = np.concatenate([y, np.zeros((n - y.shape[0], SIDE, SIDE), bool)])
    return X, y, np.asarray(lat), np.asarray(lon)


def chain_data(chain: Chain, root, canvas_root, hold_weather_after_h=48) -> ChainData:
    rows = sample_rows(chain.fire_id, root)
    base = channel_names(root)
    s, L = chain.start, chain.length
    frame = (int(rows[s]["row0"]), int(rows[s]["col0"]))
    X, y, lat, lon = cut_canvas(chain.fire_id, s, s + L, frame, base, canvas_root)
    start = X[0, ..., base.index("perimeter")] > 0.5
    observed = [base.index(n) for n in ("perimeter",) + FIRE_POWER if n in base]
    weather = [base.index(n) for n in WEATHER if n in base]
    held = [base.index(n) for n in HELD_AT_START if n in base]
    last = L if hold_weather_after_h is None else max(int(hold_weather_after_h) // 12, 1)
    raws, truths, growth = [], [], []
    burned = start.copy()
    for k in range(L):
        x = np.ascontiguousarray(X[k].transpose(2, 0, 1))
        if k > 0:
            x[observed] = 0.0
            x[held] = raws[0][held]
        if k >= last:
            x[weather] = raws[last - 1][weather]
        growth.append(int((y[k] & ~burned).sum()))
        burned = burned | y[k]
        raws.append(x)
        truths.append(burned.copy())
    return ChainData(chain=chain, names=base, raw=np.stack(raws), truth=np.stack(truths), start=start,
                     growth=growth, frame=frame, t_inputs=[rows[s + k]["t_input"] for k in range(L)],
                     t_labels=[rows[s + k]["t_label"] for k in range(L)], lat=lat, lon=lon)


def save_bundle(path, cd: ChainData, forecast: np.ndarray, name: str,
                label: str) -> None:
    """Write one bundle; ``label`` is what the figures call the forecast source."""
    forecast = np.asarray(forecast, bool) | cd.start
    raw = cd.raw.copy()
    raw[1:, cd.names.index("perimeter")] = forecast[:-1]
    meta = dict(name=name, label=label, fire_id=cd.chain.fire_id, start=cd.chain.start, length=cd.chain.length,
                channels=list(cd.names), t_inputs=list(cd.t_inputs), t_labels=list(cd.t_labels))
    np.savez_compressed(path, raw=raw, truth=cd.truth, start=cd.start, forecast=forecast,
                        lat=cd.lat, lon=cd.lon, meta=json.dumps(meta))
