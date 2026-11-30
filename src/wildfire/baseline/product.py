"""Compare the surrogate's inferred per-step fire spread against a real
per-step fire product (NASA FEDS perimeters on VIIRS).

This module is a thin, pure-data layer the adapter runner
``wildfire.runners.compare_spread`` drives. The renderers live in
``wildfire.viz.compare``. It consumes a completed
``wildfire.runners.infer_real`` run (``results/rollout.npz`` + ``result.json`` + ``fire.json``
+ the georeferenced ``landscape_resampled.tif``) and a real-data folder, and
produces per-step / final IoU plus side-by-side spread and arrival visuals.

The model's raw per-step masks (``rollout.npz`` ``masks``) are used as the
honest prediction; the cleaned largest-component perimeter that
``wildfire.runners.infer_real`` derives for its CAL FIRE comparison is **not** used here.
Only the fire-spread portion of the real samples (per-step observed perimeter
channel 0 of ``X``, the ``y`` label, timestamps and window corners) is read; the
54 training-feature channels are ignored.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

# The repo's stray PROJ_LIB/PROJ_DATA (bundled Windows GDAL data) must be
# neutralized before any pyproj import, exactly as the farsite tools do.
for _proj_key in ("PROJ_LIB", "PROJ_DATA"):
    os.environ.pop(_proj_key, None)

import numpy as np
import pandas as pd

WIN = 135          # real-data per-step window edge (cells)
CELL_DEG = 0.003   # real-data cell size in degrees
CROP = 500         # surrogate crop edge (cells)
HALF = 250         # surrogate crop half-extent

# The real-data t_input/t_label are the fire's *local* wall-clock time (the
# dataset carries no timezone column), while the surrogate window and the
# dataset's ignition_date are UTC. We map a fire's centroid longitude to a
# nominal IANA US zone and convert local -> UTC via zoneinfo (handles DST).
# Band edges are approximate for the irregular US timezone boundaries.
_LON_TZ_BANDS = [
    (-85.0, "America/New_York"),
    (-102.5, "America/Chicago"),
    (-110.0, "America/Denver"),
    (-130.0, "America/Los_Angeles"),
    (-150.0, "America/Anchorage"),
]
# Pre-fire samples carry a small constant placeholder perimeter (15 cells in
# practice); real fire detections are far larger. This is the cutoff used to
# anchor the chain at the first sample that actually holds fire.
ARTIFACT_THRESHOLD = 20


def lon_to_tz(lon) -> str:
    """Nominal IANA US timezone for a centroid longitude (approximate bands)."""
    for edge, zone in _LON_TZ_BANDS:
        if lon >= edge:
            return zone
    return "Pacific/Honolulu"


def parse_local_utc(value, tz_name=None) -> datetime:
    """Parse a real-data timestamp (fire local wall time) into naive UTC.

    ``tz_name`` is an IANA zone (e.g. ``America/Los_Angeles``); when given the
    local time is shifted to UTC (handling DST). When ``None`` it is treated as
    UTC already.
    """
    dt = parse_utc(value)
    if tz_name:
        from zoneinfo import ZoneInfo

        dt = (dt.replace(tzinfo=ZoneInfo(tz_name))
                 .astimezone(timezone.utc).replace(tzinfo=None))
    return dt


class FireMatchError(ValueError):
    """Raised when a real-data fire cannot be matched unambiguously."""


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def parse_utc(value) -> datetime:
    """Parse a timestamp string/``datetime`` into naive UTC.

    Handles ``2025-01-07 00:00:00`` (real-data), ``2025-01-07T17:00Z``
    (result.json) and any ISO-8601 offset.
    """
    if isinstance(value, datetime):
        dt = value
    else:
        s = str(value).strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        if " " in s and "T" not in s:
            s = s.replace(" ", "T", 1)
        dt = datetime.fromisoformat(s)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def surrogate_crop_affine(land_transform, crs, lon, lat, cell_m):
    """Reproduce the 500x500 crop affine used by ``wildfire.runners.infer_real``.

    ``wildfire.runners.infer_real`` crops the landscape around the ignition pixel:
    ``crop_affine = land_transform * Affine.translation(cx - 250, cy - 250)``.
    """
    from rasterio.transform import Affine, rowcol
    from pyproj import Transformer

    trans = Transformer.from_crs(4326, crs, always_xy=True)
    x, y = trans.transform(lon, lat)
    cy, cx = rowcol(land_transform, x, y)
    return land_transform * Affine.translation(cx - HALF, cy - HALF)


def _fire_year(row) -> int:
    """Derive the year from a V5 fire id (``V5_<year>_<year>_<id>``)."""
    parts = str(row["fire_id"]).split("_")
    try:
        return int(parts[1]) if len(parts) > 1 else None
    except (ValueError, IndexError):
        return None


def _trailing_digits(value, n=6) -> str:
    """Return the last ``n`` digits of the digit-only string of ``value``."""
    digits = "".join(ch for ch in str(value) if ch.isdigit())
    return digits[-n:] if len(digits) >= n else digits


def _disambiguate(df, key, value):
    """Filter ``df`` (candidate real fires) by a disambiguator, return row or None."""
    if key == "inc":
        m = df[df["incident_number"].astype(str).map(_trailing_digits) ==
               _trailing_digits(value)]
    elif key == "state":
        m = df[df["state"].astype(str).str.upper() == str(value).strip().upper()]
    elif key == "county":
        m = df[df["county"].astype(str).str.upper() == str(value).strip().upper()]
    elif key == "fire_id":
        m = df[df["fire_id"].astype(str) == str(value)]
    elif key in ("lon", "lat"):
        if len(df) == 0:
            return None
        want = float(value)
        col = "centroid_lon" if key == "lon" else "centroid_lat"
        nearest = df.iloc[np.abs(df[col].astype(float) - want).argmin()]
        return nearest
    else:
        raise ValueError(f"unknown disambiguator {key!r}")
    if len(m) == 1:
        return m.iloc[0]
    return None


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def load_fire(fires_csv, name=None, year=None, disambiguator=None,
              fire_id=None, run_inc=None):
    """Select a real-data fire row from ``fires.csv``.

    ``name``+``year`` are matched case-insensitively (year derived from the V5
    fire id). ``fire_id`` short-circuits name matching. ``disambiguator`` is a
    ``(key, value)`` pair used only to break name+year ties; ``run_inc`` is the
    run's ``inc_num`` used as a default incident-number tiebreak.
    """
    df = pd.read_csv(fires_csv)
    if fire_id is not None:
        m = df[df["fire_id"].astype(str) == str(fire_id)]
        if len(m) != 1:
            raise FireMatchError(
                f"no single real fire with fire_id {fire_id!r} (found {len(m)})")
        return m.iloc[0]

    df = df.copy()
    df["_yr"] = df.apply(_fire_year, axis=1)
    m = df[df["_yr"] == int(year)]
    m = m[m["name"].astype(str).str.strip().str.upper() ==
          str(name).strip().upper()]
    if len(m) == 0:
        raise FireMatchError(f"no real fire {name!r} year {year}")
    if len(m) == 1:
        return m.iloc[0]

    # ambiguous: try an explicit disambiguator, then the run's incident number
    if disambiguator is not None:
        row = _disambiguate(m, *disambiguator)
        if row is not None:
            return row
    if run_inc is not None:
        row = _disambiguate(m, "inc", run_inc)
        if row is not None:
            return row
    cands = m[["fire_id", "incident_number", "state", "county"]].to_string(index=False)
    raise FireMatchError(
        f"ambiguous: multiple real fires {name!r} year {year}; pass "
        f"--fire-id/--inc/--state/--county\n{cands}")


def shift_window(a, src, dst, fill):
    """Move a ``(..., H, W)`` array between windows with corners ``src``/``dst``.

    Verbatim from ROLLOUT.md.
    """
    dr, dc = dst[0] - src[0], dst[1] - src[1]
    H, W = a.shape[-2:]
    out = np.full(a.shape, fill, dtype=a.dtype)
    r0, r1 = max(0, -dr), min(H, H - dr)
    c0, c1 = max(0, -dc), min(W, W - dc)
    if r0 < r1 and c0 < c1:
        out[..., r0:r1, c0:c1] = a[..., r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    return out


@dataclass
class Chain:
    """A real-data chain laid out in its start window.

    ``truths[0]`` is the *initial observed perimeter* (the small ignition fire)
    at ``truth_times[0]`` (the start sample's ``t_input``); ``truths[k]`` for
    ``k >= 1`` is the cumulative burned map at the ``k``-th label time. All
    times are naive UTC.
    """
    truths: np.ndarray       # (n, WIN, WIN) bool; frame 0 = initial perimeter
    scored: np.ndarray       # (n, WIN, WIN) bool; cells the real data can score
    truth_times: list        # (n,) naive UTC datetimes
    grid: dict               # lat0, lon0, row0, col0, cell for the start window
    start_perim: np.ndarray  # (WIN, WIN) bool; observed perimeter at the start step


def first_fire_step(samples_npz, threshold=ARTIFACT_THRESHOLD) -> int:
    """Index of the first sample holding real fire (observed perimeter count
    above the pre-fire placeholder artifact); 0 if none."""
    z = np.load(samples_npz)
    counts = (z["X"][:, :, :, 0] > 0.5).sum(axis=(1, 2))
    idx = np.flatnonzero(counts > threshold)
    return int(idx[0]) if idx.size else 0


def load_chain(fire_id, samples_csv, samples_npz, start_step, steps,
               tz_name=None) -> Chain:
    """Build a cumulative-burned chain in the start window.

    Follows ROLLOUT.md except that frame 0 is the *initial observed perimeter*
    at the start sample's ``t_input``, then each label is accumulated. When
    ``tz_name`` (IANA zone) is given, the real-data local timestamps are
    converted to UTC; otherwise they are assumed already UTC.
    """
    z = np.load(samples_npz)
    X, y = z["X"], z["y"]
    rows = pd.read_csv(samples_csv)
    rows = rows[rows["fire_id"].astype(str) == str(fire_id)]
    rows = rows.sort_values("step").reset_index(drop=True)
    origin = list(zip(rows["row0"].astype(int), rows["col0"].astype(int)))
    if start_step >= len(X):
        raise ValueError(f"start_step {start_step} beyond {len(X)} samples")
    L = min(int(steps), len(X) - start_step)
    if L <= 0:
        raise ValueError("chain length <= 0")

    frame = origin[start_step]
    start_perim = X[start_step, :, :, 0] > 0.5
    # frame 0 = the initial observed fire (the small ignition perimeter)
    truths = [start_perim.copy()]
    scored = [np.ones((WIN, WIN), dtype=bool)]
    truth_times = [parse_local_utc(rows.iloc[start_step]["t_input"], tz_name)]
    burned = start_perim.copy()
    for k in range(L):
        j = start_step + k
        label = shift_window(y[j] > 0, origin[j], frame, False)
        inside = shift_window(np.ones(label.shape, bool), origin[j], frame, False)
        burned = burned | label
        truths.append(burned.copy())
        scored.append(inside | burned)
        truth_times.append(parse_local_utc(rows.iloc[j]["t_label"], tz_name))
    grid = {
        "lat0": float(rows.iloc[start_step]["lat0"]),
        "lon0": float(rows.iloc[start_step]["lon0"]),
        "row0": int(rows.iloc[start_step]["row0"]),
        "col0": int(rows.iloc[start_step]["col0"]),
        "cell": CELL_DEG,
    }
    return Chain(np.stack(truths), np.stack(scored), truth_times, grid,
                 start_perim)


def surrogate_extent_times(start, end, times_norm) -> list:
    """Real (UTC) time each surrogate mask represents.

    Matches the ``render`` convention: the fire extent produced at loop time
    ``times[i]`` corresponds to ``times[i] + dt``, i.e. real time
    ``start + (extent_norm/max_t) * (end - start)``.
    """
    times_norm = np.asarray(times_norm, dtype=float)
    if times_norm.size < 2:
        raise ValueError("times_norm must have >= 2 entries")
    dt = times_norm[1] - times_norm[0]
    max_t = times_norm[-1] + dt
    extent_norm = times_norm + dt
    total = (end - start).total_seconds()
    return [start + timedelta(seconds=(v / max_t) * total) for v in extent_norm]


def align_truth_to_surrogate(truth_times, surr_times, favor_ahead=True) -> list:
    """Align each real-data step to a surrogate step by nearest real time.

    Monotonic (no lookahead): for each truth time, only surrogate steps at or
    after the previously-selected index are considered. On an exact tie between
    an earlier and a later surrogate step, the **later** one is chosen when
    ``favor_ahead`` (the model slightly ahead), else the earlier one.
    """
    idxs = []
    prev = 0
    n = len(surr_times)
    for tt in truth_times:
        best, best_dt = prev, None
        for i in range(prev, n):
            d = abs((surr_times[i] - tt).total_seconds())
            if best_dt is None or d < best_dt or (favor_ahead and d == best_dt):
                best, best_dt = i, d
        idxs.append(best)
        prev = best
    return idxs


def _surrogate_px(crop_affine, landscape_crs, grid):
    """(row_i, col_i, coverage) of each chain-window cell in the surrogate crop."""
    from pyproj import Transformer

    lon0, lat0, cell = grid["lon0"], grid["lat0"], grid["cell"]
    rr, cc = np.meshgrid(np.arange(WIN, dtype=float),
                         np.arange(WIN, dtype=float), indexing="ij")
    lat = lat0 + (rr + 0.5) * cell
    lon = lon0 + (cc + 0.5) * cell
    trans = Transformer.from_crs(4326, landscape_crs, always_xy=True)
    x, y = trans.transform(lon, lat)
    inv = ~crop_affine
    col_s = inv.a * x + inv.b * y + inv.c
    row_s = inv.d * x + inv.e * y + inv.f
    row_i = np.rint(row_s).astype(int)
    col_i = np.rint(col_s).astype(int)
    coverage = ((row_i >= 0) & (row_i < CROP) &
                (col_i >= 0) & (col_i < CROP))
    return row_i, col_i, coverage


def sample_surrogate_on_grid(mask, crop_affine, landscape_crs, grid):
    """Nearest-neighbour resample a 500x500 surrogate band onto the chain grid.

    Returns a ``(WIN, WIN) float32`` array in the chain window orientation
    (row 0 = south), 0 where the surrogate crop does not cover the cell.
    """
    row_i, col_i, cov = _surrogate_px(crop_affine, landscape_crs, grid)
    out = np.zeros((WIN, WIN), dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32)
    out[cov] = mask[row_i[cov], col_i[cov]]
    return out


def surrogate_crop_coverage(crop_affine, landscape_crs, grid):
    """Bool ``(WIN, WIN)``: cells the surrogate crop actually covers."""
    return _surrogate_px(crop_affine, landscape_crs, grid)[2]


def resample_perimeter_to_crop(perim, grid, crop_affine, landscape_crs,
                               crop_size=CROP):
    """Place a real-data perimeter (on ``grid``) onto the 500x500 model crop.

    ``perim`` is a ``(135, 135) bool`` array (row 0 = south) on the real-data
    window described by ``grid`` (``lat0``/``lon0``/``cell``). Each crop pixel
    centre is mapped to lon/lat and then to the window cell, nearest-neighbour,
    so the seed land exactly on the crop's georeference.
    """
    from pyproj import Transformer

    rr, cc = np.meshgrid(np.arange(crop_size, dtype=float),
                         np.arange(crop_size, dtype=float), indexing="ij")
    cx = ((cc + 0.5) * crop_affine.a + (rr + 0.5) * crop_affine.b + crop_affine.c)
    cy = ((cc + 0.5) * crop_affine.d + (rr + 0.5) * crop_affine.e + crop_affine.f)
    trans = Transformer.from_crs(landscape_crs, 4326, always_xy=True)
    lon, lat = trans.transform(cx, cy)
    cell = grid["cell"]
    ri = np.rint((lat - grid["lat0"]) / cell - 0.5).astype(int)
    ci = np.rint((lon - grid["lon0"]) / cell - 0.5).astype(int)
    H, W = perim.shape
    inside = (ri >= 0) & (ri < H) & (ci >= 0) & (ci < W)
    out = np.zeros((crop_size, crop_size), dtype=bool)
    out[inside] = perim[ri[inside], ci[inside]]
    return out

