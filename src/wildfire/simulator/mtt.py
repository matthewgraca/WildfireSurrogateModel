"""mtt_baseline - build Minimum Travel Time (MTT) baseline runs from the v5
wildfire product.

One MTT run per fire, seeded from the product's first observed perimeter
(polygon), forced by the fire-duration mean of the product's terrain-adjusted
10 m wind (two ESRI ASCII grids on the landscape grid), on a LANDFIRE
landscape aggregated from the native 30 m layers to 375 m (majority for
categorical bands, area mean for continuous bands, circular mean for aspect).

Burn time is compressed to 6 h per 24 h of wall clock, so a fire spanning
``n`` 12-hour samples gets ``MTT_SIM_TIME = 180*n`` minutes: sample ``k``'s
label is the arrival field at ``180*(k+1)`` minutes.

The baseline's headline protocol is ``six_day``: independent 12-sample windows.
:func:`build_chains` adds one MTT run per window - ignited by that window's
observed perimeter, forced by the mean wind of its own steps, on a landscape
cropped from the fire-level 375 m raster - and keeps the whole-fire run for
``full_life`` and the figures.

MTT itself is a Windows DLL driven by ``runmtt.exe``. This module always
assembles a run directory; it only executes the binary when a path is given
(``mtt_exe``). Everything the downstream comparison needs is written per fire:
``arrival_datagrid.npz`` holds the arrival field on the product's own 0.003 deg
grid (row 0 = south, -1 = unburned, NaN = outside the landscape), so comparing
against a sample window is a plain slice + threshold.

Georeferencing contract (verified against the product's own ``elev`` channel:
reproducing it from LFPS elevation needs this convention and area-average
resampling, RMSE 0.54 m; the corner convention gives 7.5 m):

* ``lat0``/``lon0`` in ``samples.csv`` are the **cell centres** of the sample
  window's south-west cell;
* cell ``(row r from south, col c from west)`` has centre
  ``(lat0 + r*0.003, lon0 + c*0.003)``;
* every raster written here is north-up, so the product's south-up arrays are
  flipped exactly at the raster boundary.

Maps are handled band-by-band; a 90 km fire's 30 m LFPS raster is never fully
resident.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# The inherited PROJ_LIB/PROJ_DATA is deliberately NOT touched here. A conda
# pyproj on Windows finds proj.db only through its env's activated PROJ_DATA;
# clearing it leaves PROJ without a database, so every coordinate comes back
# non-finite. `Projection` probes the inherited environment first and only
# falls back to pyproj's default data dir when the inherited one is unusable.

import numpy as np
import pandas as pd
import pyproj
from pyproj import Transformer, datadir as proj_datadir


def _proj_data_works() -> bool:
    """True when pyproj can project the CONUS anchor with the current PROJ data."""
    try:
        transformer = Transformer.from_crs(4326, 5070, always_xy=True)
    except Exception:  # noqa: BLE001 - probe
        return False
    for args in ((-118.85, 34.79), (34.79, -118.85)):
        try:
            x, y = transformer.transform(*args)
        except Exception:  # noqa: BLE001 - probe
            continue
        if math.isfinite(x) and math.isfinite(y):
            return True
    return False


_PROJ_TRIED: list[str] = []


def _resolve_proj_data() -> tuple[str, str | None]:
    """Pick a PROJ data dir that actually projects, before GDAL first use.

    The inherited ``PROJ_LIB``/``PROJ_DATA`` is tried first and usually wins: a
    conda pyproj on Windows finds ``proj.db`` only through its env's activated
    ``PROJ_DATA``, so clearing it makes every coordinate non-finite. If the
    inherited setup cannot project, fall back to pyproj's own default data dir
    and then to a ``proj.db`` under ``sys.prefix``. A successful fallback is
    exported as ``PROJ_DATA`` so GDAL/rasterio and the MTT child agree.
    """
    global _PROJ_TRIED
    _PROJ_TRIED = ["inherited"]
    if _proj_data_works():
        return "inherited", None

    def pyproj_default():
        for key in ("PROJ_LIB", "PROJ_DATA"):
            os.environ.pop(key, None)
        proj_datadir.set_data_dir(None)

    candidates = [("pyproj-default", pyproj_default)]
    for name, path in (
            ("sys.prefix/Library/share/proj",
             os.path.join(sys.prefix, "Library", "share", "proj")),
            ("sys.prefix/share/proj",
             os.path.join(sys.prefix, "share", "proj"))):
        if os.path.isfile(os.path.join(path, "proj.db")):
            candidates.append(
                (name, lambda p=path: proj_datadir.set_data_dir(p)))
    for name, prepare in candidates:
        _PROJ_TRIED.append(name)
        try:
            prepare()
        except Exception:  # noqa: BLE001 - probe the next candidate
            continue
        if _proj_data_works():
            return name, proj_datadir.get_data_dir()
    return "unresolved", None


_PROJ_SETUP, _PROJ_DATA_DIR = _resolve_proj_data()
if _PROJ_DATA_DIR:
    os.environ["PROJ_DATA"] = _PROJ_DATA_DIR
    os.environ.pop("PROJ_LIB", None)

import geopandas as gpd
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.features import rasterize, shapes as polygonize
from rasterio.transform import Affine, from_origin
from rasterio.warp import reproject
from rasterio.windows import Window
from scipy import ndimage
from shapely.geometry import MultiPolygon, Polygon, box, shape
from shapely.ops import unary_union

WIN = 135
CELL_DEG = 0.003
RES_M = 375.0
SRC_RES_M = 30
EPSG_LANDSCAPE = 5070
NODATA = -9999
UNBURNED = -1.0
MINUTES_PER_STEP = 180      # 12 h wall x 6 burn h / 24 h
BURN_HOURS_PER_DAY = 6
WALL_HOURS_PER_STEP = 12
NONBURNABLE = frozenset({91, 92, 93, 98, 99})   # FBFM40 NB1-NB3, NB8, NB9
WATER_FUEL_MODEL = 98                          # NB8, the ocean/void fill class
# Bump when the 30 m -> 375 m aggregation or the nodata fill changes meaning:
# cached landscapes are then rebuilt instead of silently reused.
LANDSCAPE_POLICY = 2
FUEL_MOISTURE_ROW = "0 6 7 8 60 90 16"
BAND_NAMES = ("elev", "slp_d", "asp", "fbfm40", "cc", "ch", "cbh", "cbd")
FOLIAR_MOISTURE = 110.0
SPOT_PROBABILITY = 0.10
SPOT_DELAY = 0
TRAVEL_PATH_INTERVAL = 500.0
NODE_SPREAD_LAT = 6
NODE_SPREAD_VERT = 4
PROCESSORS = 8

_CRS_CACHE: dict[int, CRS] = {}


def crs(epsg: int) -> CRS:
    """``rasterio.crs.CRS`` for an EPSG code, built after the PROJ data probe."""
    if epsg not in _CRS_CACHE:
        try:
            _CRS_CACHE[epsg] = CRS.from_epsg(epsg)
        except Exception as exc:  # noqa: BLE001 - surface one clear message
            raise MttBuildError(_proj_failure_message(
                f"cannot build EPSG:{epsg} with the current PROJ data")) from exc
    return _CRS_CACHE[epsg]


def _proj_failure_message(headline: str) -> str:
    return (
        f"{headline}: pyproj {pyproj.__version__}, PROJ "
        f"{pyproj.proj_version_str}, data dir {proj_datadir.get_data_dir()!r}, "
        f"PROJ_DATA={os.environ.get('PROJ_DATA')!r}, "
        f"PROJ_LIB={os.environ.get('PROJ_LIB')!r}, setup {_PROJ_SETUP!r} "
        f"(tried: {', '.join(_PROJ_TRIED)}). Check that proj.db exists in the "
        "data dir: python -c \"import pyproj; print(pyproj.datadir."
        "get_data_dir())\"")


class MttBuildError(RuntimeError):
    """A single fire could not be built; the batch continues."""


class LandscapeCoverageError(MttBuildError):
    """The LFPS raster does not cover the whole landscape grid."""


class Projection:
    """(lon, lat) <-> EPSG:5070 with a probe-resolved axis order.

    The PROJ data dir is resolved once at import (``_resolve_proj_data``). What
    remains here is the axis order: some Windows pyproj builds ignore
    ``always_xy=True``, so ``transform(lon, lat)`` is read as ``(lat, lon)``.
    The wrong order feeds a latitude below -90 into the geographic axis and PROJ
    returns a non-finite result, so the first ``(transformer, order)`` pair that
    projects the CONUS anchor finitely is the correct one. The reverse direction
    is validated by requiring a self-consistent round trip.
    ``farsite-docker/tools/proj_axes.py`` documents the same quirk; the probe is
    inlined so this package imports without that sibling checkout.
    """

    _LON, _LAT = -118.85, 34.79
    _TOL_M = 5.0

    def __init__(self):
        self.setup = _PROJ_SETUP
        resolved = self._probe_forward()
        if resolved is None:
            raise MttBuildError(_proj_failure_message(
                "cannot project a valid CONUS (lon, lat) to EPSG:5070"))
        self._forward, self._forward_swap = resolved

        px, py = self.transform(self._LON, self._LAT)
        self._reverse = None
        self._reverse_swap = False
        for always_xy in (True, False):
            try:
                transformer = Transformer.from_crs(EPSG_LANDSCAPE, 4326,
                                                   always_xy=always_xy)
                ra, rb = transformer.transform(px, py)
            except Exception:  # noqa: BLE001 - probe, try the next candidate
                continue
            for swap, (lon, lat) in ((False, (ra, rb)), (True, (rb, ra))):
                x2, y2 = self.transform(lon, lat)
                if (math.isfinite(x2) and math.isfinite(y2)
                        and abs(x2 - px) < self._TOL_M
                        and abs(y2 - py) < self._TOL_M):
                    self._reverse, self._reverse_swap = transformer, swap
                    break
            if self._reverse is not None:
                break
        if self._reverse is None:
            raise MttBuildError(_proj_failure_message(
                "cannot resolve the EPSG:5070 -> WGS84 axis order"))

    def _probe_forward(self):
        for always_xy in (True, False):
            try:
                transformer = Transformer.from_crs(4326, EPSG_LANDSCAPE,
                                                   always_xy=always_xy)
            except Exception:  # noqa: BLE001 - probe, try the next candidate
                continue
            for swap, args in ((False, (self._LON, self._LAT)),
                               (True, (self._LAT, self._LON))):
                try:
                    x, y = transformer.transform(*args)
                except Exception:  # noqa: BLE001 - probe
                    continue
                if math.isfinite(x) and math.isfinite(y):
                    return transformer, swap
        return None

    def transform(self, lon: float, lat: float) -> tuple[float, float]:
        """(lon, lat) in WGS84 -> (x, y) in EPSG:5070.

        A valid coordinate cannot be unprojectable, so a non-finite result is
        a library glitch (pyproj 3.8.0 + PROJ 9.9.0 return inf intermittently
        for CONUS points): retry once on a freshly probed transformer and keep
        the count for the manifest instead of failing the fire.
        """
        args = (lon, lat) if not self._forward_swap else (lat, lon)
        x, y = self._forward.transform(*args)
        if math.isfinite(x) and math.isfinite(y):
            return float(x), float(y)
        global _PROJECTION_RETRIES
        _PROJECTION_RETRIES += 1
        print(f"warning: EPSG:5070 projection of ({lon:.6f}, {lat:.6f}) came "
              f"back ({x}, {y}); retrying with a fresh transformer "
              f"(pyproj {pyproj.__version__}, PROJ {pyproj.proj_version_str})",
              file=sys.stderr)
        rebuilt = self._probe_forward()
        if rebuilt is not None:
            self._forward, self._forward_swap = rebuilt
            args = (lon, lat) if not self._forward_swap else (lat, lon)
        x, y = self._forward.transform(*args)
        return float(x), float(y)

    def to_lonlat(self, x: float, y: float) -> tuple[float, float]:
        """(x, y) in EPSG:5070 -> (lon, lat) in WGS84."""
        ra, rb = self._reverse.transform(x, y)
        lon, lat = (ra, rb) if not self._reverse_swap else (rb, ra)
        return float(lon), float(lat)


_PROJECTION: Projection | None = None
_PROJECTION_RETRIES = 0


def projection_retries() -> int:
    """Non-finite projections this process recovered from (see ``transform``)."""
    return _PROJECTION_RETRIES


def projection() -> Projection:
    """The probe-resolved WGS84 <-> EPSG:5070 transform (built once)."""
    global _PROJECTION
    if _PROJECTION is None:
        _PROJECTION = Projection()
    return _PROJECTION


# ---------------------------------------------------------------------------
# georeferencing
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Grid:
    """The fire's union window on the product's 0.003 deg grid.

    ``lat0``/``lon0`` are the centre of the union grid's south-west cell
    (row ``row0``, col ``col0`` of the product's per-fire grid).
    """

    row0: int
    col0: int
    rows: int
    cols: int
    lat0: float
    lon0: float
    res_deg: float = CELL_DEG

    @property
    def transform(self) -> Affine:
        return from_origin(self.lon0 - self.res_deg / 2,
                           self.lat0 + (self.rows - 0.5) * self.res_deg,
                           self.res_deg, self.res_deg)


@dataclass(frozen=True)
class LandscapeGrid:
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    cols: int
    rows: int
    res_m: float = RES_M

    @property
    def transform(self) -> Affine:
        return from_origin(self.xmin, self.ymax, self.res_m, self.res_m)

    @property
    def crs(self) -> CRS:
        return crs(EPSG_LANDSCAPE)


@dataclass(frozen=True)
class WindResult:
    speed: np.ndarray       # int32 (rows, cols), km/h @ 10 m, north-up
    direction: np.ndarray   # int32 (rows, cols), azimuth degrees, north-up
    mean_speed_kmh: float
    mean_dir_deg: float
    min_kmh: int
    max_kmh: int
    source: str


def json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def union_grid(rows: pd.DataFrame) -> Grid:
    """Union of every sample window of one fire, on the product's grid."""
    if len(rows) == 0:
        raise MttBuildError("fire has no samples")
    r0 = int(rows["row0"].min())
    c0 = int(rows["col0"].min())
    n_rows = int(rows["row0"].max()) - r0 + WIN
    n_cols = int(rows["col0"].max()) - c0 + WIN
    first = rows.iloc[0]
    lat0 = float(first["lat0"]) + (r0 - int(first["row0"])) * CELL_DEG
    lon0 = float(first["lon0"]) + (c0 - int(first["col0"])) * CELL_DEG
    if not (math.isfinite(lat0) and math.isfinite(lon0)):
        raise MttBuildError(
            f"non-finite grid origin lat0={lat0!r} lon0={lon0!r} from sample "
            f"{int(first['step'])}: samples.csv cannot georeference this fire")
    for row in rows.itertuples():
        la = float(row.lat0) + (r0 - int(row.row0)) * CELL_DEG
        lo = float(row.lon0) + (c0 - int(row.col0)) * CELL_DEG
        if abs(la - lat0) > 5e-5 or abs(lo - lon0) > 5e-5:
            raise MttBuildError(
                f"sample windows disagree on the fire grid: lat {la} vs {lat0}, "
                f"lon {lo} vs {lon0} (samples.csv stores 5 decimals)")
    return Grid(row0=r0, col0=c0, rows=n_rows, cols=n_cols, lat0=lat0, lon0=lon0)


def chain_frame(rows: pd.DataFrame, start: int) -> Grid:
    """One sample's 135x135 window as a stand-alone product-grid frame.

    A ``six_day`` chain is simulated from its start sample's window, so that
    window *is* the whole grid and every later sample is shifted into it.
    """
    row = rows.iloc[int(start)]
    return Grid(row0=int(row["row0"]), col0=int(row["col0"]),
                rows=WIN, cols=WIN,
                lat0=float(row["lat0"]), lon0=float(row["lon0"]))


def window_transform(row) -> Affine:
    """North-up transform of one sample's 135x135 window (cell-centre addressed)."""
    return from_origin(float(row["lon0"]) - CELL_DEG / 2,
                       float(row["lat0"]) + (WIN - 0.5) * CELL_DEG,
                       CELL_DEG, CELL_DEG)


def window_origin(grid: Grid, row) -> tuple[int, int]:
    """Top-left (south-up) offset of a sample window inside the union grid."""
    return int(row["row0"]) - grid.row0, int(row["col0"]) - grid.col0


def _densified_bbox(w: float, s: float, e: float, n: float,
                    k: int = 101) -> list[tuple[float, float]]:
    pts = []
    for i in range(k):
        f = i / (k - 1)
        pts.append((w + (e - w) * f, s))
        pts.append((w + (e - w) * f, n))
        pts.append((w, s + (n - s) * f))
        pts.append((e, s + (n - s) * f))
    return pts


def landscape_grid(grid: Grid, res_m: float = RES_M,
                   pad_cells: int = 1) -> LandscapeGrid:
    """375 m EPSG:5070 grid covering the union window plus ``pad_cells``."""
    t = grid.transform
    west = t.c - pad_cells * grid.res_deg
    north = t.f + pad_cells * grid.res_deg
    east = t.c + (grid.cols + pad_cells) * grid.res_deg
    south = t.f - (grid.rows + pad_cells) * grid.res_deg
    proj = projection()
    xs, ys = [], []
    for lon, lat in _densified_bbox(west, south, east, north):
        x, y = proj.transform(lon, lat)
        if not (math.isfinite(x) and math.isfinite(y)):
            raise MttBuildError(_proj_failure_message(
                f"EPSG:5070 projection of ({lon:.6f}, {lat:.6f}) is "
                f"({x}, {y}) for the grid origin lat0={grid.lat0!r} "
                f"lon0={grid.lon0!r}; a CONUS coordinate must never project to "
                "a non-finite value, and some PROJ builds do so intermittently"))
        xs.append(x)
        ys.append(y)
    xmin = math.floor(min(xs) / res_m) * res_m
    xmax = math.ceil(max(xs) / res_m) * res_m
    ymin = math.floor(min(ys) / res_m) * res_m
    ymax = math.ceil(max(ys) / res_m) * res_m
    cols = int(round((xmax - xmin) / res_m))
    rows = int(round((ymax - ymin) / res_m))
    if cols <= 0 or rows <= 0:
        raise MttBuildError(f"degenerate landscape grid {cols}x{rows}")
    return LandscapeGrid(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax,
                         cols=cols, rows=rows, res_m=res_m)


def bbox_4326(lg: LandscapeGrid, pad_deg: float = 0.01) -> str:
    """LFPS ``W S E N`` bbox of the landscape grid, padded in degrees."""
    lons, lats = [], []
    for x, y in _densified_bbox(lg.xmin, lg.ymin, lg.xmax, lg.ymax):
        lon, lat = projection().to_lonlat(x, y)
        lons.append(lon)
        lats.append(lat)
    w = float(min(lons)) - pad_deg
    s = float(min(lats)) - pad_deg
    e = float(max(lons)) + pad_deg
    n = float(max(lats)) + pad_deg
    return f"{w:.6f} {s:.6f} {e:.6f} {n:.6f}"


def lfps_version(fires_row, override: str | None = None) -> tuple[str, str]:
    """``(requested, used)`` LANDFIRE release year for one fire.

    ``override`` (a year) wins; otherwise the fire's ``landfire_fuels`` column
    (``"LF2016"`` -> ``"2016"``), falling back to 2024 when it is missing.
    """
    if override and str(override).lower() != "auto":
        return str(override), str(override)
    raw = str(fires_row.get("landfire_fuels") or "").strip()
    m = re.fullmatch(r"LF(\d{4})", raw)
    if not m:
        return "auto", "2024"
    return raw, m.group(1)


# ---------------------------------------------------------------------------
# LFPS landscape (30 m)
# ---------------------------------------------------------------------------
def fetch_landscape(fires_dir: Path, bbox: str, email: str, version: str,
                    farsite_repo: Path, tools_python: str | None = None,
                    max_wait: int = 900) -> Path:
    """Download the 8-band 30 m LFPS landscape; skip when already cached."""
    out = Path(fires_dir) / "landscape30"
    tif = out.with_suffix(".tif")
    if tif.exists():
        return tif
    if not email:
        raise MttBuildError(
            "an LFPS requester email is required to fetch a landscape "
            "(--email or $LANDFIRE_EMAIL)")
    argv = [tools_python or sys.executable, "tools/ingest_landscape.py",
            "--bbox", bbox, "--email", email,
            "--version", version, "--fuel-model", "fbfm40",
            "--resolution", str(SRC_RES_M),
            "--out", str(out), "--max-wait", str(max_wait)]
    proc = subprocess.run(argv, cwd=str(farsite_repo), capture_output=True,
                          text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        raise MttBuildError(
            f"ingest_landscape failed (rc={proc.returncode}): {' | '.join(tail)}")
    if not tif.exists():
        raise MttBuildError(f"ingest_landscape produced no {tif.name}")
    return tif


# ---------------------------------------------------------------------------
# 30 m -> 375 m aggregation
# ---------------------------------------------------------------------------
def _half_up(a: np.ndarray) -> np.ndarray:
    return np.floor(a + 0.5)


def _to_int(a: np.ndarray, nodata: int = NODATA) -> np.ndarray:
    fine = np.isfinite(a)
    out = np.full(a.shape, nodata, np.int32)
    out[fine] = _half_up(a[fine]).astype(np.int32)
    return out


def _reproject_band(src: np.ndarray, src_transform: Affine, src_crs: CRS,
                    lg: LandscapeGrid, resampling: Resampling,
                    src_nodata) -> np.ndarray:
    dst = np.full((lg.rows, lg.cols), np.nan, np.float32)
    reproject(src, dst, src_transform=src_transform, src_crs=src_crs,
              dst_transform=lg.transform, dst_crs=lg.crs,
              resampling=resampling, src_nodata=src_nodata,
              dst_nodata=np.nan)
    return dst


def _source_covers(src_bounds, src_res, lg: LandscapeGrid) -> bool:
    """True when the LFPS raster spans the landscape grid (within its snapping).

    Distinguishes "the product has no data here" (ocean: fillable) from "the
    download did not cover the AOI" (a real failure worth retrying with a
    larger bbox).
    """
    tol = 1.5 * max(src_res)
    return (src_bounds.left <= lg.xmin + tol and src_bounds.bottom <= lg.ymin + tol
            and src_bounds.right >= lg.xmax - tol
            and src_bounds.top >= lg.ymax - tol)


def aggregate_landscape(src30: Path, lg: LandscapeGrid, dst: Path,
                        mask_path: Path | None = None) -> dict[str, Any]:
    """Aggregate the LFPS 30 m stack onto the 375 m landscape grid.

    Categorical bands (fuel model) take the most abundant source category,
    continuous bands the area mean, aspect the circular mean. LFPS already
    emits LCP units (elev m, slope deg, cc %, ch/cbh m*10, cbd kg/m3*100), so
    no scaling is applied.

    LANDFIRE is a land product: over the ocean (and outside CONUS) every band
    is nodata. Cells whose sources are *all* nodata are filled as non-burnable
    water (fuel model 98, elevation 0, slope 0, aspect -1, canopy 0) instead of
    failing the fire, so a coastal fire's window stays complete and MTT treats
    the sea as a barrier. Fully-covered cells are untouched. A cell that is
    only partly ocean already gets the average/mode of its land pixels.

    Returns ``{"filled_cells", "filled_fraction", "partial_nodata_cells"}`` and
    writes ``mask_path`` (uint8, 1 = filled) when given.
    """
    with rasterio.open(src30) as src:
        descs = tuple(src.descriptions)
        if descs != BAND_NAMES:
            raise MttBuildError(
                f"unexpected LFPS band order {descs}; expected {BAND_NAMES}")
        if src.crs is None or src.crs.to_epsg() != EPSG_LANDSCAPE:
            raise MttBuildError(f"LFPS CRS {src.crs} is not EPSG:{EPSG_LANDSCAPE}")
        if not _source_covers(src.bounds, src.res, lg):
            raise LandscapeCoverageError(
                f"LFPS raster {tuple(round(v, 1) for v in src.bounds)} does not "
                f"cover the landscape grid")
        nodata = src.nodata if src.nodata is not None else NODATA
        out = np.full((8, lg.rows, lg.cols), NODATA, np.int32)
        for i in (1, 2, 4, 5, 6, 7, 8):
            resampling = Resampling.mode if i == 4 else Resampling.average
            band = src.read(i).astype(np.float32)
            out[i - 1] = _to_int(
                _reproject_band(band, src.transform, src.crs, lg, resampling,
                                nodata))
        asp = src.read(3).astype(np.float32)
        # LANDFIRE encodes flat ground as -1, and nodata as -9999. Those must
        # stay distinct: a cell whose land is entirely flat is aspect -1, not
        # nodata, or the LCP would mark real ground unbunrable.
        has_land = asp != nodata
        directional = has_land & (asp >= 0)
        radians = np.radians(np.where(directional, asp, 0.0))
        sin_b = np.where(directional, np.sin(radians), np.nan).astype(np.float32)
        cos_b = np.where(directional, np.cos(radians), np.nan).astype(np.float32)
        sin375 = _reproject_band(sin_b, src.transform, src.crs, lg,
                                 Resampling.average, np.nan)
        cos375 = _reproject_band(cos_b, src.transform, src.crs, lg,
                                 Resampling.average, np.nan)
        land375 = _reproject_band(has_land.astype(np.float32), src.transform,
                                  src.crs, lg, Resampling.average, np.nan)
        mag = np.hypot(sin375, cos375)
        deg = np.degrees(np.arctan2(sin375, cos375)) % 360.0
        has_source = np.isfinite(land375) & (land375 > 0)
        keep = has_source & np.isfinite(mag) & (mag > 1e-6)
        rounded = _half_up(np.where(keep, deg, 0.0)).astype(np.int32) % 360
        # -1 = land with no direction (flat, or cancelling aspects);
        # -9999 = no LFPS source in this cell at all (ocean fill below).
        out[2] = np.where(keep, rounded, np.where(has_source, -1,
                                                  NODATA)).astype(np.int32)

    blank = (out == NODATA).all(axis=0)
    if blank.any():
        water = {0: 0, 1: 0, 2: -1, 3: WATER_FUEL_MODEL, 4: 0, 5: 0, 6: 0, 7: 0}
        for band, value in water.items():
            out[band][blank] = value
    partial = int(((out == NODATA).any(axis=0) & ~blank).sum())

    profile = {
        "driver": "GTiff", "height": lg.rows, "width": lg.cols, "count": 8,
        "dtype": "int32", "crs": lg.crs, "transform": lg.transform,
        "nodata": NODATA, "compress": "deflate",
    }
    with rasterio.open(dst, "w", **profile) as sink:
        sink.write(out)
        for i, name in enumerate(BAND_NAMES, 1):
            sink.set_band_description(i, name)
    if mask_path is not None:
        mask_profile = {
            "driver": "GTiff", "height": lg.rows, "width": lg.cols, "count": 1,
            "dtype": "uint8", "crs": lg.crs, "transform": lg.transform,
            "compress": "deflate",
        }
        with rasterio.open(mask_path, "w", **mask_profile) as sink:
            sink.write(blank.astype("uint8"), 1)
            sink.set_band_description(1, "filled_ocean")
    return {"filled_cells": int(blank.sum()),
            "filled_fraction": float(blank.mean()),
            "partial_nodata_cells": partial}


def crop_landscape(src: Path, lg: LandscapeGrid, dst: Path,
                   mask_src: Path | None = None,
                   mask_dst: Path | None = None) -> dict[str, Any]:
    """Crop the whole-fire 375 m landscape stack to a chain's grid.

    Both grids snap to the same global 375 m lattice and every chain window
    lies inside the fire's union window, so the chain landscape is an
    integer-offset subset of the fire-level raster. Re-aggregating per chain
    would re-read the whole 30 m LFPS raster band by band; this does not.

    Returns the same keys as :func:`aggregate_landscape`.
    """
    src = Path(src)
    with rasterio.open(src) as src_ds:
        descs = tuple(src_ds.descriptions)
        if descs != BAND_NAMES:
            raise MttBuildError(
                f"unexpected landscape band order {descs}; expected {BAND_NAMES}")
        if src_ds.crs is None or src_ds.crs.to_epsg() != EPSG_LANDSCAPE:
            raise MttBuildError(
                f"landscape CRS {src_ds.crs} is not EPSG:{EPSG_LANDSCAPE}")
        fx = (lg.xmin - src_ds.bounds.left) / lg.res_m
        fy = (src_ds.bounds.top - lg.ymax) / lg.res_m
        col0, row0 = int(round(fx)), int(round(fy))
        if abs(fx - col0) > 1e-6 or abs(fy - row0) > 1e-6:
            raise LandscapeCoverageError(
                f"chain landscape ({lg.xmin:.1f}, {lg.ymax:.1f}) is off the "
                f"{src.name} {lg.res_m:g} m lattice by ({fx:.6f}, {fy:.6f}) cells")
        if (col0 < 0 or row0 < 0 or col0 + lg.cols > src_ds.width
                or row0 + lg.rows > src_ds.height):
            raise LandscapeCoverageError(
                f"chain landscape {lg.cols}x{lg.rows} at cell ({row0}, {col0}) "
                f"falls outside {src.name} "
                f"({src_ds.height}x{src_ds.width})")
        window = Window(col0, row0, lg.cols, lg.rows)
        data = src_ds.read(window=window)

    profile = {
        "driver": "GTiff", "height": lg.rows, "width": lg.cols, "count": 8,
        "dtype": "int32", "crs": lg.crs, "transform": lg.transform,
        "nodata": NODATA, "compress": "deflate",
    }
    with rasterio.open(dst, "w", **profile) as sink:
        sink.write(data)
        for i, name in enumerate(BAND_NAMES, 1):
            sink.set_band_description(i, name)

    filled, fraction = 0, 0.0
    if mask_src is not None and mask_dst is not None:
        with rasterio.open(mask_src) as mask_ds:
            blank = mask_ds.read(1, window=window).astype("uint8")
        mask_profile = {
            "driver": "GTiff", "height": lg.rows, "width": lg.cols, "count": 1,
            "dtype": "uint8", "crs": lg.crs, "transform": lg.transform,
            "compress": "deflate",
        }
        with rasterio.open(mask_dst, "w", **mask_profile) as sink:
            sink.write(blank, 1)
            sink.set_band_description(1, "filled_ocean")
        filled = int(blank.sum())
        fraction = float(blank.mean())
    return {"filled_cells": filled, "filled_fraction": fraction,
            "partial_nodata_cells": int((data == NODATA).any(axis=0).sum())}


# ---------------------------------------------------------------------------
# ignition
# ---------------------------------------------------------------------------
def ignition_geometry(X0: np.ndarray, win_transform: Affine):
    """Observed first-frame perimeter (channel 0) as an EPSG:4326 polygon."""
    mask = np.flipud(X0[:, :, 0] > 0.5).astype("uint8")
    polys = [shape(geom) for geom, value in
             polygonize(mask, transform=win_transform, connectivity=4)
             if value == 1]
    if not polys:
        raise MttBuildError("empty_ignition: sample 0 has no burned cells")
    return unary_union(polys)


def polygonal(geom):
    """Keep only the polygonal parts of ``geom`` (None when there are none).

    Clipping a polygon against the landscape box can yield a GeometryCollection
    holding boundary lines; a shapefile is single-typed, so the lines must go.
    """
    if geom is None or geom.is_empty:
        return None
    parts: list[Polygon] = []
    if isinstance(geom, Polygon):
        parts = [geom]
    elif isinstance(geom, MultiPolygon):
        parts = list(geom.geoms)
    else:
        for part in getattr(geom, "geoms", []):
            if isinstance(part, Polygon):
                parts.append(part)
            elif isinstance(part, MultiPolygon):
                parts.extend(part.geoms)
    if not parts:
        return None
    merged = unary_union(parts)
    return None if merged.is_empty else merged


def reproject_geometry(geom, transform):
    """Apply ``(lon, lat) -> (x, y)`` to every vertex of a (multi)polygon.

    Vertex-wise on purpose: the probe-resolved transform is scalar, and the
    ignition has a few hundred vertices, so geopandas' array path (and its own
    axis-order assumptions) is not worth the coupling.
    """
    if isinstance(geom, Polygon):
        return Polygon([transform(x, y) for x, y in geom.exterior.coords],
                       [[transform(x, y) for x, y in ring.coords]
                        for ring in geom.interiors])
    if isinstance(geom, MultiPolygon):
        return MultiPolygon([reproject_geometry(part, transform)
                             for part in geom.geoms])
    raise MttBuildError(f"cannot reproject a {geom.geom_type} ignition")


def to_landscape_crs(geom, lg: LandscapeGrid):
    """Reproject to EPSG:5070 and clip to the landscape."""
    clipped = polygonal(reproject_geometry(geom, projection().transform).intersection(
        box(lg.xmin, lg.ymin, lg.xmax, lg.ymax)))
    if clipped is None:
        raise MttBuildError("ignition_outside_landscape")
    return clipped


def ignition_cells(geom, lg: LandscapeGrid) -> np.ndarray:
    """Boolean (rows, cols) mask of the landscape cells the ignition covers."""
    burned = rasterize([(geom, 1)], out_shape=(lg.rows, lg.cols),
                       transform=lg.transform, fill=0, dtype="uint8",
                       all_touched=False)
    return burned == 1


def burnable_cells(cells: np.ndarray, fuel: np.ndarray) -> int:
    return int((cells & ~np.isin(fuel, list(NONBURNABLE))
                & (fuel != NODATA)).sum())


def write_ignition_shp(base: Path, geom, target_crs: CRS | None = None) -> Path:
    """Write the ignition polygon shapefile (``ENTITY``/``VALUE`` fields).

    The ``.prj`` is rewritten as WKT1_GDAL: the MTT/FARSITE DLL's embedded GDAL
    rejects WKT2 (``GEOGCRS``/``ENSEMBLE``) with ``missing , or ]``, the same fix
    ``farsite-docker/tools/calfire_ignition.py`` applies to its ignition seed.
    """
    base = Path(base)
    target = target_crs if target_crs is not None else crs(EPSG_LANDSCAPE)
    gdf = gpd.GeoDataFrame({"ENTITY": [0], "VALUE": [0]}, geometry=[geom],
                           crs=target)
    shp = base.with_suffix(".shp")
    gdf.to_file(shp, driver="ESRI Shapefile")
    base.with_suffix(".prj").write_text(target.to_wkt(version="WKT1_GDAL"))
    return shp


# ---------------------------------------------------------------------------
# wind field
# ---------------------------------------------------------------------------
def _nearest_fill(a: np.ndarray, what: str) -> np.ndarray:
    missing = ~np.isfinite(a)
    if not missing.any():
        return a
    if missing.all():
        raise MttBuildError(f"{what} has no valid cells")
    idx = ndimage.distance_transform_edt(missing, return_distances=False,
                                         return_indices=True)
    filled = a.copy()
    filled[missing] = filled[tuple(idx[:, missing])]
    return filled


def _accumulate_window(sum_u: np.ndarray, sum_v: np.ndarray, count: np.ndarray,
                       Xk: np.ndarray, dr: int, dc: int,
                       ix_u: int, ix_v: int) -> None:
    """Add one sample window's wind into the grid, clipped to the frame.

    A chain frame is the *start* sample's window, so a later sample whose
    window drifted north/west gives negative offsets: the overlap is clipped
    instead of wrapping.
    """
    r0, c0 = max(0, dr), max(0, dc)
    r1 = min(sum_u.shape[0], dr + WIN)
    c1 = min(sum_u.shape[1], dc + WIN)
    if r0 >= r1 or c0 >= c1:
        return
    sum_u[r0:r1, c0:c1] += Xk[r0 - dr:r1 - dr, c0 - dc:c1 - dc, ix_u]
    sum_v[r0:r1, c0:c1] += Xk[r0 - dr:r1 - dr, c0 - dc:c1 - dc, ix_v]
    count[r0:r1, c0:c1] += 1


def wind_field(X: np.ndarray, rows: pd.DataFrame, grid: Grid,
               lg: LandscapeGrid, channel_index: dict[str, int]) -> WindResult:
    """Fire-duration mean wind on the landscape grid, in km/h @ 10 m."""
    ix_u, ix_v = channel_index["wn_u10"], channel_index["wn_v10"]
    source = "windninja"
    if not (np.isfinite(X[:, :, :, ix_u]).any()
            and np.isfinite(X[:, :, :, ix_v]).any()):
        ix_u, ix_v = channel_index["u10"], channel_index["v10"]
        source = "hrrr"

    u = np.zeros((grid.rows, grid.cols), np.float64)
    v = np.zeros_like(u)
    count = np.zeros((grid.rows, grid.cols), np.int32)
    for k in range(len(rows)):
        dr, dc = window_origin(grid, rows.iloc[k])
        _accumulate_window(u, v, count, X[k], dr, dc, ix_u, ix_v)
    u = np.where(count > 0, u / np.maximum(count, 1), np.nan)
    v = np.where(count > 0, v / np.maximum(count, 1), np.nan)

    u = _nearest_fill(u, "wind u")
    v = _nearest_fill(v, "wind v")
    u375 = _nearest_fill(
        _reproject_band(np.flipud(u).astype(np.float32), grid.transform,
                        crs(4326), lg, Resampling.average, np.nan), "wind u")
    v375 = _nearest_fill(
        _reproject_band(np.flipud(v).astype(np.float32), grid.transform,
                        crs(4326), lg, Resampling.average, np.nan), "wind v")

    speed = np.hypot(u375, v375) * 3.6
    direction = np.degrees(np.arctan2(-u375, -v375)) % 360.0
    speed_int = _half_up(speed).astype(np.int32)
    # A cell whose mean wind rounds to 0 would act as a de-facto barrier in MTT.
    speed_int = np.where((speed > 0) & (speed_int == 0), 1, speed_int)
    dir_int = _half_up(direction).astype(np.int32) % 360
    mean_speed = float(np.hypot(u375.mean(), v375.mean()) * 3.6)
    mean_dir = float(np.degrees(np.arctan2(-u375.mean(), -v375.mean())) % 360.0)
    return WindResult(speed=speed_int, direction=dir_int,
                      mean_speed_kmh=mean_speed, mean_dir_deg=mean_dir,
                      min_kmh=int(speed_int.min()), max_kmh=int(speed_int.max()),
                      source=source)


def write_wind_asc(path: Path, arr: np.ndarray, lg: LandscapeGrid) -> Path:
    """Write an ESRI ASCII grid the FlamMap core readers accept.

    The readers tokenize on TABS and need CRLF plus ``%.2f`` cells; a
    space-separated/LF grid fails at grid creation.
    """
    path = Path(path)
    with open(path, "w", newline="") as f:
        f.write(f"ncols\t{lg.cols}\r\n")
        f.write(f"nrows\t{lg.rows}\r\n")
        f.write(f"xllcorner\t{lg.xmin:.6f}\r\n")
        f.write(f"yllcorner\t{lg.ymin:.6f}\r\n")
        f.write(f"cellsize\t{lg.res_m:.6f}\r\n")
        f.write(f"NODATA_value\t{float(NODATA):.6f}\r\n")
        for row in arr:
            f.write("\t".join(f"{float(value):.2f}" for value in row) + "\t\r\n")
    path.with_suffix(".prj").write_text(lg.crs.to_wkt(version="WKT1_GDAL"))
    return path


# ---------------------------------------------------------------------------
# MTT inputs / command / execution
# ---------------------------------------------------------------------------
def mtt_inputs_text(*, sim_minutes: int, wind_speed: int, wind_dir: int,
                    speed_asc: Path, dir_asc: Path, seed: int,
                    res_m: float = RES_M, processors: int = PROCESSORS) -> str:
    lines = [
        "ShortTerm-Inputs-File-Version-1",
        "",
        "FUEL_MOISTURES_DATA: 1",
        FUEL_MOISTURE_ROW,
        "",
        f"WIND_SPEED: {wind_speed}",
        f"WIND_DIRECTION: {wind_dir}",
        "WIND_SPEED_UNITS: 1",
        f"GRIDDED_WIND_SPEED_FILE: {Path(speed_asc).resolve()}",
        f"GRIDDED_WINDS_DIRECTION_FILE: {Path(dir_asc).resolve()}",
        "GRIDDED_WINDS_GENERATE: No",
        f"FOLIAR_MOISTURE_CONTENT: {FOLIAR_MOISTURE:.1f}",
        "CROWN_FIRE_METHOD: Finney",
        f"NUMBER_PROCESSORS: {processors}",
        f"SPOTTING_SEED: {seed}",
        "",
        f"MTT_RESOLUTION: {res_m:.1f}",
        f"MTT_SIM_TIME: {sim_minutes}",
        f"MTT_TRAVEL_PATH_INTERVAL: {TRAVEL_PATH_INTERVAL:.1f}",
        f"MTT_SPOT_PROBABILITY: {SPOT_PROBABILITY:.2f}",
        f"MTT_SPOT_DELAY: {SPOT_DELAY}",
        "MTT_FILL_BARRIERS: 0",
        f"NodeSpreadNumLat: {NODE_SPREAD_LAT}",
        f"NodeSpreadNumVert: {NODE_SPREAD_VERT}",
    ]
    return "\r\n".join(lines) + "\r\n"


def write_inputs(path: Path, **kwargs) -> Path:
    path = Path(path)
    path.write_text(mtt_inputs_text(**kwargs), newline="")
    return path


def write_cmd(path: Path, lcp: Path, inputs: Path, ignition: Path,
              out_base: Path) -> Path:
    line = " ".join([str(Path(lcp).resolve()), str(Path(inputs).resolve()),
                     str(Path(ignition).resolve()), "0",
                     str(Path(out_base).resolve()), "2"])
    path = Path(path)
    path.write_text(line + "\r\n", newline="")
    return path


def mtt_env(bin_dir: Path) -> dict[str, str]:
    """SetEnv.bat's contract, as an environment for the MTT subprocess."""
    bin_dir = Path(bin_dir)
    env = os.environ.copy()
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    env["GDAL_DATA"] = str(bin_dir / "share" / "gdal-data")
    env["PROJ_LIB"] = str(bin_dir / "share" / "proj")
    env["WINDNINJA_DATA"] = str(bin_dir / "share" / "windninja-data")
    return env


def run_mtt(exe: Path, cmd: Path, cwd: Path, bin_dir: Path,
            log_path: Path) -> tuple[int, float]:
    """Run one MTT simulation; return ``(returncode, wall_seconds)``.

    The clock covers the ``runmtt`` subprocess only - no landscape ingest,
    aggregation, ignition or wind preparation.

    The return code is not the verdict: this app exits non-zero when it cannot
    write the optional FlamMap fire-behavior grids it tries by default (flame
    length, crown state, midflame wind, ...), which the MTT inputs file does not
    request, while still writing the MTT arrival grid. Callers decide success
    from the arrival grid; ``_run_verdict`` centralises that rule.
    """
    started = time.perf_counter()
    proc = subprocess.run([str(Path(exe)), str(Path(cmd))], cwd=str(cwd),
                          env=mtt_env(bin_dir), capture_output=True, text=True)
    seconds = time.perf_counter() - started
    log = (proc.stdout or "") + (proc.stderr or "")
    Path(log_path).write_text(log, newline="")
    return proc.returncode, seconds


_MISSING_OUTPUT_PREFIX = "Output data does not exist for "


def missing_outputs(log_path: Path) -> list[str]:
    """Raster names ``runmtt`` reported as not computed (optional themes)."""
    try:
        lines = Path(log_path).read_text(errors="replace").splitlines()
    except OSError:
        return []
    names = [line[len(_MISSING_OUTPUT_PREFIX):].strip().replace("\\", "/")
             .rsplit("/", 1)[-1]
             for line in lines if line.startswith(_MISSING_OUTPUT_PREFIX)]
    return list(dict.fromkeys(names))


def run_verdict(rc: int, arrival_exists: bool,
                burned_any: bool) -> tuple[str, str | None, str | None]:
    """``(status, error, note)`` for one ``runmtt`` invocation.

    The arrival grid with at least one burned cell is the success criterion.
    A non-zero exit on its own is only a failure when the grid is missing (or
    empty); when the grid exists it is recorded as a note instead, because the
    exit status reflects the optional fire-behavior outputs.
    """
    if not arrival_exists:
        if rc == 0:
            return "failed", "runmtt exited 0 but produced no arrival grid", None
        return ("failed",
                f"runmtt exited {rc} and produced no arrival grid; see the run log",
                None)
    if not burned_any:
        return "failed", "arrival grid has no burned cell", None
    if rc != 0:
        return ("ok", None,
                f"runmtt exited {rc} but wrote the arrival grid; the non-zero "
                "status is the optional FlamMap fire-behavior outputs it could "
                "not write")
    return "ok", None, None


# ---------------------------------------------------------------------------
# arrival field -> the product's grid
# ---------------------------------------------------------------------------
def arrival_to_datagrid(tif: Path, grid: Grid, lg: LandscapeGrid,
                        dst: Path) -> dict[str, Any]:
    """Resample the arrival raster onto the product grid and save it.

    ``arrival`` is float32 ``(union_rows, union_cols)`` minutes with row 0 =
    south, ``-1`` for not burned and ``NaN`` for cells outside the landscape.
    """
    with rasterio.open(tif) as src:
        band = src.read(1).astype(np.float32)
        src_transform = src.transform
        src_crs = src.crs
        src_nodata = src.nodata if src.nodata is not None else NODATA
    arrival = np.full((grid.rows, grid.cols), np.nan, np.float32)
    reproject(band, arrival, src_transform=src_transform, src_crs=src_crs,
              dst_transform=grid.transform, dst_crs=crs(4326),
              resampling=Resampling.nearest, src_nodata=src_nodata,
              dst_nodata=np.nan)
    covered = np.zeros((grid.rows, grid.cols), np.float32)
    reproject(np.ones((lg.rows, lg.cols), np.float32), covered,
              src_transform=lg.transform, src_crs=lg.crs,
              dst_transform=grid.transform, dst_crs=crs(4326),
              resampling=Resampling.nearest)
    arrival = np.where(covered > 0.5,
                       np.where(np.isfinite(arrival), arrival, UNBURNED),
                       np.nan).astype(np.float32)
    # A fire on the landscape's outer ring was truncated by the landscape
    # extent, not converged: count it on the source raster, before resampling.
    burned = band >= 0
    edge = int(burned[0, :].sum() + burned[-1, :].sum()
               + burned[1:-1, 0].sum() + burned[1:-1, -1].sum())
    np.savez_compressed(Path(dst), arrival=np.flipud(arrival),
                        lat0=grid.lat0, lon0=grid.lon0,
                        res_deg=grid.res_deg, orientation="row0=south")
    return {"path": str(dst), "unburned": UNBURNED, "outside": None,
            "edge_burn_cells": edge}


# ---------------------------------------------------------------------------
# per-fire orchestration
# ---------------------------------------------------------------------------
def load_fire(real_data: Path, fire_id: str) -> tuple[np.ndarray, np.ndarray,
                                                      pd.DataFrame]:
    npz = Path(real_data) / "samples" / f"{fire_id}.npz"
    if not npz.exists():
        raise MttBuildError(f"missing sample file {npz}")
    with np.load(npz) as z:
        X, y = z["X"], z["y"]
    samples = pd.read_csv(Path(real_data) / "samples.csv")
    samples = samples[samples["fire_id"].astype(str) == fire_id]
    samples = samples.sort_values("step").reset_index(drop=True)
    if len(samples) != len(X):
        raise MttBuildError(
            f"samples.csv has {len(samples)} rows for {fire_id}, npz has {len(X)}")
    return X, y, samples


def channel_index(real_data: Path) -> dict[str, int]:
    chans = json.loads((Path(real_data) / "channels.json").read_text())
    return {c["name"]: int(c["index"]) for c in chans}


def _fingerprint(*, fire_id: str, split: str, res_m: float, version: str,
                 grid: Grid, n_samples: int, sim_minutes: int,
                 seed: int, chain: dict[str, int] | None = None) -> dict[str, Any]:
    doc = {
        "resolution": float(res_m),
        "landscape_policy": LANDSCAPE_POLICY,
        "landfire_version": version,
        "fuel_model": "fbfm40",
        "split": split,
        "n_samples": int(n_samples),
        "union": {"row0": grid.row0, "col0": grid.col0, "rows": grid.rows,
                  "cols": grid.cols, "lat0": grid.lat0, "lon0": grid.lon0,
                  "res_deg": grid.res_deg},
        "mtt": {"sim_minutes": int(sim_minutes),
                "spot_probability": SPOT_PROBABILITY,
                "spotting_seed": int(seed),
                "foliar": FOLIAR_MOISTURE,
                "crown": "Finney",
                "fuel_moisture_row": FUEL_MOISTURE_ROW,
                "travel_interval": TRAVEL_PATH_INTERVAL,
                "lat": NODE_SPREAD_LAT, "vert": NODE_SPREAD_VERT,
                "processors": PROCESSORS},
        "fire_id": fire_id,
    }
    # Only chain cases carry it, so existing whole-fire build.json files stay
    # valid (their fingerprints have no "chain" key).
    if chain is not None:
        doc["chain"] = dict(chain)
    return doc


def _cached(fire_dir: Path, fingerprint: dict[str, Any]) -> dict[str, Any] | None:
    marker = Path(fire_dir) / "build.json"
    if not marker.exists():
        return None
    try:
        payload = json.loads(marker.read_text())
    except (OSError, ValueError):
        return None
    if payload.get("fingerprint") != fingerprint:
        return None
    entry = payload.get("entry") or {}
    if entry.get("status") == "failed":
        return None
    return entry


def _assemble_case(*, case_dir: Path, real_data: Path, fire_id: str,
                   split: str, X: np.ndarray, rows: pd.DataFrame, frame: Grid,
                   version: str, requested: str, landfire_bbox: str,
                   landscape: Callable[[LandscapeGrid, Path, Path],
                                       dict[str, Any]],
                   mtt_exe: Path | None, mtt_bin_dir: Path, seed: int,
                   chain: dict[str, int] | None = None,
                   force: bool = False, res_m: float = RES_M) -> dict[str, Any]:
    """Assemble (and optionally run) one MTT case: a fire or one chain.

    ``landscape(lg, dst, mask_dst)`` supplies the 375 m stack for ``frame``:
    the whole-fire case aggregates the LFPS raster, a chain case crops the
    fire-level one. Everything after the landscape is identical.
    """
    case_dir = Path(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)

    n_samples = len(rows)
    sim_minutes = MINUTES_PER_STEP * n_samples
    fingerprint = _fingerprint(fire_id=fire_id, split=split, res_m=res_m,
                               version=version, grid=frame, n_samples=n_samples,
                               sim_minutes=sim_minutes, seed=seed, chain=chain)
    if not force:
        cached = _cached(case_dir, fingerprint)
        if cached is not None:
            entry = dict(cached)
            entry["previous_status"] = entry.get("status")
            entry["status"] = "cached"
            return entry

    paths = {
        "landscape": case_dir / "landscape_375m.tif",
        "filled_mask": case_dir / "landscape_filled.tif",
        "ignition": case_dir / "ignition.shp",
        "speed_asc": case_dir / "wind_speed.asc",
        "dir_asc": case_dir / "wind_dir.asc",
        "inputs": case_dir / "mtt_inputs.txt",
        "cmd": case_dir / "mtt_cmd.txt",
        "out_base": case_dir / "mtt",
        "arrival": case_dir / "mtt_MTT_ArrivalTime.tif",
        "ignition_grid": case_dir / "mtt_MTT_Ignition.tif",
        "datagrid": case_dir / "arrival_datagrid.npz",
        "runlog": case_dir / "mtt_run.log",
    }

    lg = landscape_grid(frame, res_m)
    fill = landscape(lg, paths["landscape"], paths["filled_mask"])

    geom = to_landscape_crs(
        ignition_geometry(X[0], window_transform(rows.iloc[0])), lg)
    write_ignition_shp(paths["ignition"].with_suffix(""), geom)
    cells = ignition_cells(geom, lg)
    with rasterio.open(paths["landscape"]) as src:
        fuel = src.read(4)
    n_burnable = burnable_cells(cells, fuel)
    area_km2 = float(geom.area / 1e6)

    entry: dict[str, Any] = {
        "status": "assembled",
        "error": None,
        "data": {
            "n_samples": n_samples,
            "t_first": str(rows.iloc[0]["t_input"]),
            "t_last": str(rows.iloc[-1]["t_label"]),
            "wall_hours": WALL_HOURS_PER_STEP * n_samples,
            "sim_minutes": sim_minutes,
            "union_row0": frame.row0,
            "union_col0": frame.col0,
            "union_rows": frame.rows,
            "union_cols": frame.cols,
            "lat0": frame.lat0,
            "lon0": frame.lon0,
            "res_deg": frame.res_deg,
            "chain_start": int(chain["start"]) if chain is not None else None,
            "chain_len": int(chain["length"]) if chain is not None else None,
        },
        "landfire": {"version": version, "requested_version": requested,
                     "bbox": landfire_bbox, "source_res_m": SRC_RES_M},
        "landscape": {"path": str(paths["landscape"]), "crs": "EPSG:5070",
                      "res_m": lg.res_m, "rows": lg.rows, "cols": lg.cols,
                      "xmin": lg.xmin, "ymin": lg.ymin, "xmax": lg.xmax,
                      "ymax": lg.ymax,
                      "transform": list(lg.transform)[:6],
                      "filled_cells": fill["filled_cells"],
                      "filled_fraction": fill["filled_fraction"],
                      "filled_mask": str(paths["filled_mask"]),
                      "partial_nodata_cells": fill["partial_nodata_cells"]},
        "ignition": {"path": str(paths["ignition"]),
                     "cells_375m": int(cells.sum()),
                     "burnable_cells_375m": n_burnable,
                     "area_km2": area_km2},
        "wind": None,
        "run": {"inputs": str(paths["inputs"]), "cmd": str(paths["cmd"]),
                "out_base": str(paths["out_base"]),
                "arrival_tif": str(paths["arrival"]), "rc": None,
                "seconds": None, "missing_outputs": None, "note": None},
        "arrival_datagrid": None,
        "edge_burn_cells": None,
    }

    if n_burnable == 0:
        entry["status"] = "skipped_no_burnable_ignition"
        entry["error"] = (
            "the observed first-frame perimeter covers no burnable 375 m cell; "
            "MTT would abort with 'No fire on landscape'")
        _write_build(case_dir, fingerprint, entry)
        return entry

    wind = wind_field(X, rows, frame, lg, channel_index(real_data))
    write_wind_asc(paths["speed_asc"], wind.speed, lg)
    write_wind_asc(paths["dir_asc"], wind.direction, lg)
    entry["wind"] = {
        "speed_asc": str(paths["speed_asc"]), "dir_asc": str(paths["dir_asc"]),
        "source": wind.source,
        "mean_speed_kmh": wind.mean_speed_kmh,
        "mean_dir_deg": wind.mean_dir_deg,
        "min_kmh": wind.min_kmh, "max_kmh": wind.max_kmh,
    }
    write_inputs(paths["inputs"], sim_minutes=sim_minutes,
                 wind_speed=int(round(wind.mean_speed_kmh)),
                 wind_dir=int(round(wind.mean_dir_deg)) % 360,
                 speed_asc=paths["speed_asc"], dir_asc=paths["dir_asc"],
                 seed=seed, res_m=res_m)
    write_cmd(paths["cmd"], paths["landscape"], paths["inputs"],
              paths["ignition"], paths["out_base"])

    if mtt_exe is not None:
        # A stale grid from an earlier attempt must not be mistaken for this
        # attempt's output if the run dies before writing.
        for stale in (paths["arrival"], paths["ignition_grid"]):
            Path(stale).unlink(missing_ok=True)
        rc, seconds = run_mtt(mtt_exe, paths["cmd"], case_dir, mtt_bin_dir,
                              paths["runlog"])
        entry["run"]["rc"] = rc
        entry["run"]["seconds"] = round(seconds, 3)
        entry["run"]["missing_outputs"] = missing_outputs(paths["runlog"])
        burned_any = False
        if paths["arrival"].exists():
            with rasterio.open(paths["arrival"]) as src:
                burned_any = bool((src.read(1) >= 0).any())
        status, error, note = run_verdict(rc, paths["arrival"].exists(),
                                          burned_any)
        entry["status"] = status
        entry["error"] = error
        if note is not None:
            entry["run"]["note"] = note
        if status == "ok":
            info = arrival_to_datagrid(paths["arrival"], frame, lg,
                                       paths["datagrid"])
            entry["arrival_datagrid"] = {
                "path": info["path"], "unburned": UNBURNED,
                "outside": None}
            entry["edge_burn_cells"] = info["edge_burn_cells"]

    _write_build(case_dir, fingerprint, entry)
    return entry


def build_fire(*, real_data: Path, out_root: Path, fire_id: str, fires_row,
               split: str, email: str | None, landfire_version: str | None,
               farsite_repo: Path, tools_python: str,
               mtt_exe: Path | None, mtt_bin_dir: Path,
               force: bool = False, res_m: float = RES_M) -> dict[str, Any]:
    """Assemble (and optionally run) the whole-fire MTT baseline for one fire."""

    real_data = Path(real_data)
    fire_dir = Path(out_root) / "fires" / fire_id
    fire_dir.mkdir(parents=True, exist_ok=True)

    X, _y, samples = load_fire(real_data, fire_id)
    grid = union_grid(samples)
    lg = landscape_grid(grid, res_m)
    n_samples = len(samples)
    seed = zlib.crc32(fire_id.encode()) & 0x7FFFFFFF
    requested, version = lfps_version(fires_row, landfire_version)

    fingerprint = _fingerprint(fire_id=fire_id, split=split, res_m=res_m,
                               version=version, grid=grid, n_samples=n_samples,
                               sim_minutes=MINUTES_PER_STEP * n_samples,
                               seed=seed)
    if not force:
        cached = _cached(fire_dir, fingerprint)
        if cached is not None:
            entry = dict(cached)
            entry["previous_status"] = entry.get("status")
            entry["status"] = "cached"
            return entry

    # The fetch bbox is recorded in the entry, so coverage is settled here
    # (one retry with a wider LFPS AOI) rather than after the aggregation.
    bbox = bbox_4326(lg, 0.01)
    fetched = fetch_landscape(fire_dir, bbox, email or "", version,
                              farsite_repo, tools_python)
    with rasterio.open(fetched) as src:
        covers = _source_covers(src.bounds, src.res, lg)
    if not covers:
        for stale in (fire_dir / "landscape30.tif",
                      fire_dir / "landscape30.tif.aux.xml"):
            Path(stale).unlink(missing_ok=True)
        bbox = bbox_4326(lg, 0.03)
        fetched = fetch_landscape(fire_dir, bbox, email or "", version,
                                  farsite_repo, tools_python)

    return _assemble_case(
        case_dir=fire_dir, real_data=real_data, fire_id=fire_id, split=split,
        X=X, rows=samples, frame=grid, version=version, requested=requested,
        landfire_bbox=bbox,
        landscape=lambda lgd, dst, mask: aggregate_landscape(
            fetched, lgd, dst, mask_path=mask),
        mtt_exe=mtt_exe, mtt_bin_dir=Path(mtt_bin_dir), seed=seed,
        force=force, res_m=res_m)


def build_chains(*, real_data: Path, out_root: Path, fire_id: str, fires_row,
                 split: str, email: str | None, landfire_version: str | None,
                 farsite_repo: Path, tools_python: str,
                 mtt_exe: Path | None, mtt_bin_dir: Path,
                 windows: list[tuple[int, int]], force: bool = False,
                 res_m: float = RES_M) -> dict[str, Any]:
    """The whole-fire MTT run plus one run per ``six_day`` chain.

    The whole-fire run is kept (``full_life`` and the figures read it). Each
    chain is simulated on its start sample's window, ignited by that sample's
    observed perimeter, forced by the mean wind of its own steps, on a landscape
    cropped from the fire-level 375 m raster. A chain that cannot be built is
    recorded as failed and the remaining windows still run.
    """
    real_data = Path(real_data)
    out_root = Path(out_root)
    fire_dir = out_root / "fires" / fire_id
    entry = build_fire(real_data=real_data, out_root=out_root, fire_id=fire_id,
                       fires_row=fires_row, split=split, email=email,
                       landfire_version=landfire_version,
                       farsite_repo=farsite_repo, tools_python=tools_python,
                       mtt_exe=mtt_exe, mtt_bin_dir=mtt_bin_dir, force=force,
                       res_m=res_m)

    X, _y, samples = load_fire(real_data, fire_id)
    n = len(samples)
    # Same values as build_fire so a chain and the fire agree on the release.
    requested, version = lfps_version(fires_row, landfire_version)
    landfire_bbox = str((entry.get("landfire") or {}).get("bbox") or "")
    wins = sorted((int(s), int(length)) for s, length in windows)

    chains: dict[str, Any] = {}
    for start, length in wins:
        if not 0 <= start < n or length < 1 or start + length > n:
            raise MttBuildError(
                f"{fire_id}: chain start={start} len={length} is not inside the "
                f"fire's {n} samples")
        case_dir = fire_dir / "chains" / f"{start:03d}"
        seed = zlib.crc32(f"{fire_id}@{start}".encode()) & 0x7FFFFFFF
        chain = {"start": start, "length": length}

        def landscape(lgd, dst, mask_dst):
            for path in (fire_dir / "landscape_375m.tif",
                         fire_dir / "landscape_filled.tif"):
                if not Path(path).exists():
                    raise MttBuildError(
                        f"missing whole-fire landscape {path}; rebuild the fire")
            return crop_landscape(fire_dir / "landscape_375m.tif", lgd, dst,
                                  mask_src=fire_dir / "landscape_filled.tif",
                                  mask_dst=mask_dst)

        try:
            chains[str(start)] = _assemble_case(
                case_dir=case_dir, real_data=real_data, fire_id=fire_id,
                split=split, X=X[start:start + length],
                rows=samples.iloc[start:start + length].reset_index(drop=True),
                frame=chain_frame(samples, start), version=version,
                requested=requested, landfire_bbox=landfire_bbox,
                landscape=landscape, mtt_exe=mtt_exe,
                mtt_bin_dir=Path(mtt_bin_dir), seed=seed, chain=chain,
                force=force, res_m=res_m)
        except MttBuildError as exc:
            # An unusable window costs only that window.
            chains[str(start)] = {"status": "failed", "error": str(exc),
                                  "data": {"chain_start": start,
                                           "chain_len": length}}

    counts: dict[str, int] = {}
    for chain_entry in chains.values():
        status = chain_entry["status"]
        counts[status] = counts.get(status, 0) + 1
    fire_entry = dict(entry)
    fire_entry["mode"] = "chains"
    fire_entry["chains"] = chains
    fire_entry["chain_summary"] = counts
    # build.json stays the whole-fire cache marker; chains.json carries the lot.
    (fire_dir / "chains.json").write_text(
        json.dumps({"windows": [[s, L] for s, L in wins], "entry": fire_entry},
                   indent=2, default=json_default) + "\n")
    return fire_entry


def _write_build(fire_dir: Path, fingerprint: dict[str, Any],
                 entry: dict[str, Any]) -> None:
    payload = {"fingerprint": fingerprint, "entry": entry}
    (Path(fire_dir) / "build.json").write_text(
        json.dumps(payload, indent=2, default=json_default) + "\n")
