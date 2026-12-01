"""Unit tests for the MTT baseline builder (pure, offline, no network)."""

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from wildfire.runners import build_mtt
from wildfire.simulator import mtt as mb


def _names():
    return {"wn_u10": 38, "wn_v10": 39, "u10": 4, "v10": 5}


def _rows(origins, lat0=30.9174, lon0=-89.33975, base_row0=11, base_col0=9):
    return pd.DataFrame({
        "step": list(range(len(origins))),
        "row0": [r for r, _ in origins],
        "col0": [c for _, c in origins],
        "lat0": [lat0 + (r - base_row0) * mb.CELL_DEG for r, _ in origins],
        "lon0": [lon0 + (c - base_col0) * mb.CELL_DEG for _, c in origins],
        "t_input": ["2020-02-28 12:00:00"] * len(origins),
        "t_label": ["2020-02-29 00:00:00"] * len(origins),
    })


def test_union_grid_and_origins():
    rows = _rows([(11, 9), (14, 10), (14, 12)])
    grid = mb.union_grid(rows)
    assert (grid.row0, grid.col0) == (11, 9)
    assert (grid.rows, grid.cols) == (14 - 11 + 135, 12 - 9 + 135)
    assert grid.lat0 == pytest.approx(30.9174)
    assert grid.lon0 == pytest.approx(-89.33975)
    assert mb.window_origin(grid, rows.iloc[1]) == (3, 1)
    assert mb.window_origin(grid, rows.iloc[2]) == (3, 3)


def test_union_grid_rejects_inconsistent_origins():
    rows = _rows([(11, 9), (14, 10)])
    rows.loc[1, "lat0"] += 0.01
    with pytest.raises(mb.MttBuildError):
        mb.union_grid(rows)


def test_chain_frame_uses_the_start_window():
    rows = _rows([(10, 20), (70, 20)])
    first = mb.chain_frame(rows, 0)
    assert (first.row0, first.col0) == (10, 20)
    assert (first.rows, first.cols) == (mb.WIN, mb.WIN)
    assert first.lat0 == pytest.approx(rows.loc[0, "lat0"])
    assert first.lon0 == pytest.approx(rows.loc[0, "lon0"])
    assert first.res_deg == mb.CELL_DEG
    later = mb.chain_frame(rows, 1)
    assert (later.row0, later.col0) == (70, 20)   # the chain's later start
    assert later.lat0 == pytest.approx(rows.loc[1, "lat0"])


def test_union_grid_rejects_a_non_finite_origin():
    # A NaN lat0 on the first sample used to slip past the consistency check
    # (abs(nan - x) > tol is False) and only blew up in the projection.
    rows = _rows([(11, 9), (12, 10)])
    rows.loc[0, "lat0"] = np.nan
    with pytest.raises(mb.MttBuildError, match="non-finite grid origin"):
        mb.union_grid(rows)


def test_window_transform_is_cell_centre_addressed():
    lat0, lon0 = 34.48271429540109, -98.69241984886516
    t = mb.window_transform({"lat0": lat0, "lon0": lon0})
    # the south-west cell's centre maps to that cell's pixel centre
    lon, lat = t * (0.5, mb.WIN - 0.5)
    assert lat == pytest.approx(lat0)
    assert lon == pytest.approx(lon0)
    row_south, col = 7, 3
    lon, lat = t * (col + 0.5, (mb.WIN - 1 - row_south) + 0.5)
    assert lat == pytest.approx(lat0 + row_south * mb.CELL_DEG)
    assert lon == pytest.approx(lon0 + col * mb.CELL_DEG)


def test_projection_probe_round_trips_a_conus_point():
    proj = mb.projection()
    assert proj.setup == mb._PROJ_SETUP
    x, y = proj.transform(-118.85, 34.79)
    assert np.isfinite([x, y]).all()
    assert x < 0 and y > 0          # EPSG:5070 easting/northing sanity
    lon, lat = proj.to_lonlat(x, y)
    assert lon == pytest.approx(-118.85, abs=1e-6)
    assert lat == pytest.approx(34.79, abs=1e-6)


def test_proj_data_resolution_keeps_a_working_inherited_dir(monkeypatch):
    import pyproj
    good = pyproj.datadir.get_data_dir()
    monkeypatch.setenv("PROJ_DATA", good)
    setup, exported = mb._resolve_proj_data()
    assert setup == "inherited"
    assert exported is None            # nothing is rewritten
    assert os.environ["PROJ_DATA"] == good


def test_proj_data_resolution_falls_back_when_inherited_is_unusable(monkeypatch):
    """Reproduce the Windows shell: inherited PROJ_DATA that cannot project."""
    import pyproj
    real = pyproj.Transformer.from_crs
    good = pyproj.datadir.get_data_dir()
    monkeypatch.setenv("PROJ_DATA", "/nonexistent/proj")
    monkeypatch.delenv("PROJ_LIB", raising=False)
    proj_datadir = pyproj.datadir
    proj_datadir.set_data_dir(good)      # start from a known-good state

    class _NotFinite:
        def transform(self, *args):
            return (math.inf, math.inf)

    def fake_from_crs(crs_from, crs_to, always_xy=False):
        if os.environ.get("PROJ_DATA") == "/nonexistent/proj":
            return _NotFinite()
        return real(crs_from, crs_to, always_xy=always_xy)

    monkeypatch.setattr(pyproj.Transformer, "from_crs",
                        staticmethod(fake_from_crs))
    setup, exported = mb._resolve_proj_data()
    assert setup != "inherited"
    assert exported is not None
    assert os.path.isfile(os.path.join(exported, "proj.db"))
    proj = mb.Projection()
    x, y = proj.transform(-118.85, 34.79)
    assert np.isfinite([x, y]).all()
    lon, lat = proj.to_lonlat(x, y)
    assert (lon, lat) == pytest.approx((-118.85, 34.79), abs=1e-6)


def test_projection_survives_an_always_xy_ignoring_build(monkeypatch):
    """Reproduce the Windows build where always_xy=True is silently ignored.

    The forward probe must detect that the arguments are read as (lat, lon)
    and swap, instead of returning (inf, inf) for a valid CONUS point.
    """
    import pyproj
    real = pyproj.Transformer.from_crs

    def fake_from_crs(crs_from, crs_to, always_xy=False):
        if always_xy:
            # the broken build: the flag is ignored, EPSG-native order is used
            return real(crs_from, crs_to, always_xy=False)
        return real(crs_from, crs_to, always_xy=False)

    monkeypatch.setattr(pyproj.Transformer, "from_crs", staticmethod(fake_from_crs))
    proj = mb.Projection()
    x, y = proj.transform(-118.85, 34.79)
    assert np.isfinite([x, y]).all()
    lon, lat = proj.to_lonlat(x, y)
    assert lon == pytest.approx(-118.85, abs=1e-6)
    assert lat == pytest.approx(34.79, abs=1e-6)


def test_landscape_grid_bounds_are_finite():
    grid = mb.union_grid(_rows([(11, 9), (14, 12)]))
    lg = mb.landscape_grid(grid, 375.0)
    assert np.isfinite([lg.xmin, lg.ymin, lg.xmax, lg.ymax]).all()
    x, y = mb.projection().transform(grid.lon0, grid.lat0)
    assert lg.xmin < x < lg.xmax and lg.ymin < y < lg.ymax


def test_reproject_geometry_keeps_holes_and_is_finite():
    from shapely.geometry import Polygon
    lat0, lon0 = 34.48271429540109, -98.69241984886516
    ring = [(lon0 + 0.0, lat0 + 0.0), (lon0 + 0.0, lat0 + 0.09),
            (lon0 + 0.09, lat0 + 0.09), (lon0 + 0.09, lat0 + 0.0)]
    hole = [(lon0 + 0.03, lat0 + 0.03), (lon0 + 0.03, lat0 + 0.06),
            (lon0 + 0.06, lat0 + 0.06), (lon0 + 0.06, lat0 + 0.03)]
    out = mb.reproject_geometry(Polygon(ring, [hole]),
                               mb.projection().transform)
    assert out.geom_type == "Polygon"
    assert np.isfinite(out.bounds).all()
    assert len(out.interiors) == 1
    # 0.09 deg box at 34.5 N is ~10.0 x 8.3 km (82.5 km2) minus a 3.3 x 2.8 km
    # hole (9.2 km2): ~73 km2.
    assert out.area == pytest.approx(73.3e6, rel=0.02)


def test_landscape_grid_snaps_and_covers():
    grid = mb.union_grid(_rows([(11, 9), (14, 12)]))
    lg = mb.landscape_grid(grid, 375.0)
    for edge in (lg.xmin, lg.ymin, lg.xmax, lg.ymax):
        assert edge % 375.0 == pytest.approx(0.0)
    assert lg.cols * 375.0 == pytest.approx(lg.xmax - lg.xmin)
    assert lg.rows * 375.0 == pytest.approx(lg.ymax - lg.ymin)
    from pyproj import Transformer
    to5070 = Transformer.from_crs(4326, 5070, always_xy=True)
    gt = grid.transform
    for lon_corner in (gt.c, gt.c + grid.cols * mb.CELL_DEG):
        for lat_corner in (gt.f, gt.f - grid.rows * mb.CELL_DEG):
            x, y = to5070.transform(lon_corner, lat_corner)
            assert lg.xmin < x < lg.xmax and lg.ymin < y < lg.ymax
    w, s, e, n = (float(v) for v in mb.bbox_4326(lg).split())
    assert w < e and s < n


def _lg_at_origin(cols=4, rows=4, res=375.0):
    return mb.LandscapeGrid(xmin=0.0, ymin=0.0, xmax=cols * res,
                            ymax=rows * res, cols=cols, rows=rows, res_m=res)


def _write_stack(path, bands, size, res, origin=(0.0, None)):
    """Write an 8-band int32 EPSG:5070 stack with LANDFIRE band names."""
    north = size * res if origin[1] is None else origin[1]
    profile = dict(driver="GTiff", height=size, width=size, count=8,
                   dtype="int32", crs="EPSG:5070",
                   transform=from_origin(origin[0], north, res, res),
                   nodata=-9999)
    with rasterio.open(path, "w", **profile) as dst:
        for i, band in enumerate(bands, 1):
            arr = np.asarray(band, dtype=np.int32)
            if arr.ndim == 0:
                arr = np.full((size, size), int(arr), np.int32)
            dst.write(arr, i)
            dst.set_band_description(i, mb.BAND_NAMES[i - 1])
    return path


def test_landscape_grid_names_the_point_that_will_not_project(monkeypatch):
    rows = _rows([(11, 9)])
    grid = mb.union_grid(rows)

    class FlakyProjection:
        """A PROJ build that returns inf for one valid corner."""

        calls = 0

        def transform(self, lon, lat):
            FlakyProjection.calls += 1
            if FlakyProjection.calls == 2:
                return float("inf"), float("inf")
            return lon * 1e5, lat * 1e5

    monkeypatch.setattr(mb, "projection", lambda: FlakyProjection())
    with pytest.raises(mb.MttBuildError) as exc:
        mb.landscape_grid(grid, 375.0)
    message = str(exc.value)
    assert "inf" in message
    assert f"lat0={grid.lat0!r}" in message and "lon0=" in message
    # the version context the old "stray PROJ_LIB?" guess lacked
    assert f"pyproj {mb.pyproj.__version__}" in message
    assert f"PROJ {mb.pyproj.proj_version_str}" in message


def test_projection_retries_a_non_finite_result(capsys):
    class Stub:
        def __init__(self, value):
            self.value = value

        def transform(self, x, y):
            return self.value

    proj = object.__new__(mb.Projection)
    proj._forward = Stub((float("inf"), float("inf")))
    proj._forward_swap = False
    proj._reverse, proj._reverse_swap = Stub((0.0, 0.0)), False
    proj._probe_forward = lambda: (Stub((-841307.6, 2786392.2)), False)

    before = mb.projection_retries()
    assert proj.transform(-107.14, 47.63) == pytest.approx(
        (-841307.6, 2786392.2))
    assert mb.projection_retries() == before + 1
    err = capsys.readouterr().err
    assert "retrying with a fresh transformer" in err
    assert "pyproj" in err and "PROJ" in err


def test_projection_retries_once_and_then_gives_up():
    class Stub:
        def transform(self, x, y):
            return float("inf"), float("inf")

    proj = object.__new__(mb.Projection)
    proj._forward, proj._forward_swap = Stub(), False
    proj._probe_forward = lambda: (Stub(), False)
    before = mb.projection_retries()
    assert proj.transform(-107.14, 47.63) == (float("inf"), float("inf"))
    # exactly one retry, and the inf still reaches landscape_grid's guard
    assert mb.projection_retries() == before + 1


def test_landscape_grid_snaps_a_clean_projection(monkeypatch):
    # Same loop with a well-behaved projection: snapping is unchanged.
    rows = _rows([(11, 9)])
    grid = mb.union_grid(rows)

    class ScaleProjection:
        def transform(self, lon, lat):
            return lon * 1e5, lat * 1e5

    monkeypatch.setattr(mb, "projection", lambda: ScaleProjection())
    lg = mb.landscape_grid(grid, 375.0)
    assert lg.res_m == 375.0
    assert (lg.cols, lg.rows) > (0, 0)
    t = grid.transform
    west = t.c - grid.res_deg
    xmin, _ = ScaleProjection().transform(west, 0.0)
    assert lg.xmin == pytest.approx(math.floor(xmin / 375.0) * 375.0)


def test_aggregate_landscape_mode_average_and_aspect(tmp_path):
    # 25 m source: each 375 m destination cell is an exact 15x15 block.
    size, res = 30, 25.0
    elev = np.arange(size, dtype=np.int32)[None, :].repeat(size, 0) + 100
    fuel = np.full((size, size), 101, np.int32)
    fuel[:2, :] = 186                       # minority strip: mode stays 101
    aspect = np.full((size, size), 350, np.int32)
    aspect[:, size // 2:] = 10              # a 350/10 split per cell -> circular
    src = _write_stack(
        tmp_path / "src.tif",
        [elev, np.full((size, size), 10), aspect, fuel,
         np.full((size, size), 40), np.full((size, size), 120),
         np.full((size, size), 20), np.full((size, size), 100)],
        size=size, res=res)

    lg = _lg_at_origin(cols=2, rows=2)
    out = tmp_path / "out.tif"
    stats = mb.aggregate_landscape(src, lg, out)
    assert stats["filled_cells"] == 0

    with rasterio.open(out) as dst:
        data = dst.read()
        assert dst.count == 8
        assert dst.crs.to_epsg() == 5070
        assert dst.res == (375.0, 375.0)
        assert tuple(dst.descriptions) == mb.BAND_NAMES
        assert dst.nodata == -9999
    assert set(np.unique(data[3]).tolist()) == {101}
    assert set(np.unique(data[4]).tolist()) == {40}
    assert data[2][0, 0] == 350 and data[2][0, 1] == 10
    assert data[0][0, 0] == int(np.floor(elev[:, :15].mean() + 0.5))


def test_aggregate_landscape_fills_ocean_cells_as_water(tmp_path):
    size, res = 30, 25.0          # 750 m source == 2x2 destination cells
    nod = -9999
    elev = np.full((size, size), 500, np.int32)
    slope = np.full((size, size), 10, np.int32)
    aspect = np.full((size, size), 180, np.int32)
    fuel = np.full((size, size), 101, np.int32)
    cc = np.full((size, size), 40, np.int32)
    ch = np.full((size, size), 120, np.int32)
    cbh = np.full((size, size), 20, np.int32)
    cbd = np.full((size, size), 100, np.int32)
    for band in (elev, slope, aspect, fuel, cc, ch, cbh, cbd):
        band[:, :15] = nod            # west half: no LFPS source at all (ocean)
    cc[:, 15:] = nod                  # east half: only canopy cover is missing
    src = _write_stack(tmp_path / "src.tif",
                       [elev, slope, aspect, fuel, cc, ch, cbh, cbd],
                       size=size, res=res)
    lg = _lg_at_origin(cols=2, rows=2)
    out, mask = tmp_path / "out.tif", tmp_path / "filled.tif"
    stats = mb.aggregate_landscape(src, lg, out, mask_path=mask)

    assert stats["filled_cells"] == 2          # the two west-column cells
    assert stats["filled_fraction"] == pytest.approx(0.5)
    assert stats["partial_nodata_cells"] == 2  # canopy cover missing in the east
    with rasterio.open(out) as dst:
        data = dst.read()
    assert data[0][:, 0].tolist() == [0, 0]        # elevation
    assert data[1][:, 0].tolist() == [0, 0]        # slope
    assert data[2][:, 0].tolist() == [-1, -1]      # aspect: flat
    assert data[3][:, 0].tolist() == [98, 98]      # water
    assert data[4][:, 0].tolist() == [0, 0]        # canopy cover
    assert data[5][:, 0].tolist() == [0, 0]        # canopy height
    assert data[3][:, 1].tolist() == [101, 101]    # land untouched
    assert data[4][:, 1].tolist() == [-9999, -9999]  # partial gap left as-is
    with rasterio.open(mask) as dst:
        assert dst.read(1).tolist() == [[1, 0], [1, 0]]


def test_aggregate_landscape_flat_land_is_minus_one_not_nodata(tmp_path):
    size, res = 30, 25.0
    aspect = np.full((size, size), 200, np.int32)
    aspect[:, 15:] = -1          # east half: valid land, entirely flat
    src = _write_stack(
        tmp_path / "src.tif",
        [np.full((size, size), 500), np.full((size, size), 0), aspect,
         np.full((size, size), 121), np.full((size, size), 0),
         np.full((size, size), 0), np.full((size, size), 0),
         np.full((size, size), 0)],
        size=size, res=res)
    out = tmp_path / "out.tif"
    stats = mb.aggregate_landscape(src, _lg_at_origin(cols=2, rows=2), out)
    with rasterio.open(out) as dst:
        data = dst.read()
    assert data[2][:, 0].tolist() == [200, 200]   # directional land
    assert data[2][:, 1].tolist() == [-1, -1]     # flat land, not nodata
    assert data[3][:, 1].tolist() == [121, 121]   # fuel survives
    assert stats["filled_cells"] == 0
    assert stats["partial_nodata_cells"] == 0


def test_aggregate_landscape_circular_mean_across_the_seam(tmp_path):
    size, res = 15, 25.0
    aspect = np.full((size, size), 0, np.int32)
    aspect[:, :8] = 350
    aspect[:, 8:] = 10
    src = _write_stack(
        tmp_path / "src.tif",
        [np.full((size, size), 500), np.full((size, size), 5), aspect,
         np.full((size, size), 121), np.full((size, size), 10),
         np.full((size, size), 50), np.full((size, size), 5),
         np.full((size, size), 10)],
        size=size, res=res)
    mb.aggregate_landscape(src, _lg_at_origin(cols=1, rows=1),
                           tmp_path / "out.tif")
    with rasterio.open(tmp_path / "out.tif") as dst:
        # 8 cells at 350 deg and 7 at 10 deg: the circular mean is just past
        # north (359), where the arithmetic mean would be 191 deg.
        assert dst.read(3)[0, 0] == 359


def test_aggregate_rejects_unknown_band_order(tmp_path):
    path = tmp_path / "src.tif"
    profile = dict(driver="GTiff", height=8, width=8, count=8, dtype="int32",
                   crs="EPSG:5070",
                   transform=from_origin(0.0, 300.0, 30.0, 30.0), nodata=-9999)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(np.zeros((8, 8, 8), np.int32))
    with pytest.raises(mb.MttBuildError):
        mb.aggregate_landscape(path, _lg_at_origin(), tmp_path / "out.tif")


def test_aggregate_flags_uncovered_cells(tmp_path):
    src = _write_stack(tmp_path / "src.tif", [500] * 8, size=8, res=30.0)
    lg = _lg_at_origin(cols=4, rows=4)      # 1500 m box, source is only 240 m
    with pytest.raises(mb.LandscapeCoverageError):
        mb.aggregate_landscape(src, lg, tmp_path / "out.tif")


def test_crop_landscape_reads_the_aligned_window(tmp_path):
    # 4x4 cells at 375 m, north edge at 1500 m; the crop is rows 2:4, cols 0:2.
    size = 4
    per_row = np.broadcast_to(np.arange(size, dtype=np.int32)[:, None],
                              (size, size))
    src = _write_stack(
        tmp_path / "src.tif",
        [per_row, np.full((size, size), 10), np.full((size, size), 180),
         np.full((size, size), 121), np.full((size, size), 40),
         np.full((size, size), 120), np.full((size, size), 20),
         np.full((size, size), 100)],
        size=size, res=375.0)
    lg = _lg_at_origin(cols=2, rows=2)
    out = tmp_path / "crop.tif"
    info = mb.crop_landscape(src, lg, out)
    with rasterio.open(out) as dst:
        assert dst.count == 8
        assert tuple(dst.descriptions) == mb.BAND_NAMES
        assert dst.crs.to_epsg() == mb.EPSG_LANDSCAPE
        assert dst.transform == lg.transform
        np.testing.assert_array_equal(dst.read(1), per_row[2:4, 0:2])
        assert dst.read(2).tolist() == [[10, 10], [10, 10]]
    assert info == {"filled_cells": 0, "filled_fraction": 0.0,
                    "partial_nodata_cells": 0}


def test_crop_landscape_rejects_a_window_outside_the_source(tmp_path):
    src = _write_stack(tmp_path / "src.tif",
                       [np.full((4, 4), 100)] * 8, size=4, res=375.0)
    lg = mb.LandscapeGrid(xmin=750.0, ymin=0.0, xmax=3750.0, ymax=750.0,
                          cols=8, rows=2, res_m=375.0)
    with pytest.raises(mb.LandscapeCoverageError):
        mb.crop_landscape(src, lg, tmp_path / "crop.tif")


def test_ignition_geometry_uses_cell_edges_and_keeps_holes():
    X0 = np.zeros((mb.WIN, mb.WIN, 55), np.float32)
    X0[10:13, 20:23, 0] = 1.0           # 3x3 block
    X0[11, 21, 0] = 0.0                 # hole in the middle
    lat0, lon0 = 34.48271429540109, -98.69241984886516
    geom = mb.ignition_geometry(X0, mb.window_transform({"lat0": lat0,
                                                         "lon0": lon0}))
    assert geom.geom_type == "Polygon"
    assert len(geom.interiors) == 1
    w, s, e, n = geom.bounds
    assert w == pytest.approx(lon0 + 20 * mb.CELL_DEG - mb.CELL_DEG / 2)
    assert e == pytest.approx(lon0 + 23 * mb.CELL_DEG - mb.CELL_DEG / 2)
    assert s == pytest.approx(lat0 + 10 * mb.CELL_DEG - mb.CELL_DEG / 2)
    assert n == pytest.approx(lat0 + 13 * mb.CELL_DEG - mb.CELL_DEG / 2)


def test_ignition_geometry_empty():
    with pytest.raises(mb.MttBuildError):
        mb.ignition_geometry(np.zeros((mb.WIN, mb.WIN, 55), np.float32),
                             from_origin(0.0, 1.0, 0.003, 0.003))


def test_polygonal_drops_boundary_lines():
    from shapely.geometry import GeometryCollection, LineString, Polygon
    poly = Polygon([(0, 0), (0, 10), (10, 10), (10, 0)])
    mixed = GeometryCollection([poly, LineString([(0, 0), (10, 10)])])
    merged = mb.polygonal(mixed)
    assert merged.geom_type == "Polygon"
    assert merged.area == pytest.approx(100.0)
    assert mb.polygonal(LineString([(0, 0), (1, 1)])) is None
    assert mb.polygonal(None) is None


def test_burnable_cells():
    fuel = np.array([[101, 91, 186], [98, 102, -9999]], np.int32)
    cells = np.ones((2, 3), bool)
    assert mb.burnable_cells(cells, fuel) == 3   # 91, 98 and nodata excluded


@pytest.mark.parametrize("u,v,expected", [
    (0.0, -1.0, 0.0),      # blowing south comes from the north
    (1.0, 0.0, 270.0),     # blowing east comes from the west
    (0.0, 1.0, 180.0),
    (-1.0, 0.0, 90.0),
])
def test_wind_direction_is_meteorological(u, v, expected):
    rows = _rows([(11, 9)])
    grid = mb.union_grid(rows)
    X = np.zeros((1, mb.WIN, mb.WIN, 55), np.float32)
    X[:, :, :, 38] = u
    X[:, :, :, 39] = v
    wind = mb.wind_field(X, rows, grid, mb.landscape_grid(grid, 375.0),
                         _names())
    assert wind.source == "windninja"
    assert np.all(wind.direction == int(expected)), np.unique(wind.direction)
    speed = int(np.floor(np.hypot(u, v) * 3.6 + 0.5))
    assert np.all(wind.speed == speed)
    assert wind.mean_dir_deg == pytest.approx(expected)


def test_wind_uses_hrrr_when_windninja_is_missing():
    rows = _rows([(11, 9)])
    grid = mb.union_grid(rows)
    X = np.full((1, mb.WIN, mb.WIN, 55), np.nan, np.float32)
    X[:, :, :, 4] = 3.0
    X[:, :, :, 5] = 0.0
    wind = mb.wind_field(X, rows, grid, mb.landscape_grid(grid, 375.0),
                         _names())
    assert wind.source == "hrrr"
    assert np.all(wind.speed == int(np.floor(3.0 * 3.6 + 0.5)))


def test_wind_speed_floor_avoids_zero():
    rows = _rows([(11, 9)])
    grid = mb.union_grid(rows)
    X = np.zeros((1, mb.WIN, mb.WIN, 55), np.float32)
    X[:, :, :, 38] = 0.1      # 0.36 km/h would round to 0
    wind = mb.wind_field(X, rows, grid, mb.landscape_grid(grid, 375.0),
                         _names())
    assert wind.speed.min() == 1


def test_accumulate_window_handles_negative_and_clipped_offsets():
    Xk = np.zeros((mb.WIN, mb.WIN, 55), np.float32)
    Xk[:, :, 38] = np.arange(mb.WIN, dtype=np.float32)[:, None]   # u = row
    Xk[:, :, 39] = 1.0                                            # v = 1
    sum_u = np.zeros((mb.WIN, mb.WIN), np.float64)
    sum_v = np.zeros_like(sum_u)
    count = np.zeros((mb.WIN, mb.WIN), np.int32)
    mb._accumulate_window(sum_u, sum_v, count, Xk, dr=-10, dc=5,
                          ix_u=38, ix_v=39)
    # the window drifts 10 rows south of the frame: Xk rows 10:135 land on
    # frame rows 0:125, nothing wraps onto the frame's top rows.
    assert count.sum() == 125 * 130
    assert np.all(count[0:125, 5:135] == 1)
    assert np.all(count[125:] == 0) and np.all(count[:, :5] == 0)
    expected = np.broadcast_to(np.arange(10, mb.WIN, dtype=np.float64)[:, None],
                               (125, 130))
    np.testing.assert_allclose(sum_u[0:125, 5:135], expected)
    assert np.all(sum_v[0:125, 5:135] == 1.0)
    assert np.all(sum_u[125:] == 0) and np.all(sum_u[:, :5] == 0)


def test_write_wind_asc_format_and_roundtrip(tmp_path):
    lg = _lg_at_origin(cols=3, rows=2)
    arr = np.array([[1, 22, 0], [359, 7, 12]], np.int32)
    path = mb.write_wind_asc(tmp_path / "wind.asc", arr, lg)
    raw = path.read_bytes()
    assert raw.endswith(b"\t\r\n")
    lines = raw.decode().split("\r\n")
    assert lines[0].split("\t") == ["ncols", "3"]
    assert lines[1].split("\t") == ["nrows", "2"]
    assert float(lines[2].split("\t")[1]) == pytest.approx(lg.xmin)
    assert float(lines[3].split("\t")[1]) == pytest.approx(lg.ymin)
    assert float(lines[4].split("\t")[1]) == pytest.approx(375.0)
    assert [float(v) for v in lines[6].split("\t")[:-1]] == [1.0, 22.0, 0.0]
    assert path.with_suffix(".prj").read_text().startswith("PROJCS[")
    with rasterio.open(path) as src:
        assert (src.height, src.width) == (2, 3)
        assert src.transform == lg.transform
        assert src.read(1).tolist() == arr.tolist()


def test_mtt_inputs_text():
    text = mb.mtt_inputs_text(
        sim_minutes=7920, wind_speed=12, wind_dir=174,
        speed_asc="/d/wind_speed.asc", dir_asc="/d/wind_dir.asc", seed=42)
    lines = text.split("\r\n")
    assert lines[0] == "ShortTerm-Inputs-File-Version-1"
    assert "FUEL_MOISTURES_DATA: 1" in lines
    assert mb.FUEL_MOISTURE_ROW in lines
    for expected in ("WIND_SPEED: 12", "WIND_DIRECTION: 174",
                     "WIND_SPEED_UNITS: 1",
                     "GRIDDED_WIND_SPEED_FILE: /d/wind_speed.asc",
                     "GRIDDED_WINDS_DIRECTION_FILE: /d/wind_dir.asc",
                     "GRIDDED_WINDS_GENERATE: No",
                     "FOLIAR_MOISTURE_CONTENT: 110.0",
                     "CROWN_FIRE_METHOD: Finney", "SPOTTING_SEED: 42",
                     "MTT_RESOLUTION: 375.0", "MTT_SIM_TIME: 7920",
                     "MTT_SPOT_PROBABILITY: 0.10", "MTT_SPOT_DELAY: 0",
                     "MTT_FILL_BARRIERS: 0",
                     "NodeSpreadNumLat: 6", "NodeSpreadNumVert: 4"):
        assert expected in lines, expected
    assert "MTT_BARRIER_FILE" not in text


def test_write_cmd_is_one_line(tmp_path):
    cmd = mb.write_cmd(tmp_path / "mtt_cmd.txt", Path("/a/lcp.tif"),
                       Path("/a/mtt_inputs.txt"), Path("/a/ignition.shp"),
                       Path("/a/mtt"))
    line = cmd.read_bytes().decode().rstrip("\r\n")
    assert line == "/a/lcp.tif /a/mtt_inputs.txt /a/ignition.shp 0 /a/mtt 2"


def test_lfps_version_auto_and_override():
    assert mb.lfps_version({"landfire_fuels": "LF2016"}) == ("LF2016", "2016")
    assert mb.lfps_version({"landfire_fuels": "LF2025"}, "2022") == ("2022", "2022")
    assert mb.lfps_version({"landfire_fuels": "LF2025"}, "auto") == ("LF2025", "2025")
    assert mb.lfps_version({"landfire_fuels": None}) == ("auto", "2024")
    assert mb.lfps_version({}) == ("auto", "2024")


def test_nonburnable_classification():
    assert mb.NONBURNABLE == frozenset({91, 92, 93, 98, 99})
    for code in (101, 102, 121, 186):
        assert code not in mb.NONBURNABLE


def test_ignition_shapefile_fields(tmp_path):
    import geopandas as gpd
    from shapely.geometry import Polygon
    geom = Polygon([(0, 0), (0, 1000), (1000, 1000), (1000, 0)])
    path = mb.write_ignition_shp(tmp_path / "ignition", geom)
    gdf = gpd.read_file(path)
    assert gdf.crs.to_epsg() == 5070
    assert gdf.geometry.iloc[0].area == pytest.approx(1e6)
    assert list(gdf.columns[:2]) == ["ENTITY", "VALUE"]
    assert (tmp_path / "ignition.prj").read_text().startswith("PROJCS[")


def test_run_mtt_records_wall_seconds(tmp_path):
    # `run_mtt` invokes [exe, cmd]; a Python script as the command file makes
    # the subprocess a real, timed child without needing the MTT binary.
    script = tmp_path / "fake_mtt.py"
    script.write_text("import time\nprint('running')\ntime.sleep(0.05)\n")
    rc, seconds = mb.run_mtt(Path(sys.executable), script, tmp_path,
                             tmp_path, tmp_path / "run.log")
    assert rc == 0
    assert seconds >= 0.05
    assert "running" in (tmp_path / "run.log").read_text()


def test_run_verdict_prefers_the_arrival_grid():
    assert mb.run_verdict(0, True, True) == ("ok", None, None)
    status, error, note = mb.run_verdict(1, True, True)
    assert status == "ok" and error is None and "optional" in note
    status, error, _ = mb.run_verdict(1, False, False)
    assert status == "failed" and "no arrival grid" in error
    status, error, _ = mb.run_verdict(0, False, False)
    assert status == "failed" and "produced no arrival grid" in error
    assert mb.run_verdict(0, True, False) == (
        "failed", "arrival grid has no burned cell", None)


def test_missing_outputs_reads_a_windows_run_log(tmp_path):
    log = tmp_path / "mtt_run.log"
    log.write_text(
        "Loading lcp file for MTT #1: x\n"
        "Output data does not exist for C:\\run\\mtt_FLAMELENGTH.tif\n"
        "Output data does not exist for C:\\run\\mtt_MIDFLAME.tif\n"
        "Output data does not exist for C:\\run\\mtt_MIDFLAME.tif\n")
    assert mb.missing_outputs(log) == ["mtt_FLAMELENGTH.tif", "mtt_MIDFLAME.tif"]
    assert mb.missing_outputs(tmp_path / "absent.log") == []


def test_start_manifest_records_the_stack(tmp_path):
    import pyproj

    man = build_mtt._start_manifest(
        tmp_path, real_data=tmp_path, split="test",
        split_path=tmp_path / "split.json", n_fires=3, res_m=375.0,
        chains=True)
    env = man["environment"]
    assert env["pyproj"] == pyproj.__version__
    assert env["proj"] == pyproj.proj_version_str
    for key in ("python", "platform", "pyproj", "proj", "rasterio", "gdal"):
        assert isinstance(env[key], str) and env[key], key
    assert man["mode"] == "chains"
    assert man["params"]["chains"]["stride_samples"] == 12
    # the whole point is that it reaches manifest.json
    build_mtt._write_manifest(tmp_path, man)
    back = json.loads((tmp_path / "manifest.json").read_text())
    for key in ("python", "platform", "pyproj", "proj", "rasterio", "gdal"):
        assert back["environment"][key] == env[key]
    assert back["environment"]["projection_retries"] >= 0


def test_dry_run_prints_the_stack_and_the_plan(tmp_path, capsys):
    real = tmp_path / "real"
    real.mkdir()
    pd.DataFrame({
        "fire_id": ["A", "A"],
        "step": [0, 1],
        "row0": [11, 12],
        "col0": [9, 10],
        "lat0": [30.9174, 30.9174 + mb.CELL_DEG],
        "lon0": [-89.33975, -89.33975 + mb.CELL_DEG],
    }).to_csv(real / "samples.csv", index=False)
    pd.DataFrame([{"fire_id": "A", "landfire_fuels": "LF2024"}]).to_csv(
        real / "fires.csv", index=False)
    (real / build_mtt._SPLIT_FILE).write_text(json.dumps({"test": ["A"]}))
    rc = build_mtt.main(["--dry-run", "--real-data", str(real),
                         "--out", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert rc == 0
    assert "stack: python" in out and "pyproj" in out and "PROJ" in out
    assert "A  LF2024 (LF2024)" in out
    assert f"sim={2 * mb.MINUTES_PER_STEP} min" in out


def test_timing_summary_and_csv(tmp_path):
    cli = build_mtt
    man = {"fires": {
        "A": {"status": "ok", "run": {"seconds": 2.5},
              "data": {"sim_minutes": 360}},
        "B": {"status": "ok", "run": {"seconds": 10.0},
              "data": {"sim_minutes": 7920}},
        "C": {"status": "assembled", "run": {"seconds": None},
              "data": {"sim_minutes": 180}},
        "D": {"status": "failed", "error": "x"},
    }}
    summary = cli._timing_summary(man)
    assert summary["fires"] == 2
    assert summary["total_seconds"] == pytest.approx(12.5)
    assert summary["mean_seconds"] == pytest.approx(6.2)
    assert summary["max_seconds"] == pytest.approx(10.0)
    table = cli._write_simulation_times(tmp_path, man)
    assert list(table["fire_id"]) == ["B", "A"]          # slowest first
    assert list(table["seconds"]) == [10.0, 2.5]
    assert list(table["sim_minutes"]) == [7920, 360]
    assert list(table["chain_start"].isna()) == [True, True]
    back = pd.read_csv(tmp_path / "simulation_times.csv")
    assert list(back.columns) == ["fire_id", "chain_start", "status", "seconds",
                                  "sim_minutes"]
    assert cli._timing_summary({"fires": {}})["fires"] == 0


def test_timing_summary_covers_every_chain_run(tmp_path):
    cli = build_mtt
    man = {"fires": {
        "A": {"status": "ok", "run": {"seconds": 20.0},
              "data": {"sim_minutes": 7920},
              "chains": {
                  "0": {"status": "ok", "run": {"seconds": 5.0},
                        "data": {"sim_minutes": 2160}},
                  "12": {"status": "failed", "error": "x"},
              }},
        "B": {"status": "assembled", "run": {"seconds": None},
              "data": {"sim_minutes": 180}},
    }}
    summary = cli._timing_summary(man)
    assert summary["fires"] == 2                  # the fire run + one chain run
    assert summary["total_seconds"] == pytest.approx(25.0)
    table = cli._write_simulation_times(tmp_path, man)
    assert list(table["fire_id"]) == ["A", "A"]
    assert list(table["seconds"]) == [20.0, 5.0]  # slowest first
    assert list(table["sim_minutes"]) == [7920, 2160]
    assert table["chain_start"].isna().tolist() == [True, False]
    assert int(table["chain_start"].dropna().iloc[0]) == 0


def test_sample_thresholds_csv(tmp_path):
    real_data = tmp_path / "real"
    real_data.mkdir()
    pd.DataFrame({
        "fire_id": ["A", "A", "A", "B"],
        "sample_index": [10, 11, 12, 20],
        "step": [0, 1, 2, 0],
        "t_input": ["2020-01-01 00:00"] * 4,
        "t_label": ["2020-01-01 12:00"] * 4,
        "row0": [11, 12, 12, 30],
        "col0": [9, 10, 12, 4],
    }).to_csv(real_data / "samples.csv", index=False)
    out = tmp_path / "out"
    out.mkdir()
    man = {"fires": {
        "A": {"status": "assembled",
              "data": {"n_samples": 3, "union_row0": 11, "union_col0": 9},
              "run": {"arrival_tif": "/out/A/mtt_MTT_ArrivalTime.tif"}},
        "B": {"status": "failed", "error": "x"},
    }}
    build_mtt._write_thresholds(out, man, real_data)
    table = pd.read_csv(out / "sample_thresholds.csv")
    assert list(table["fire_id"]) == ["A", "A", "A"]
    assert list(table["burn_minutes"]) == [180, 360, 540]
    assert list(table["window_origin_row"]) == [0, 1, 1]
    assert list(table["window_origin_col"]) == [0, 1, 3]
    assert set(table["arrival_tif"]) == {"/out/A/mtt_MTT_ArrivalTime.tif"}
    assert not (out / "chain_sample_thresholds.csv").exists()


def test_chain_thresholds_are_chain_relative(tmp_path):
    real_data = tmp_path / "real"
    real_data.mkdir()
    pd.DataFrame({
        "fire_id": ["A"] * 16,
        "sample_index": list(range(100, 116)),
        "step": list(range(16)),
        "t_input": ["2020-01-01 00:00"] * 16,
        "t_label": ["2020-01-01 12:00"] * 16,
        "row0": [11 + s for s in range(16)],
        "col0": [9 + s for s in range(16)],
    }).to_csv(real_data / "samples.csv", index=False)
    out = tmp_path / "out"
    out.mkdir()

    def chain(start, length, tif, simulated=True):
        return {"status": "assembled" if simulated else "assembled",
                "data": {"chain_start": start, "chain_len": length},
                "run": {"arrival_tif": tif},
                "arrival_datagrid": ({"path": tif} if simulated else None)}

    man = {"mode": "chains", "fires": {"A": {
        "status": "assembled",
        "data": {"n_samples": 16, "union_row0": 11, "union_col0": 9},
        "run": {"arrival_tif": "/out/A/mtt_MTT_ArrivalTime.tif"},
        "arrival_datagrid": {"path": "/out/A/arrival_datagrid.npz"},
        "chains": {
            "0": chain(0, 12, "/out/A/chains/000/mtt_MTT_ArrivalTime.tif"),
            "12": chain(12, 4, "/out/A/chains/012/mtt_MTT_ArrivalTime.tif"),
            "8": chain(8, 4, "/out/A/chains/008/x.tif", simulated=False),
        },
    }}}
    build_mtt._write_thresholds(out, man, real_data)
    table = pd.read_csv(out / "chain_sample_thresholds.csv")
    assert list(table.columns) == [
        "fire_id", "chain_start", "chain_len", "sample_index", "step",
        "step_in_chain", "t_input", "t_label", "burn_minutes",
        "window_origin_row", "window_origin_col", "arrival_tif"]
    assert sorted(set(table["chain_start"])) == [0, 12]   # 8 has no field
    first = table[table["chain_start"] == 0]
    assert list(first["burn_minutes"]) == [180 * k for k in range(1, 13)]
    assert list(first["step"]) == list(range(12))
    assert list(first["step_in_chain"]) == list(range(12))
    assert list(first["chain_len"]) == [12] * 12
    assert list(first["window_origin_row"]) == [0] * 12
    assert list(first["window_origin_col"]) == [0] * 12
    assert set(first["arrival_tif"]) == {
        "/out/A/chains/000/mtt_MTT_ArrivalTime.tif"}
    second = table[table["chain_start"] == 12]
    assert list(second["burn_minutes"]) == [180, 360, 540, 720]
    assert list(second["step"]) == [12, 13, 14, 15]
    assert list(second["step_in_chain"]) == [0, 1, 2, 3]
    assert set(second["arrival_tif"]) == {
        "/out/A/chains/012/mtt_MTT_ArrivalTime.tif"}


def test_build_chains_assembles_one_run_per_window(real_root, tmp_path,
                                                  monkeypatch):
    fire_id = "V5_2020_2020_00001"
    _X, _y, samples = mb.load_fire(real_root, fire_id)
    fire_lg = mb.landscape_grid(mb.union_grid(samples), mb.RES_M)
    size = int(math.ceil(max(fire_lg.xmax - fire_lg.xmin,
                             fire_lg.ymax - fire_lg.ymin) / mb.SRC_RES_M)) + 2
    stack = _write_stack(
        tmp_path / "lfps.tif",
        [np.full((size, size), 100), np.full((size, size), 10),
         np.full((size, size), 180), np.full((size, size), 121),
         np.full((size, size), 40), np.full((size, size), 120),
         np.full((size, size), 20), np.full((size, size), 100)],
        size=size, res=float(mb.SRC_RES_M), origin=(fire_lg.xmin, fire_lg.ymax))
    monkeypatch.setattr(mb, "fetch_landscape", lambda *a, **k: stack)

    out = tmp_path / "out"
    fires = pd.read_csv(real_root / "fires.csv").set_index("fire_id")
    entry = mb.build_chains(
        real_data=real_root, out_root=out, fire_id=fire_id,
        fires_row=fires.loc[fire_id], split="train", email=None,
        landfire_version=None, farsite_repo=tmp_path,
        tools_python=sys.executable, mtt_exe=None, mtt_bin_dir=tmp_path,
        windows=[(0, 4)])

    assert entry["mode"] == "chains"
    assert entry["status"] == "assembled"            # the whole-fire run is kept
    chain = entry["chains"]["0"]
    assert chain["status"] == "assembled"
    assert chain["data"]["chain_start"] == 0
    assert chain["data"]["chain_len"] == 4
    assert chain["data"]["sim_minutes"] == 720
    assert entry["chain_summary"] == {"assembled": 1}
    assert entry["landfire"]["bbox"]                     # recorded on the fire

    fire_dir = out / "fires" / fire_id
    case_dir = fire_dir / "chains" / "000"
    assert "MTT_SIM_TIME: 720" in (case_dir / "mtt_inputs.txt").read_text()
    frame = mb.chain_frame(samples, 0)
    chain_lg = mb.landscape_grid(frame, mb.RES_M)
    with rasterio.open(case_dir / "landscape_375m.tif") as src:
        assert (src.height, src.width) == (chain_lg.rows, chain_lg.cols)
        assert src.transform == chain_lg.transform
        assert tuple(src.descriptions) == mb.BAND_NAMES
    with rasterio.open(case_dir / "landscape_filled.tif") as src:
        assert src.transform == chain_lg.transform
    # both cache markers exist; build.json stays the whole-fire one
    assert (fire_dir / "build.json").exists()
    assert (fire_dir / "chains.json").exists()
    whole = json.loads((fire_dir / "build.json").read_text())
    assert "chain" not in whole["fingerprint"]
    chained = json.loads((case_dir / "build.json").read_text())
    assert chained["fingerprint"]["chain"] == {"start": 0, "length": 4}
