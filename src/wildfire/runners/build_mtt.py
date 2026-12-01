#!/usr/bin/env python3
"""build_mtt_baseline - assemble (and optionally run) MTT baseline simulations
for the v5 wildfire test fires.

For every fire in the split: LANDFIRE landscape via LFPS aggregated to 375 m,
ignition polygon from the first observed frame, fire-duration mean gridded wind,
and an MTT inputs + command file whose ``MTT_SIM_TIME`` is 180 minutes per
12-hour sample (6 burn hours per 24 wall hours). ``runmtt`` is executed only
when ``--mtt-exe`` is given; otherwise the run directory is assembled so it can
be run on the Windows host.

Writes ``<out>/manifest.json`` (inventory + parameters + per-fire provenance,
including the ``runmtt`` wall time of each simulation), ``sample_thresholds.csv``
(one row per fire/sample with the arrival threshold and the sample's offsets into
``arrival_datagrid.npz``), ``simulation_times.csv`` (per-fire simulation seconds,
slowest first), and per-fire directories under ``<out>/fires/<fire_id>/``.

Timing is the ``runmtt`` subprocess only: landscape ingest, aggregation,
ignition and wind preparation are excluded.

    python -m wildfire.runners.build_mtt --limit 1 --dry-run
    python -m wildfire.runners.build_mtt --fire-id V5NRT_2026_2026_12818 \\
        --email you@example.com
"""

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import pandas as pd
import pyproj
import rasterio

from wildfire.baseline.rollout import evaluation_windows
from wildfire.simulator import mtt as mb

_REPO = Path(__file__).resolve().parents[3]
_SURROGATE = _REPO.parent
_DEFAULT_REAL_DATA = Path("/mnt/wildfire/real-data/v5_wildfires_2026-10-08")
_DEFAULT_OUT = Path("/mnt/wildfire/surrogate-model/mtt-baseline/v5_wildfires_2026-10-08")
_SPLIT_FILE = "split_frozen_2026-10-08_wildfires.json"
_OK_STATUSES = ("ok", "assembled", "cached")


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="build_mtt_baseline.py",
        description="Assemble MTT baseline runs for the v5 wildfire product.")
    p.add_argument("--real-data", default=str(_DEFAULT_REAL_DATA),
                   help="v5 product root (fires.csv, samples.csv, samples/, "
                        "channels.json, split file)")
    p.add_argument("--out", default=str(_DEFAULT_OUT),
                   help="output root (manifest, sample_thresholds.csv, fires/)")
    p.add_argument("--split", default="test", choices=["train", "val", "test"],
                   help="split key of the frozen split file")
    p.add_argument("--fire-id", nargs="+", default=None,
                   help="subset of fire ids (default: the whole split)")
    p.add_argument("--limit", type=int, default=None,
                   help="first N fire ids after sorting")
    p.add_argument("--email", default=os.environ.get("LANDFIRE_EMAIL"),
                   help="LFPS requester email (default: $LANDFIRE_EMAIL)")
    p.add_argument("--landfire-version", default="auto",
                   help="LANDFIRE release year, or 'auto' to pin each fire to "
                        "fires.csv:landfire_fuels")
    p.add_argument("--resolution", type=float, default=mb.RES_M,
                   help="landscape/MTT cell size in metres (default 375)")
    p.add_argument("--farsite-repo", default=str(_SURROGATE / "farsite-docker"),
                   help="repo root holding tools/ingest_landscape.py")
    p.add_argument("--tools-python", default=sys.executable,
                   help="interpreter for the farsite tools (needs rasterio)")
    p.add_argument("--mtt-exe", default=None,
                   help="runmtt executable; omit to assemble runs only")
    p.add_argument("--mtt-bin-dir", default=str(_REPO / "vendor" / "FireBehaviorModels" / "bin"),
                   help="directory holding runmtt's DLL stack and share/")
    p.add_argument("--chains", action="store_true",
                   help="also simulate each six_day chain (starts 0, 12, 24, "
                        "...); the whole-fire run is kept for full_life and "
                        "figures")
    p.add_argument("--force", action="store_true",
                   help="ignore cached per-fire builds")
    p.add_argument("--dry-run", action="store_true",
                   help="print the plan per fire and touch nothing")
    return p.parse_args(argv)


def _write_manifest(out_root: Path, doc: dict) -> None:
    # Process-wide and only final at write time: how often a non-finite
    # projection had to be retried (a misbehaving PROJ build does this).
    doc.setdefault("environment", {})["projection_retries"] = \
        mb.projection_retries()
    tmp = out_root / "manifest.json.tmp"
    tmp.write_text(json.dumps(doc, indent=2, default=mb.json_default) + "\n")
    os.replace(tmp, out_root / "manifest.json")


def _params(res_m: float, chains: bool = False) -> dict:
    doc = {
        "mtt": {
            "resolution_m": res_m,
            "sim_minutes_per_sample": mb.MINUTES_PER_STEP,
            "burn_hours_per_day": mb.BURN_HOURS_PER_DAY,
            "wall_hours_per_step": mb.WALL_HOURS_PER_STEP,
            "spot_probability": mb.SPOT_PROBABILITY,
            "spot_delay_min": mb.SPOT_DELAY,
            "spotting_seed": "crc32(fire_id) & 0x7fffffff",
            "foliar_moisture_pct": mb.FOLIAR_MOISTURE,
            "crown_fire_method": "Finney",
            "fuel_moisture_row": mb.FUEL_MOISTURE_ROW,
            "travel_path_interval_m": mb.TRAVEL_PATH_INTERVAL,
            "node_spread_lat": mb.NODE_SPREAD_LAT,
            "node_spread_vert": mb.NODE_SPREAD_VERT,
            "processors": mb.PROCESSORS,
            "barriers": False,
            "gridded_wind_files": True,
            "wind_speed_units": "km/h @ 10 m",
        },
        "landscape": {
            "source": "LANDFIRE Product Service (LFPS)",
            "source_res_m": mb.SRC_RES_M,
            "projection": "EPSG:5070",
            "fuel_model": "fbfm40",
            "version_mode": "per-fire fires.csv:landfire_fuels unless --landfire-version",
            "aggregation": {
                "categorical": "mode (most abundant 30 m category per cell)",
                "continuous": "average",
                "aspect": "circular mean of averaged sin/cos",
                "ocean_cells": "cells with no LFPS source at all are filled as "
                               "FBFM40 98 (NB8 water), elev 0, slope 0, "
                               "aspect -1, canopy 0; mask in "
                               "landscape_filled.tif",
            },
        },
        "wind": {
            "source": "wn_u10/wn_v10 (WindNinja) fire-duration vector mean",
            "fallback": "u10/v10 (HRRR) when the wn channels are all-NaN",
            "target": "ESRI ASCII grids on the landscape grid",
        },
        "ignition": {
            "source": "sample 0 channel 0 > 0.5, polygonised",
            "format": "ESRI shapefile polygon, WKT1 .prj",
        },
        "arrival_datagrid": {
            "orientation": "row0=south (the product's)",
            "unburned": mb.UNBURNED,
            "outside_landscape": "NaN",
            "threshold_minutes": f"{mb.MINUTES_PER_STEP}*(step+1)",
        },
    }
    if chains:
        doc["chains"] = {"scheme": "evaluation_windows", "stride_samples": 12,
                         "chain_len_samples": 12, "min_steps": 4}
    return doc


def _environment() -> dict:
    """The library stack that produced the tree.

    Recorded because a projection defect is invisible in the per-fire entries:
    ``pyproj 3.8.0``/``PROJ 9.9.0`` returned non-finite EPSG:5070 coordinates
    intermittently for valid CONUS points, which is not reproducible from a
    baseline tree that only says "non-finite landscape bounds".
    """
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pyproj": pyproj.__version__,
        "proj": pyproj.proj_version_str,
        "rasterio": rasterio.__version__,
        "gdal": rasterio.__gdal_version__,
    }


def _chain_windows(samples: "pd.DataFrame", fire_id: str) -> list[tuple[int, int]]:
    """The ``six_day`` windows of one fire: ``[(start, length), ...]``."""
    rows = samples[samples["fire_id"].astype(str) == fire_id].sort_values("step")
    return [(c.start, c.length) for c in evaluation_windows(len(rows), fire_id)]


def _timed_entries(man: dict):
    """``(fire_id, chain_start, entry)``: the fire run, then its chains."""
    for fire_id, entry in man["fires"].items():
        yield fire_id, None, entry
        for start, chain in (entry.get("chains") or {}).items():
            yield fire_id, int(start), chain


def _start_manifest(out_root: Path, *, real_data: Path, split: str,
                   split_path: Path, n_fires: int, res_m: float,
                   chains: bool) -> dict:
    """The manifest header for this run, keeping any per-fire entries."""
    man = _load_manifest(out_root) or {}
    man["generated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    man["dataset"] = {"root": str(real_data), "split": split,
                      "split_file": str(split_path), "n_fires": n_fires}
    man["environment"] = _environment()
    man["mode"] = "chains" if chains else "full_fire"
    man["params"] = _params(res_m, chains)
    man.setdefault("fires", {})
    return man


def _load_manifest(out_root: Path) -> dict | None:
    path = out_root / "manifest.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _timing_summary(man: dict) -> dict:
    """Aggregate ``run.seconds`` over every simulated case in the manifest."""
    secs = [entry["run"]["seconds"] for _f, _s, entry in _timed_entries(man)
            if (entry.get("run") or {}).get("seconds") is not None]
    if not secs:
        return {"fires": 0, "total_seconds": 0.0}
    return {
        "fires": len(secs),
        "total_seconds": round(sum(secs), 1),
        "total_minutes": round(sum(secs) / 60.0, 1),
        "mean_seconds": round(statistics.fmean(secs), 1),
        "median_seconds": round(statistics.median(secs), 1),
        "min_seconds": round(min(secs), 1),
        "max_seconds": round(max(secs), 1),
    }


def _write_simulation_times(out_root: Path, man: dict) -> "pd.DataFrame":
    rows = [{"fire_id": fire_id,
             "chain_start": chain_start,
             "status": entry["status"],
             "seconds": entry["run"]["seconds"],
             "sim_minutes": (entry.get("data") or {}).get("sim_minutes")}
            for fire_id, chain_start, entry in _timed_entries(man)
            if (entry.get("run") or {}).get("seconds") is not None]
    columns = ["fire_id", "chain_start", "status", "seconds", "sim_minutes"]
    table = pd.DataFrame(rows, columns=columns)
    if len(table):
        table = table.sort_values(["seconds", "fire_id", "chain_start"],
                                  ascending=[False, True, True],
                                  na_position="last")
    table.to_csv(out_root / "simulation_times.csv", index=False)
    return table


def _print_timing(man: dict, table: "pd.DataFrame") -> None:
    summary = man["timing"]
    if not summary["fires"]:
        print("\nsimulation time: none recorded (assembled only; pass --mtt-exe)")
        return
    print(f"\nsimulation time (runmtt only): {summary['fires']} fires, "
          f"total {summary['total_seconds']:.1f}s "
          f"({summary['total_minutes']:.1f} min)")
    print(f"  mean {summary['mean_seconds']:.1f}s  "
          f"median {summary['median_seconds']:.1f}s  "
          f"min {summary['min_seconds']:.1f}s  "
          f"max {summary['max_seconds']:.1f}s")
    print("  per run (slowest first):")
    width = max(len(str(f)) for f in table["fire_id"])
    for row in table.itertuples(index=False):
        where = "        " if pd.isna(row.chain_start) \
            else f" chain={int(row.chain_start)}"
        print(f"    {row.fire_id:<{width}}{where}  {row.seconds:9.1f}s  "
              f"sim={row.sim_minutes} min  {row.status}")


def _write_thresholds(out_root: Path, man: dict, real_data: Path) -> None:
    samples = pd.read_csv(real_data / "samples.csv")
    frames = []
    for fire_id, entry in sorted(man["fires"].items()):
        if entry.get("status") not in _OK_STATUSES:
            continue
        data = entry.get("data")
        if not data:
            continue
        rows = samples[samples["fire_id"].astype(str) == fire_id]
        rows = rows.sort_values("step")
        if len(rows) != data["n_samples"]:
            continue
        arrival = entry["run"]["arrival_tif"]
        frames.append(pd.DataFrame({
            "fire_id": fire_id,
            "sample_index": rows["sample_index"].to_numpy(),
            "step": rows["step"].to_numpy(),
            "t_input": rows["t_input"].to_numpy(),
            "t_label": rows["t_label"].to_numpy(),
            "window_origin_row": rows["row0"].astype(int).to_numpy()
            - data["union_row0"],
            "window_origin_col": rows["col0"].astype(int).to_numpy()
            - data["union_col0"],
            "burn_minutes": mb.MINUTES_PER_STEP
            * (rows["step"].astype(int).to_numpy() + 1),
            "arrival_tif": arrival,
        }))
    columns = ["fire_id", "sample_index", "step", "t_input", "t_label",
               "window_origin_row", "window_origin_col", "burn_minutes",
               "arrival_tif"]
    if frames:
        out = pd.concat(frames, ignore_index=True)[columns]
        out = out.sort_values(["fire_id", "step"])
    else:
        out = pd.DataFrame(columns=columns)
    out.to_csv(out_root / "sample_thresholds.csv", index=False)
    if man.get("mode") == "chains":
        _write_chain_thresholds(out_root, man, samples)


def _write_chain_thresholds(out_root: Path, man: dict,
                            samples: "pd.DataFrame") -> None:
    """One row per chain sample: the chain's own frame and burn clock.

    A chain is simulated from its start sample's window, so its arrival field
    already *is* the 135x135 frame: every window origin is (0, 0) and sample
    ``k`` of the chain is scored at ``180*(k+1)`` minutes.
    """
    frames = []
    for fire_id, entry in sorted(man["fires"].items()):
        rows = samples[samples["fire_id"].astype(str) == fire_id]
        rows = rows.sort_values("step")
        for start_key, chain in sorted((entry.get("chains") or {}).items()):
            data = chain.get("data") or {}
            length = data.get("chain_len")
            if not chain.get("arrival_datagrid") or length is None:
                continue
            start = int(start_key)
            doc = rows[rows["step"].astype(int)
                       .between(start, start + int(length) - 1)]
            if len(doc) != int(length):
                continue
            step = doc["step"].astype(int).to_numpy()
            frames.append(pd.DataFrame({
                "fire_id": fire_id,
                "chain_start": start,
                "chain_len": int(length),
                "sample_index": doc["sample_index"].to_numpy(),
                "step": step,
                "step_in_chain": step - start,
                "t_input": doc["t_input"].to_numpy(),
                "t_label": doc["t_label"].to_numpy(),
                "burn_minutes": mb.MINUTES_PER_STEP * (step - start + 1),
                "window_origin_row": 0,
                "window_origin_col": 0,
                "arrival_tif": chain["run"]["arrival_tif"],
            }))
    columns = ["fire_id", "chain_start", "chain_len", "sample_index", "step",
               "step_in_chain", "t_input", "t_label", "burn_minutes",
               "window_origin_row", "window_origin_col", "arrival_tif"]
    if frames:
        out = pd.concat(frames, ignore_index=True)[columns]
        out = out.sort_values(["fire_id", "chain_start", "step_in_chain"])
    else:
        out = pd.DataFrame(columns=columns)
    out.to_csv(out_root / "chain_sample_thresholds.csv", index=False)


def _dry_run(ids: list[str], samples: "pd.DataFrame", fires: "pd.DataFrame",
             args, chains: bool = False) -> None:
    """Print the per-fire plan (LFPS version, grid, burn minutes, bbox)."""
    stack = _environment()
    print(f"stack: python {stack['python']}  pyproj {stack['pyproj']}  "
          f"PROJ {stack['proj']}  rasterio {stack['rasterio']}  "
          f"GDAL {stack['gdal']}")
    for fire_id in ids:
        rows = samples[samples["fire_id"].astype(str) == fire_id]
        rows = rows.sort_values("step").reset_index(drop=True)
        grid = mb.union_grid(rows)
        lg = mb.landscape_grid(grid, args.resolution)
        requested, version = mb.lfps_version(fires.loc[fire_id],
                                             args.landfire_version)
        print(f"{fire_id}  LF{version} ({requested})  "
              f"{lg.cols}x{lg.rows} @ {lg.res_m:g} m  "
              f"sim={mb.MINUTES_PER_STEP * len(rows)} min  "
              f"bbox={mb.bbox_4326(lg)}")
        if not chains:
            continue
        for start, length in _chain_windows(rows, fire_id):
            clg = mb.landscape_grid(mb.chain_frame(rows, start),
                                    args.resolution)
            print(f"  chain start={start} len={length} "
                  f"sim={mb.MINUTES_PER_STEP * length} min "
                  f"landscape={clg.cols}x{clg.rows}")


def main(argv=None) -> int:
    args = parse_args(argv)
    real_data = Path(args.real_data)
    out_root = Path(args.out)
    fires = pd.read_csv(real_data / "fires.csv").set_index("fire_id")
    split_path = real_data / _SPLIT_FILE
    split_ids = json.loads(split_path.read_text())[args.split]
    ids = sorted(str(f) for f in split_ids)

    if args.fire_id:
        unknown = sorted(set(args.fire_id) - set(ids))
        if unknown:
            print(f"error: not in split {args.split}: {', '.join(unknown)}",
                  file=sys.stderr)
            return 2
        ids = [f for f in ids if f in set(args.fire_id)]
    if args.limit is not None:
        ids = ids[:args.limit]
    if not ids:
        print("error: no fires selected", file=sys.stderr)
        return 2

    samples = pd.read_csv(real_data / "samples.csv",
                          usecols=["fire_id", "step", "row0", "col0",
                                   "lat0", "lon0"])
    samples = samples[samples["fire_id"].astype(str).isin(ids)]

    if args.dry_run:
        try:
            _dry_run(ids, samples, fires, args, chains=args.chains)
        except mb.MttBuildError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return 0

    out_root.mkdir(parents=True, exist_ok=True)
    man = _start_manifest(out_root, real_data=real_data, split=args.split,
                          split_path=split_path, n_fires=len(split_ids),
                          res_m=args.resolution, chains=args.chains)

    failed = 0
    started = time.time()
    for i, fire_id in enumerate(ids, 1):
        common = dict(
            real_data=real_data, out_root=out_root, fire_id=fire_id,
            fires_row=fires.loc[fire_id], split=args.split,
            email=args.email, landfire_version=args.landfire_version,
            farsite_repo=Path(args.farsite_repo),
            tools_python=args.tools_python,
            mtt_exe=Path(args.mtt_exe) if args.mtt_exe else None,
            mtt_bin_dir=Path(args.mtt_bin_dir), force=args.force,
            res_m=args.resolution)
        try:
            if args.chains:
                entry = mb.build_chains(
                    **common, windows=_chain_windows(samples, fire_id))
            else:
                entry = mb.build_fire(**common)
        except mb.MttBuildError as exc:
            entry = {"status": "failed", "error": str(exc)}
        except Exception as exc:  # noqa: BLE001 - one fire must not stop the batch
            entry = {"status": "failed",
                     "error": f"{type(exc).__name__}: {exc}"}
        man["fires"][fire_id] = entry
        if entry["status"] == "failed":
            failed += 1
        data = entry.get("data") or {}
        shape = (f"{data.get('union_cols')}x{data.get('union_rows')}"
                 if data else "-")
        sim = data.get("sim_minutes", "-")
        seconds = (entry.get("run") or {}).get("seconds")
        timed = f" mtt={seconds:.1f}s" if seconds is not None else ""
        print(f"[{i}/{len(ids)}] {fire_id} {shape} sim={sim} min"
              f" status={entry['status']}{timed}"
              + (f"  error={entry['error']}" if entry.get("error") else ""))
        man["timing"] = {"scope": "runmtt subprocess only", **_timing_summary(man)}
        _write_manifest(out_root, man)

    man["timing"] = {"scope": "runmtt subprocess only", **_timing_summary(man)}
    _write_manifest(out_root, man)
    _write_thresholds(out_root, man, real_data)
    table = _write_simulation_times(out_root, man)

    counts: dict[str, int] = {}
    for entry in man["fires"].values():
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"\n{len(ids)} fires in {time.time() - started:.0f}s total: {summary}")
    if args.chains:
        chain_counts: dict[str, int] = {}
        for _fire_id, _start, chain in _timed_entries(man):
            if _start is None:
                continue
            status = chain["status"]
            chain_counts[status] = chain_counts.get(status, 0) + 1
        runs = ", ".join(f"{k}={v}" for k, v in sorted(chain_counts.items()))
        print(f"chains: {runs or 'none'}")
    _print_timing(man, table)
    print(f"\nmanifest:   {out_root / 'manifest.json'}")
    print(f"thresholds: {out_root / 'sample_thresholds.csv'}")
    if args.chains:
        print(f"chain thresholds: {out_root / 'chain_sample_thresholds.csv'}")
    if man["timing"]["fires"]:
        print(f"mtt times:  {out_root / 'simulation_times.csv'}")
    if failed:
        print(f"error: {failed} fire(s) failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
