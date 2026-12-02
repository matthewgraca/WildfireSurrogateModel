"""Evaluate the MTT baseline simulations against the real v5 fire product.

The MTT baseline (``wildfire.runners.build_mtt``) writes, per fire, an
arrival-time field on the product's own 0.003 deg union grid
(``fires/<fire_id>/arrival_datagrid.npz``, row 0 = south) plus
``sample_thresholds.csv`` mapping every sample ``k`` to the arrival threshold
``burn_minutes = 180*(k+1)``. This module turns that pair into the same
:class:`wildfire.metrics.real.FireRollout` the learned baseline produces, so every
registered metric and both figure modules work unchanged:

* ``pred[k]`` is the MTT burn field at sample ``k``'s label time,
  ``(arrival >= 0) & (arrival <= burn_minutes)``, sliced in the chain's start
  window;
* ``pred_arrival_hours`` is the continuous MTT arrival converted from *burn*
  minutes to *wall* hours (6 burn hours per 24 wall hours, i.e. 180 burn minutes
  per 12 wall hours = 15 burn minutes per wall hour), the same clock the real
  FEDS label times use;
* ``truth``/``scored``/``perim0``/``t_hours``/``extent_hours`` come from the
  real product through ``wildfire.baseline.dataset`` (identical to the learned
  baseline), so the two are directly comparable: the chain is cut at the
  requested ``start`` sample's canvas window, or at the fire's first real sample
  when no ``start`` is given;
* ``nonburnable`` marks cells whose fuel cannot burn (FBFM40 91/92/93/98/99, the
  no-fuel code 0, and no-data cells).

**Channel indexing.** ``wildfire.baseline.dataset`` reserves position 0 of a chain's
channel axis for the fire-state mask, so a store must keep ``"perimeter"``
first; the remaining channels then line up with their product indices. Pass
``load_norm_stats=False`` when requesting ``fbfm_mode``, which the product ships
without normalization statistics.

Nothing here renders or trains: the CLI (``wildfire.runners.eval_mtt``) calls
``wildfire.metrics.real`` for the numbers and ``wildfire.viz.bundles`` for the
figures (which take only this module's forecast masks).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from wildfire.baseline import dataset as rd
from wildfire.baseline.infer import arrival_hours, elevation_channel, wind_channels
from wildfire.metrics.real import FireRollout

WIN = rd.WIN

# 6 burn hours per 24 wall hours -> 180 burn minutes per 12 wall hours. The
# generator's ``MINUTES_PER_STEP`` (180) and the product's 12 h step fix this
# ratio; tests pin the two constants against each other.
BURN_MINUTES_PER_WALL_HOUR = 15.0

# FBFM40 classes that cannot carry surface fire, plus 0 = no LANDFIRE fuel.
# The generator's landscape uses the same rule (mtt_baseline.NONBURNABLE plus
# its water fill); no-data counts as non-burnable.
NONBURNABLE_FUELS = frozenset({0, 91, 92, 93, 98, 99})

_THRESHOLD_COLUMNS = ("fire_id", "step", "window_origin_row", "window_origin_col",
                      "burn_minutes")
_CHAIN_THRESHOLD_COLUMNS = ("fire_id", "chain_start", "chain_len", "step_in_chain",
                            "burn_minutes")


class MttBaselineError(RuntimeError):
    """The baseline is missing or inconsistent with the real product."""


@dataclass
class MttBaseline:
    """Read-only accessor for one ``build_mtt_baseline.py`` output tree."""

    root: Path
    manifest: dict
    thresholds: pd.DataFrame
    chain_thresholds: pd.DataFrame = field(default_factory=pd.DataFrame)
    chain_mode: bool = False
    _arrivals: dict = field(default_factory=dict, repr=False)
    _chain_arrivals: dict = field(default_factory=dict, repr=False)

    # -- lookups ---------------------------------------------------------
    def entry(self, fire_id: str) -> dict:
        return (self.manifest.get("fires") or {}).get(str(fire_id), {})

    def fire_ids(self) -> list[str]:
        return sorted(str(f) for f in (self.manifest.get("fires") or {}))

    def simulated(self) -> list[str]:
        """Fires with a completed simulation (an arrival field to score).

        In chain mode a fire whose whole-fire ``runmtt`` failed is still
        scored: ``six_day`` reads the chain fields. ``full_life`` and the
        figures then fail for it and are skipped by their own error handling.
        """
        return [f for f in self.fire_ids()
                if self.entry(f).get("arrival_datagrid")
                or (self.chain_mode and bool(self.chain_starts(f)))]

    def chain_entry(self, fire_id: str, start: int) -> dict:
        """The manifest entry of one ``six_day`` chain ({} when absent)."""
        chains = self.entry(fire_id).get("chains") or {}
        return chains.get(str(int(start))) or {}

    def chain_starts(self, fire_id: str) -> list[int]:
        """Starts of the chains that produced an arrival field."""
        chains = self.entry(fire_id).get("chains") or {}
        return sorted(int(key) for key, entry in chains.items()
                      if (entry or {}).get("arrival_datagrid")
                      and (entry or {}).get("status") in ("ok", "cached"))

    def chain_arrival(self, fire_id: str, start: int) -> np.ndarray:
        """Arrival minutes on the chain's own frame, row 0 = south; -1 unburned."""
        fire_id, start = str(fire_id), int(start)
        key = (fire_id, start)
        if key in self._chain_arrivals:
            return self._chain_arrivals[key]
        entry = self.chain_entry(fire_id, start)
        if not entry.get("arrival_datagrid"):
            raise MttBaselineError(
                f"{fire_id}: manifest has no chain arrival_datagrid at start "
                f"{start}")
        # The tree layout is the contract; the recorded path is provenance.
        path = (self.root / "fires" / fire_id / "chains" / f"{start:03d}"
                / "arrival_datagrid.npz")
        if not path.exists():
            recorded = (entry.get("arrival_datagrid") or {}).get("path")
            candidate = Path(recorded) if recorded else None
            if candidate is None or not candidate.exists():
                raise MttBaselineError(f"{fire_id}@{start}: missing {path}")
            path = candidate
        with np.load(path) as data:
            arrival = np.asarray(data["arrival"], dtype=np.float32)
            orientation = (str(data["orientation"])
                           if "orientation" in data.files else "row0=south")
        if orientation != "row0=south":
            raise MttBaselineError(
                f"{fire_id}@{start}: chain arrival_datagrid orientation "
                f"{orientation!r} is not 'row0=south'; the chain frame is "
                "centre-addressed south-up")
        shape = entry.get("data") or {}
        expected = (shape.get("union_rows"), shape.get("union_cols"))
        if all(isinstance(v, int) for v in expected) and arrival.shape != expected:
            raise MttBaselineError(
                f"{fire_id}@{start}: chain arrival grid {arrival.shape} != "
                f"manifest union grid {expected}")
        self._chain_arrivals[key] = arrival
        return arrival

    def arrival(self, fire_id: str) -> np.ndarray:
        """Arrival minutes on the union grid, row 0 = south; -1 = unburned."""
        fire_id = str(fire_id)
        if fire_id in self._arrivals:
            return self._arrivals[fire_id]
        entry = self.entry(fire_id)
        if not entry.get("arrival_datagrid"):
            raise MttBaselineError(f"{fire_id}: manifest has no arrival_datagrid")
        # The tree layout is the contract; the manifest's path is provenance and
        # may be a Windows path from the box that generated the baseline.
        path = self.root / "fires" / fire_id / "arrival_datagrid.npz"
        if not path.exists():
            recorded = (entry.get("arrival_datagrid") or {}).get("path")
            candidate = Path(recorded) if recorded else None
            if candidate is None or not candidate.exists():
                raise MttBaselineError(f"{fire_id}: missing {path}")
            path = candidate
        with np.load(path) as data:
            arrival = np.asarray(data["arrival"], dtype=np.float32)
            orientation = (str(data["orientation"])
                           if "orientation" in data.files else "row0=south")
        if orientation != "row0=south":
            raise MttBaselineError(
                f"{fire_id}: arrival_datagrid orientation {orientation!r} is not "
                "'row0=south'; the product grid is centre-addressed south-up")
        data_shape = entry.get("data") or {}
        expected = (data_shape.get("union_rows"), data_shape.get("union_cols"))
        if all(isinstance(v, int) for v in expected) and arrival.shape != expected:
            raise MttBaselineError(
                f"{fire_id}: arrival grid {arrival.shape} != manifest union grid "
                f"{expected}")
        self._arrivals[fire_id] = arrival
        return arrival


def read_baseline(root: Path | str) -> MttBaseline:
    """Load ``manifest.json`` + ``sample_thresholds.csv`` from a baseline tree."""
    root = Path(root)
    manifest_path = root / "manifest.json"
    thresholds_path = root / "sample_thresholds.csv"
    for path in (manifest_path, thresholds_path):
        if not path.is_file():
            raise MttBaselineError(f"missing {path}")
    manifest = json.loads(manifest_path.read_text())
    thresholds = pd.read_csv(thresholds_path)
    missing = [c for c in _THRESHOLD_COLUMNS if c not in thresholds.columns]
    if missing:
        raise MttBaselineError(
            f"{thresholds_path} lacks columns {missing}; re-run the baseline "
            "generator")
    thresholds = thresholds.assign(fire_id=thresholds["fire_id"].astype(str),
                                   step=thresholds["step"].astype(int))
    chains = pd.DataFrame()
    chain_path = root / "chain_sample_thresholds.csv"
    if chain_path.is_file():
        chains = pd.read_csv(chain_path)
        missing = [c for c in _CHAIN_THRESHOLD_COLUMNS if c not in chains.columns]
        if missing:
            raise MttBaselineError(
                f"{chain_path} lacks columns {missing}; re-run build_mtt --chains")
        chains = chains.assign(
            fire_id=chains["fire_id"].astype(str),
            chain_start=chains["chain_start"].astype(int),
            chain_len=chains["chain_len"].astype(int),
            step_in_chain=chains["step_in_chain"].astype(int))
    return MttBaseline(root=root, manifest=manifest, thresholds=thresholds,
                       chain_thresholds=chains,
                       chain_mode=manifest.get("mode") == "chains")


def _steps_for(base: MttBaseline, fire_id: str) -> pd.DataFrame:
    rows = base.thresholds[base.thresholds["fire_id"] == str(fire_id)]
    if rows.empty:
        raise MttBaselineError(f"{fire_id}: no rows in sample_thresholds.csv")
    return rows.sort_values("step").reset_index(drop=True)


def _chain_steps_for(base: MttBaseline, fire_id: str,
                     start: int) -> pd.DataFrame:
    """The chain's own rows, one per step: ``step_in_chain`` 0..length-1."""
    table = base.chain_thresholds
    if table.empty or "chain_start" not in table.columns:
        raise MttBaselineError(
            f"{fire_id}@{start}: no chain threshold rows; rebuild with "
            "build_mtt --chains")
    rows = table[(table["fire_id"] == str(fire_id))
                 & (table["chain_start"] == int(start))]
    rows = rows.sort_values("step_in_chain").reset_index(drop=True)
    if rows.empty:
        raise MttBaselineError(
            f"{fire_id}@{start}: no chain threshold rows in "
            "chain_sample_thresholds.csv")
    length = int(rows["chain_len"].iloc[0])
    if len(rows) != length or rows["step_in_chain"].tolist() != list(range(length)):
        raise MttBaselineError(
            f"{fire_id}@{start}: chain threshold rows are not step_in_chain "
            f"0..{length - 1} ({len(rows)} rows)")
    return rows


def burn_minutes_to_wall_hours(minutes):
    """Burn-clock minutes -> wall-clock hours (the FEDS label clock)."""
    return np.asarray(minutes, dtype=float) / BURN_MINUTES_PER_WALL_HOUR


def nonburnable_mask(fuel) -> np.ndarray:
    """True where the fuel model cannot burn (including no-data cells)."""
    fuel = np.asarray(fuel, dtype=float)
    mask = ~np.isfinite(fuel) | np.isin(fuel, list(NONBURNABLE_FUELS))
    # ``np.isin`` on the NaN copy is False; the isfinite term covers it.
    return mask


def fuel_channel(store) -> int | None:
    """Local index of the ``fbfm_mode`` channel, or ``None`` when not loaded."""
    return store.channels.index("fbfm_mode") if "fbfm_mode" in store.channels \
        else None


def build_rollout(store, base: MttBaseline, fire_id: str, start=None,
                  length=None) -> FireRollout:
    """One fire's MTT-vs-real rollout, shaped like the learned baseline's.

    ``start``/``length`` select the chain: ``None`` uses the fire's full life
    (first real sample to its last), otherwise the chain is cut at sample
    ``start`` (``length`` steps, ``None`` = to the fire's end). With a
    ``--chains`` baseline a ``(start, length)`` window is scored on its own
    simulated chain; everything else reads the whole-fire field. Raises
    :class:`MttBaselineError` when the arrival field cannot be aligned to the
    chain (missing step row, grid/orientation mismatch, window outside the
    union grid, no simulated chain), and lets ``wildfire.baseline.dataset``
    errors through for fires the real product cannot chain.
    """
    fire_id = str(fire_id)
    if store.channels and store.channels[0] != "perimeter":
        raise MttBaselineError(
            "the store's first channel must be 'perimeter': wildfire.baseline.dataset "
            "reserves chain.x[:, 0] for the fire-state mask, so any other order "
            "makes every channel index (elev, wind, fuel) point one slot off")
    if start is None:
        chain = rd.build_full_life_chain(store, fire_id)
    else:
        chain = store.build_chain(fire_id, int(start), chain_len=length)
    # A chain mode baseline simulates every six_day window on that window's own
    # frame, so the window *is* the arrival field: no union-grid slice, and the
    # burn clock restarts at the chain start. full_life (length=None) and the
    # figures (start=None) keep reading the whole-fire run.
    in_chain = (base.chain_mode and start is not None and length is not None)
    if in_chain:
        entry = base.chain_entry(fire_id, chain.start)
        if not entry.get("arrival_datagrid"):
            raise MttBaselineError(
                f"{fire_id}: no simulated chain at start {chain.start}")
        window = base.chain_arrival(fire_id, chain.start)
        rows = _chain_steps_for(base, fire_id, chain.start)
        if len(rows) != chain.length:
            raise MttBaselineError(
                f"{fire_id}@{chain.start}: chain threshold rows cover "
                f"{len(rows)} steps but the chain has {chain.length}")
        burn_minutes = rows["burn_minutes"].astype(float).tolist()
        # Burned land does not unburn: the thresholds grow, so this is monotone.
        pred = [(window >= 0) & (window <= minutes)
                for minutes in burn_minutes]
    else:
        entry = base.entry(fire_id)
        rows = _steps_for(base, fire_id)
        start_rows = rows[rows["step"] == int(chain.start)]
        if len(start_rows) != 1:
            raise MttBaselineError(
                f"{fire_id}: sample_thresholds.csv has {len(start_rows)} rows "
                f"for the chain start step {chain.start}")
        start_row = start_rows.iloc[0]
        r = int(start_row["window_origin_row"])
        c = int(start_row["window_origin_col"])
        arrival = base.arrival(fire_id)
        if (r < 0 or c < 0 or r + WIN > arrival.shape[0]
                or c + WIN > arrival.shape[1]):
            raise MttBaselineError(
                f"{fire_id}: window ({r},{c})+{WIN} falls outside the arrival "
                f"grid {arrival.shape}")
        window = arrival[r:r + WIN, c:c + WIN]        # south-up, like the chain

        pred, burn_minutes = [], []
        for k in range(chain.length):
            step = int(chain.start) + k
            sel = rows[rows["step"] == step]
            if len(sel) != 1:
                raise MttBaselineError(
                    f"{fire_id}: no single threshold row for sample step {step}")
            minutes = float(sel.iloc[0]["burn_minutes"])
            burn_minutes.append(minutes)
            # Burned land does not unburn: the thresholds grow, monotone.
            pred.append((window >= 0) & (window <= minutes))

    # The arrival map uses the field itself (continuous), on the wall clock the
    # real label times use. Ignition cells are 0 min -> hour 0, matching
    # ``arrival_hours(..., seed=perim0)`` for the truth.
    pred_arrival_hours = np.full(window.shape, np.nan, dtype=np.float32)
    burned_cells = window >= 0
    pred_arrival_hours[burned_cells] = burn_minutes_to_wall_hours(
        window[burned_cells])

    row = store.fire_row(fire_id)
    wind = wind_channels(store)
    wind_u = wind_v = None
    if wind is not None:
        ui, vi = wind
        wind_u = np.nanmean(chain.x[:, ui], axis=0)
        wind_v = np.nanmean(chain.x[:, vi], axis=0)
    elev_idx = elevation_channel(store)
    elev = (chain.x[0, elev_idx] if elev_idx is not None
            else np.full((WIN, WIN), np.nan, dtype=np.float32))
    fuel_idx = fuel_channel(store)
    nonburnable = (nonburnable_mask(chain.x[0, fuel_idx])
                   if fuel_idx is not None else None)

    landscape = entry.get("landscape") or {}
    run = entry.get("run") or {}
    data = entry.get("data") or {}
    max_minutes = float(window[burned_cells].max()) if burned_cells.any() else 0.0
    meta = {
        "sim_minutes": data.get("sim_minutes"),
        "mtt_seconds": run.get("seconds"),
        "filled_fraction": landscape.get("filled_fraction"),
        "edge_burn_cells": entry.get("edge_burn_cells"),
        "arrival_minutes_max": max_minutes,
        "burn_minutes": burn_minutes,
        "nonburnable_cells": (int(nonburnable.sum())
                              if nonburnable is not None else None),
        "chain_start": int(chain.start) if in_chain else None,
        "chain_len": int(chain.length) if in_chain else None,
    }
    return FireRollout(
        fire_id=fire_id,
        name=str(row.get("name", fire_id)),
        year=rd._fire_year(fire_id),
        state=str(row.get("state", "")),
        county=str(row.get("county", "")),
        start_step=int(chain.start),
        n_steps=int(chain.length),
        pred=pred,
        truth=[m for m in chain.y],
        scored=[m for m in chain.scored],
        perim0=chain.perim0,
        extent_hours=np.asarray(chain.extent_hours, dtype=np.float32),
        t_hours=np.asarray(chain.t_hours, dtype=np.float32),
        pred_arrival_hours=pred_arrival_hours,
        truth_arrival_hours=arrival_hours(chain.y, chain.extent_hours,
                                          seed=chain.perim0),
        elev=elev,
        wind_u=wind_u,
        wind_v=wind_v,
        cell_deg=rd.CELL_DEG,
        cell_m=rd.CELL_M,
        pred_label="MTT",
        start_label="simulation",
        nonburnable=nonburnable,
        meta=meta,
    )
