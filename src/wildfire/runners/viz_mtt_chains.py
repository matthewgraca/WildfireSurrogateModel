#!/usr/bin/env python3
"""viz_mtt_chains - the simulated six-day chains as forecast-vs-observed GIFs.

``build_mtt --chains`` simulates every six-day window of a fire on that
window's own 135x135 frame and records, per window, the arrival field and the
burn clock it was simulated to (``chain_sample_thresholds.csv``). This runner
turns each window into the same bundle the learned model's visualizer takes
(raw inputs, start perimeter, running truth, forecast masks) and renders it with
``wildfire.viz.forecast``, so MTT and a model trained on six-day chains are
compared frame for frame.

    # every fire with a simulated chain, one GIF per chain
    python -m wildfire.runners.viz_mtt_chains --baseline-dir /mnt/wildfire/mtt-baseline

    # one fire as a single animation over all of its chains
    python -m wildfire.runners.viz_mtt_chains --fire-id V5_2025_2025_187 --single

The forecast of a chain is its own arrival field thresholded at the chain's
recorded ``burn_minutes`` -- exactly what ``wildfire.simulator.eval`` scores, so
the picture and the metrics cannot disagree. The bundles are written beside the
GIFs (``<out>/bundles/``), so a model's forecast for the same chains can be
dropped into the same renderer later.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from wildfire.baseline import rollout as chain_ops
from wildfire.simulator import eval as mtt_eval
from wildfire.viz import bundles as bviz
from wildfire.viz import forecast as fviz

SIDE = 135
REQUIRED = frozenset({
    "perimeter", "frp", "n_detections", "elev", "fbfm_nonburnable",
    "fbfm_mode", "lc_water_barren", "wn_u10", "wn_v10", "rh2", "cc", "wfpi",
})


def _name_map(real_data) -> dict[str, str]:
    """``fire_id -> name`` from the real product's ``fires.csv``."""
    path = Path(real_data) / "fires.csv"
    if not path.is_file():
        return {}
    fires = pd.read_csv(path)
    if not {"fire_id", "name"}.issubset(fires.columns):
        return {}
    return {str(f): str(n) for f, n in zip(fires["fire_id"], fires["name"])}


def _chain_rows(base, fire_id, start) -> pd.DataFrame:
    """The chain's threshold rows, one per step, checked against ``chain_len``."""
    table = base.chain_thresholds
    if table.empty:
        raise SystemExit(f"{fire_id}@{start}: no chain threshold rows; "
                         "rebuild with build_mtt --chains")
    rows = table[(table["fire_id"] == str(fire_id))
                 & (table["chain_start"] == int(start))]
    rows = rows.sort_values("step_in_chain").reset_index(drop=True)
    if rows.empty:
        raise SystemExit(f"{fire_id}@{start}: no chain threshold rows; "
                         "rebuild with build_mtt --chains")
    length = int(rows["chain_len"].iloc[0])
    if len(rows) != length or rows["step_in_chain"].tolist() != list(range(length)):
        raise SystemExit(
            f"{fire_id}@{start}: chain threshold rows are not step_in_chain "
            f"0..{length - 1} ({len(rows)} rows); rebuild with "
            "build_mtt --chains")
    return rows


def _forecast_masks(base, fire_id, start) -> tuple[np.ndarray, int]:
    """``(masks, length)``: the chain's arrival field at its own burn thresholds.

    The thresholds are the tree's ``burn_minutes``, never an assumed 12h clock,
    and the comparison is the one ``eval.build_rollout`` scores: a cell is
    forecast burned once its arrival minutes are at or below the threshold.
    """
    rows = _chain_rows(base, fire_id, start)
    arrival = base.chain_arrival(fire_id, start)
    if arrival.shape != (SIDE, SIDE):
        raise SystemExit(f"{fire_id}@{start}: chain arrival grid "
                         f"{arrival.shape} != {(SIDE, SIDE)}")
    masks = np.stack([(arrival >= 0) & (arrival <= float(m))
                      for m in rows["burn_minutes"]], axis=0).astype(bool)
    return masks, int(rows["chain_len"].iloc[0])


def render_fire(base, real_data, fire_id, out_dir, *, single=False, chain_starts=None, name=None) -> list[Path]:
    """Write the fire's chain bundles and their GIFs; return the written paths."""
    fire_id = str(fire_id)
    starts = sorted(int(s) for s in (chain_starts or base.chain_starts(fire_id)))
    if not starts:
        raise SystemExit(f"{fire_id}: no simulated chains; rebuild with "
                         "build_mtt --chains")
    missing = sorted(REQUIRED - set(chain_ops.channel_names(real_data)))
    if missing:
        raise SystemExit(f"{fire_id}: the real data lacks channels {missing}; "
                         "the bundle needs every field the renderer draws")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundles_dir = out_dir / "bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)

    written = []
    for start in starts:
        masks, length = _forecast_masks(base, fire_id, start)
        cd = chain_ops.chain_data(chain_ops.Chain(fire_id, start, length),
                                  real_data, Path(real_data) / "canvas")
        bundle = bundles_dir / f"{fire_id}_s{start:02d}.npz"
        chain_ops.save_bundle(bundle, cd, masks, name or fire_id)
        if not single:
            written.append(fviz.fire_gif(bundle, out_dir / f"{fire_id}_s{start:02d}.gif"))

    if single:
        written.append(bviz.render_sequence(
            [bundles_dir / f"{fire_id}_s{start:02d}.npz" for start in starts],
            out_dir / f"{fire_id}_all.gif"))
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline-dir", default="/mnt/wildfire/mtt-baseline")
    ap.add_argument("--real-data", default="/mnt/wildfire/real-data/v5_wildfires_2026-10-08")
    ap.add_argument("--out", default=None,
                    help="default <baseline-dir>/viz/chains")
    ap.add_argument("--fire-id", nargs="+", default=None,
                    help="default every fire with a simulated chain")
    ap.add_argument("--chain-start", type=int, default=None,
                    help="one chain start; default every chain of each fire")
    ap.add_argument("--single", action="store_true",
                    help="one animation over the fire's chains, no per-chain GIF")
    ap.add_argument("--max-fires", type=int, default=None)
    args = ap.parse_args(argv)

    base = mtt_eval.read_baseline(args.baseline_dir)
    if not base.chain_mode or base.chain_thresholds.empty:
        raise SystemExit(f"{args.baseline_dir} is not a chain-mode tree; "
                         "rebuild with build_mtt --chains")
    out_dir = Path(args.out) if args.out else Path(args.baseline_dir) / "viz" / "chains"
    fires = ([str(f) for f in args.fire_id] if args.fire_id
             else [f for f in base.fire_ids() if base.chain_starts(f)])
    fires = sorted(fires)
    if args.max_fires is not None:
        fires = fires[:args.max_fires]
    if not fires:
        raise SystemExit("no simulated chains in this baseline")
    names = _name_map(args.real_data)

    for fire_id in fires:
        starts = ([args.chain_start] if args.chain_start is not None
                  else base.chain_starts(fire_id))
        if args.chain_start is not None and args.chain_start not in base.chain_starts(fire_id):
            raise SystemExit(f"{fire_id}@{args.chain_start}: no simulated chain")
        name = names.get(fire_id, fire_id)
        print(f"fire {fire_id} ({name}): {len(starts)} chains")
        for path in render_fire(base, args.real_data, fire_id, out_dir,
                                single=args.single, chain_starts=starts,
                                name=name):
            print(f"  wrote {path}")
    print(f"outputs {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
