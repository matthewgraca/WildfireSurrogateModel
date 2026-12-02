#!/usr/bin/env python3
"""eval_mtt_baseline - metrics and visualizations: MTT baseline vs the real data.

Scores the per-fire arrival fields produced by ``wildfire.runners.build_mtt``
against the real v5 wildfire product, and writes the same outputs the learned
baseline's ``eval_real.py`` does, so the two are directly comparable:

  * ``metrics.json``  - per-fire metrics, the set-wide summary, provenance; the
                        baseline's own manifest/timing travels along
  * ``per_fire.csv``  - one row per fire (same schema as ``eval_real.py``, plus
                        ``sim_minutes``, ``mtt_seconds``, ``filled_fraction``,
                        ``edge_burn_cells``); ``plot_duration_metrics.py`` reads
                        it unchanged
  * ``per_window.csv`` - one row per scored window (``six_day`` only)
  * ``fires/<name>_<id>/`` - the forecast-GIF suite of ``wildfire.viz.forecast``,
      drawn from the bundles the simulator is scored on::

        bundles/<fire_id>_s<start>.npz  raw inputs, start perimeter, truth and
                                        the MTT forecast of that chain
        <fire_id>_s<start>.gif          one chain: forecast vs observed, frame
                                        by frame (plus that last frame as .png)
        <fire_id>_all.gif               every chain as one animation (``--single``)

The chains, the cuts and the aggregation come from
``wildfire.baseline.evaluation``, so ``--eval-protocol six_day`` (independent
six-day windows, default) and ``--eval-protocol full_life`` mean here exactly
what they mean for the learned baseline.

This runner is also the bulk visualizer: ``--all-chains`` draws every protocol
chain of every selected fire (each window on its own simulated frame with a
chain-mode baseline), and ``--chain-start`` keeps a single chain start.

    # the whole test set (all simulated fires in the baseline manifest)
    python -m wildfire.runners.eval_mtt \
        --baseline-dir /mnt/wildfire/mtt-baseline \
        --real-data /mnt/wildfire/real-data/v5_wildfires_2026-10-08

    # one fire, every registered metric
    python -m wildfire.runners.eval_mtt --baseline-dir ... --real-data ... \
        --fire-id V5NRT_2026_2026_12818 --metrics all

    # every chain of the baseline as GIFs, no scoring, no per-chain GIFs
    python -m wildfire.runners.eval_mtt --baseline-dir ... --real-data ... \
        --output-dir /mnt/wildfire/mtt-baseline/viz/chains \
        --vis-only --all-chains --single
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from wildfire.metrics import real as rm  # noqa: E402
from wildfire.simulator import eval as mtt_eval  # noqa: E402
from wildfire.viz import bundles as bviz  # noqa: E402
from wildfire.baseline.dataset import RealDataStore  # noqa: E402
from wildfire.baseline.evaluation import (  # noqa: E402
    FULL_LIFE, PROTOCOLS, SIX_DAY, chain_cuts, score_windows)

_DEFAULT_METRICS = ",".join(rm.DEFAULT_METRICS)
# What the store must load: terrain for the figures, the wind the MTT sim used,
# and nothing else (the perimeter/labels come from the chain directly).
# "perimeter" must stay first: the dataset reserves chain.x[:, 0] for the fire
# state, and the remaining indices follow the product's channel order.
_CHANNELS = ("perimeter", "elev", "fbfm_mode", "wn_u10", "wn_v10")
_META_KEYS = ("sim_minutes", "mtt_seconds", "filled_fraction", "edge_burn_cells",
              "nonburnable_cells", "chain_start", "chain_len")


def _metric_names(spec):
    if spec in (None, "", "default"):
        return list(rm.DEFAULT_METRICS)
    if spec == "all":
        return rm.available_metrics()
    return [s.strip() for s in spec.split(",") if s.strip()]


def _slug(name, fire_id):
    keep = [c if (c.isalnum() or c in "-_") else "_" for c in str(name)]
    return f"{''.join(keep)}_{fire_id}"


def _print_summary(summary, names, label="MTT baseline summary"):
    print(f"\n=== {label} ===")
    print(f"{'metric':<22}{'mean':>10}{'median':>10}{'std':>10}"
          f"{'min':>10}{'max':>10}{'n':>6}")
    for name in names:
        s = summary.get(name)
        if not s:
            print(f"{name:<22}{'n/a':>10}")
            continue
        print(f"{name:<22}{s['mean']:>10.4f}{s['median']:>10.4f}"
              f"{s['std']:>10.4f}{s['min']:>10.4f}{s['max']:>10.4f}{s['n']:>6}")


def main(argv=None):
    p = argparse.ArgumentParser(
        description="score the MTT baseline against the real wildfire product")
    p.add_argument("--baseline-dir", default="/mnt/wildfire/mtt-baseline",
                   help="output of wildfire.runners.build_mtt")
    p.add_argument("--real-data",
                   default="/mnt/wildfire/real-data/v5_wildfires_2026-10-08",
                   help="real-data root (fires.csv, samples.csv, samples/)")
    p.add_argument("--output-dir", "--out", dest="output_dir",
                   help="default <baseline-dir>/eval")
    p.add_argument("--norm-stats",
                   help="z-score stats JSON (default: <real-data>/norm_cache)")
    p.add_argument("--data-cache",
                   help="optional decompressed mirror of samples/")
    p.add_argument("--split-key", default=None,
                   help="restrict to a frozen split key (default: every fire the "
                        "baseline simulated)")
    p.add_argument("--metrics", default=_DEFAULT_METRICS,
                   help=f"comma-separated metric names, or 'all' "
                        f"(default {_DEFAULT_METRICS})")
    p.add_argument("--num-visuals", type=int, default=5,
                   help="how many fires to draw figures for (0 = none)")
    p.add_argument("--all-chains", action="store_true",
                   help="draw every protocol chain of every selected fire")
    p.add_argument("--chain-start", type=int, default=None,
                   help="keep only this chain start for each selected fire")
    p.add_argument("--single", action="store_true",
                   help="one combined animation per fire instead of one GIF "
                        "per chain")
    p.add_argument("--fire-id", help="visualize (and score) one specific fire")
    p.add_argument("--max-fires", type=int, default=None,
                   help="score only the first N fires (debug)")
    p.add_argument("--metrics-only", action="store_true")
    p.add_argument("--vis-only", action="store_true")
    p.add_argument("--eval-protocol", choices=PROTOCOLS, default=SIX_DAY,
                   help="six_day = independent 6-day windows (default); "
                        "full_life = one chain per fire")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    baseline_dir = Path(args.baseline_dir).resolve()
    real_data = Path(args.real_data).resolve()
    out_dir = Path(args.output_dir) if args.output_dir else baseline_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    metric_names = _metric_names(args.metrics)

    base = mtt_eval.read_baseline(baseline_dir)
    # fbfm_mode ships without normalization statistics, and the evaluation never
    # normalizes anything, so the stats are not loaded at all.
    store = RealDataStore(real_data, channels=list(_CHANNELS),
                          norm_stats=args.norm_stats,
                          arrays_cache=args.data_cache,
                          load_norm_stats=False)
    print(f"baseline:   {baseline_dir} ({len(base.simulated())} simulated fires)")
    print(f"real data:  {real_data}")
    print(store.describe())
    print(f"metrics:    {metric_names}")

    fire_ids = base.simulated()
    if args.split_key:
        allowed = {str(f) for f in store.split_fires(args.split_key)}
        fire_ids = [f for f in fire_ids if f in allowed]
    if args.fire_id:
        fire_ids = [f for f in fire_ids if f == str(args.fire_id)]
        if not fire_ids:
            raise SystemExit(f"{args.fire_id} is not a simulated fire in the "
                             f"baseline ({args.split_key or 'all fires'})")
    if args.max_fires is not None:
        fire_ids = fire_ids[:args.max_fires]
    if not fire_ids:
        raise SystemExit("no simulated fires to score")
    print(f"scoring {len(fire_ids)} fires")

    # --- metrics ----------------------------------------------------------
    skipped_windows = {}

    def score_fire(fire_id):
        """The protocol's window rollouts for one fire, in start order."""
        scored = []
        for start, length in chain_cuts(store, fire_id, args.eval_protocol):
            try:
                scored.append((start, mtt_eval.build_rollout(
                    store, base, fire_id, start=start, length=length)))
            except mtt_eval.MttBaselineError as exc:
                # A chain with no simulation (or an unusable one) costs only
                # that window; the fire's other windows still score.
                if not base.chain_mode:
                    raise
                skipped_windows[f"{fire_id}@{int(start)}"] = (
                    f"{type(exc).__name__}: {exc}")
        return scored

    window_rollouts, windows_by_fire, window_entries = {}, {}, []
    per_window, per_fire, summary, summary_per_fire = {}, {}, {}, {}
    skipped = {}
    if not args.vis_only:
        for fire_id in tqdm(fire_ids, desc="Score", unit="fire"):
            try:
                scored = score_fire(fire_id)
            except Exception as exc:  # noqa: BLE001 - one fire must not abort
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                # The reason is recorded in metrics.json so it stays auditable.
                skipped[fire_id] = f"{type(exc).__name__}: {exc}"
                continue
            if not scored:
                skipped[fire_id] = f"no {args.eval_protocol} window"
                continue
            for start, rollout in scored:
                window_rollouts[(fire_id, start)] = rollout
                windows_by_fire.setdefault(fire_id, []).append((start, rollout))
                window_entries.append((fire_id, start, rollout))
        result = (score_windows(window_entries, metric_names)
                  if window_entries else {})
        per_window = result.get("per_window", {})
        per_fire = result.get("per_fire", {})
        summary = result.get("summary", {})
        summary_per_fire = result.get("summary_per_fire", {})
    else:
        print("skipping metrics (--vis-only)")

    if per_window:
        _print_summary(summary, metric_names)
    if summary_per_fire and args.eval_protocol == SIX_DAY:
        _print_summary(summary_per_fire, metric_names, "per-fire means")
    if skipped:
        print(f"skipped {len(skipped)} fires: "
              f"{', '.join(f'{k} ({v})' for k, v in list(skipped.items())[:3])}"
              f"{' ...' if len(skipped) > 3 else ''}")
    if skipped_windows:
        print(f"skipped {len(skipped_windows)} windows: "
              f"{', '.join(list(skipped_windows)[:3])}"
              f"{' ...' if len(skipped_windows) > 3 else ''}")

    # --- figures ----------------------------------------------------------
    drawn = []
    if args.fire_id:
        vis_fires = list(fire_ids)
    elif args.metrics_only:
        vis_fires = []
    elif args.all_chains:
        vis_fires = list(fire_ids)
    elif args.num_visuals:
        pool = sorted(per_fire) or sorted(fire_ids)
        vis_fires = sorted(random.Random(args.seed).sample(
            pool, min(args.num_visuals, len(pool))))
    else:
        vis_fires = []

    if vis_fires:
        missing = bviz.missing_channels(real_data)
        if missing:
            print(f"skipping figures: {real_data} lacks channels {missing}")
            vis_fires = []

    written = []
    per_fire_extra = {}
    for fire_id in vis_fires:
        cuts = chain_cuts(store, fire_id, args.eval_protocol)
        if args.chain_start is not None:
            cuts = [(s, length) for s, length in cuts
                    if s == args.chain_start]
            if not cuts:
                print(f"  skip figure {fire_id}: no {args.eval_protocol} chain "
                      f"at start {args.chain_start}")
                continue
        rollouts = []
        try:
            for start, length in cuts:
                rollout = window_rollouts.get((fire_id, start))
                if rollout is None:
                    try:
                        rollout = mtt_eval.build_rollout(
                            store, base, fire_id, start=start, length=length)
                    except mtt_eval.MttBaselineError as exc:
                        # One unusable chain costs only that window.
                        print(f"  skip figure {fire_id}@{start}: "
                              f"{type(exc).__name__}: {exc}")
                        continue
                rollouts.append(rollout)
        except Exception as exc:  # noqa: BLE001 - reported, not fatal
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            print(f"  skip figure {fire_id}: {type(exc).__name__}: {exc}")
            continue
        if not rollouts:
            continue
        if fire_id not in per_fire:
            extra = score_windows(
                [(fire_id, r.start_step, r) for r in rollouts], metric_names)
            if str(fire_id) in extra["per_fire"]:
                per_fire_extra[fire_id] = extra["per_fire"][str(fire_id)]
        fig_dir = out_dir / "fires" / _slug(rollouts[0].name, fire_id)
        rendered = bviz.render_rollouts(real_data, rollouts, fig_dir,
                                        single=args.single)
        written.append({
            "fire_id": fire_id, "dir": str(fig_dir),
            "bundles": [str(p) for p in rendered["bundles"]],
            "gifs": [str(p) for p in rendered["gifs"]],
            "animation": (str(rendered["animation"])
                          if rendered["animation"] else None),
        })
        drawn.append(fire_id)
        print(f"  figures: {fig_dir}")

    # --- dump -------------------------------------------------------------
    params = (base.manifest.get("params") or {})
    payload = {
        "baseline_dir": str(baseline_dir),
        "baseline_generated": base.manifest.get("generated"),
        "real_data": str(real_data),
        "split_key": args.split_key,
        "metrics": metric_names,
        "mtt_params": params.get("mtt"),
        "eval_protocol": args.eval_protocol,
        "baseline_mode": "chains" if base.chain_mode else "full_fire",
        "n_fires": len(per_fire),
        "n_windows": len(per_window),
        "summary": summary,
        "summary_per_fire": summary_per_fire,
        "per_fire": per_fire,
        "per_window": per_window if args.eval_protocol == SIX_DAY else {},
        "skipped": skipped,
        "skipped_windows": skipped_windows,
        "visualized": drawn,
        "per_fire_extra": per_fire_extra,
        "figures": written,
        "arrival_clock": {
            "pred": "MTT arrival minutes / "
                    f"{mtt_eval.BURN_MINUTES_PER_WALL_HOUR:g} -> wall hours",
            "truth": "FEDS label times (wall hours since the chain start)",
        },
    }
    if per_fire:
        metrics_path = out_dir / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(payload, f, indent=2)
        keys = ["fire_id", "name", "year", "state", "county", "start_step",
                "n_steps", "n_windows", "seed_cells", "real_cells",
                "pred_cells", *_META_KEYS, *metric_names]
        csv_path = out_dir / "per_fire.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for fire_id, m in per_fire.items():
                start, rollout = min(windows_by_fire[fire_id],
                                     key=lambda win: win[0])
                w.writerow({
                    "fire_id": fire_id, "name": rollout.name,
                    "year": rollout.year, "state": rollout.state,
                    "county": rollout.county, "start_step": start,
                    "n_steps": (rollout.n_steps
                                if args.eval_protocol == FULL_LIFE
                                else store.n_samples(fire_id)),
                    "n_windows": len(windows_by_fire[fire_id]),
                    "seed_cells": rollout.seed_cells,
                    "real_cells": rollout.n_cells,
                    "pred_cells": rollout.pred_cells,
                    **{k: rollout.meta.get(k) for k in _META_KEYS},
                    **m,
                })
        print(f"\nwrote {metrics_path}")
        print(f"wrote {csv_path}")
        if args.eval_protocol == SIX_DAY:
            window_csv = out_dir / "per_window.csv"
            window_keys = ["fire_id", "name", "year", "state", "county",
                           "window_start", "window_len", "seed_cells",
                           "real_cells", "pred_cells", *_META_KEYS,
                           *metric_names]
            with open(window_csv, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=window_keys,
                                   extrasaction="ignore")
                w.writeheader()
                for (fire_id, start), rollout in sorted(window_rollouts.items()):
                    m = per_window.get(f"{fire_id}@{int(start)}")
                    if m is None:
                        continue
                    w.writerow({
                        "fire_id": fire_id, "name": rollout.name,
                        "year": rollout.year, "state": rollout.state,
                        "county": rollout.county, "window_start": start,
                        "window_len": rollout.n_steps,
                        "seed_cells": rollout.seed_cells,
                        "real_cells": rollout.n_cells,
                        "pred_cells": rollout.pred_cells,
                        **{k: rollout.meta.get(k) for k in _META_KEYS},
                        **m,
                    })
            print(f"wrote {window_csv}")
        print(f"figures: {out_dir / 'fires'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
