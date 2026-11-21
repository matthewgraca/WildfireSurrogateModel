#!/usr/bin/env python3
"""eval_mtt_baseline - metrics and visualizations: MTT baseline vs the real data.

Scores the per-fire arrival fields produced by ``scripts/build_mtt_baseline.py``
against the real v5 wildfire product, and writes the same outputs the learned
baseline's ``eval_real.py`` does, so the two are directly comparable:

  * ``metrics.json``  - per-fire metrics, the set-wide summary, provenance; the
                        baseline's own manifest/timing travels along
  * ``per_fire.csv``  - one row per fire (same schema as ``eval_real.py``, plus
                        ``sim_minutes``, ``mtt_seconds``, ``filled_fraction``,
                        ``edge_burn_cells``); ``plot_duration_metrics.py`` reads
                        it unchanged
  * ``fires/<fire>_<id>/`` - three figures per drawn fire:
      ``final_arrival_comparison.png``  real vs MTT arrival time over terrain,
      ``wind_coherence.png``            the same with the MTT input wind quiver,
      ``direct_comparison.png``         final footprints: TP / FP / FN / seed

    # the whole test set (all simulated fires in the baseline manifest)
    python scripts/eval_mtt_baseline.py \
        --baseline-dir /mnt/wildfire/mtt-baseline \
        --real-data /mnt/wildfire/real-data/v5_wildfires_2026-10-08

    # one fire, every registered metric
    python scripts/eval_mtt_baseline.py --baseline-dir ... --real-data ... \
        --fire-id V5NRT_2026_2026_12818 --metrics all
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from finetune import metrics as rm  # noqa: E402
from finetune import mtt_eval  # noqa: E402
from finetune import viz as rv  # noqa: E402
from finetune.dataset import RealDataStore  # noqa: E402

_DEFAULT_METRICS = ",".join(rm.DEFAULT_METRICS)
# What the store must load: terrain for the figures, the wind the MTT sim used,
# and nothing else (the perimeter/labels come from the chain directly).
# "perimeter" must stay first: the dataset reserves chain.x[:, 0] for the fire
# state, and the remaining indices follow the product's channel order.
_CHANNELS = ("perimeter", "elev", "fbfm_mode", "wn_u10", "wn_v10")
_META_KEYS = ("sim_minutes", "mtt_seconds", "filled_fraction", "edge_burn_cells",
              "nonburnable_cells")


def _metric_names(spec):
    if spec in (None, "", "default"):
        return list(rm.DEFAULT_METRICS)
    if spec == "all":
        return rm.available_metrics()
    return [s.strip() for s in spec.split(",") if s.strip()]


def _slug(name, fire_id):
    keep = [c if (c.isalnum() or c in "-_") else "_" for c in str(name)]
    return f"{''.join(keep)}_{fire_id}"


def _print_summary(summary, names):
    print("\n=== MTT baseline summary ===")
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
                   help="output of scripts/build_mtt_baseline.py")
    p.add_argument("--real-data",
                   default="/mnt/wildfire/real-data/v5_wildfires_2026-10-08",
                   help="real-data root (fires.csv, samples.csv, samples/)")
    p.add_argument("--output-dir",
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
    p.add_argument("--fire-id", help="visualize (and score) one specific fire")
    p.add_argument("--max-fires", type=int, default=None,
                   help="score only the first N fires (debug)")
    p.add_argument("--metrics-only", action="store_true")
    p.add_argument("--vis-only", action="store_true")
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
    rollouts, per_fire, skipped = {}, {}, {}
    if not args.vis_only:
        for fire_id in tqdm(fire_ids, desc="Score", unit="fire"):
            try:
                rollout = mtt_eval.build_rollout(store, base, fire_id)
            except Exception as exc:  # noqa: BLE001 - one fire must not abort
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                # The reason is recorded in metrics.json so it stays auditable.
                skipped[fire_id] = f"{type(exc).__name__}: {exc}"
                continue
            rollouts[fire_id] = rollout
            per_fire[fire_id] = rm.compute_metrics(rollout, metric_names)
    else:
        print("skipping metrics (--vis-only)")

    summary = rm.aggregate(per_fire) if per_fire else {}
    if per_fire:
        _print_summary(summary, metric_names)
    if skipped:
        print(f"skipped {len(skipped)} fires: "
              f"{', '.join(f'{k} ({v})' for k, v in list(skipped.items())[:3])}"
              f"{' ...' if len(skipped) > 3 else ''}")

    # --- figures ----------------------------------------------------------
    drawn = []
    if args.fire_id:
        vis_fires = list(fire_ids)
    elif args.num_visuals and not args.metrics_only:
        pool = sorted(rollouts) or sorted(fire_ids)
        vis_fires = sorted(random.Random(args.seed).sample(
            pool, min(args.num_visuals, len(pool))))
    else:
        vis_fires = []

    written = []
    for fire_id in vis_fires:
        rollout = rollouts.get(fire_id)
        if rollout is None:
            try:
                rollout = mtt_eval.build_rollout(store, base, fire_id)
            except Exception as exc:  # noqa: BLE001 - reported, not fatal
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                print(f"  skip figure {fire_id}: {type(exc).__name__}: {exc}")
                continue
            rollouts[fire_id] = rollout
        metrics = per_fire.get(fire_id)
        if metrics is None:
            metrics = rm.compute_metrics(rollout, metric_names)
            per_fire.setdefault(fire_id, metrics)
        subtitle = "   ".join(f"{k}={metrics[k]:.3f}" for k in metric_names
                              if k in metrics)
        fig_dir = out_dir / "fires" / _slug(rollout.name, fire_id)
        paths = {
            "final_arrival_comparison.png": rv.render_final_arrival_comparison(
                rollout, fig_dir / "final_arrival_comparison.png", subtitle),
            "wind_coherence.png": rv.render_wind_coherence(
                rollout, fig_dir / "wind_coherence.png", subtitle),
            "direct_comparison.png": rv.render_direct_comparison(
                rollout, fig_dir / "direct_comparison.png", subtitle),
        }
        written.append({"fire_id": fire_id, "dir": str(fig_dir), **paths})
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
        "n_fires": len(per_fire),
        "summary": summary,
        "per_fire": per_fire,
        "skipped": skipped,
        "visualized": drawn,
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
                "n_steps", "seed_cells", "real_cells", "pred_cells",
                *_META_KEYS, *metric_names]
        csv_path = out_dir / "per_fire.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for fire_id, m in per_fire.items():
                rollout = rollouts[fire_id]
                w.writerow({
                    "fire_id": fire_id, "name": rollout.name,
                    "year": rollout.year, "state": rollout.state,
                    "county": rollout.county, "start_step": rollout.start_step,
                    "n_steps": rollout.n_steps, "seed_cells": rollout.seed_cells,
                    "real_cells": rollout.n_cells,
                    "pred_cells": rollout.pred_cells,
                    **{k: rollout.meta.get(k) for k in _META_KEYS},
                    **m,
                })
        print(f"\nwrote {metrics_path}")
        print(f"wrote {csv_path}")
        print(f"figures: {out_dir / 'fires'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
