#!/usr/bin/env python3
"""eval_real - metrics and visualizations for the real-data baseline.

Validation flow: the frozen ``val`` split is the input and every fire is rolled
forward autoregressively (``wildfire.baseline.infer.rollout_fire``) from canvas
chains cut at a fixed window (``wildfire.baseline.rollout``). Two protocols
(``wildfire.baseline.evaluation``, ``--eval-protocol``):

  * ``six_day`` (default) - independent six-day windows at samples 0, 12, 24,
    ...; every window is a forecast issued from an observed perimeter, so it
    cannot read the fire's later direction. This is the overall number.
  * ``full_life`` - one chain per fire, from its first real sample to its last,
    for a per-fire trajectory.

Metrics are computed per window and averaged per fire, so both protocols report
the same columns.

Metrics (modular: see ``wildfire.metrics.real``, add one with ``register_metric``).
Reported by default:

  * ``final_iou``       - the final model footprint vs the fire's final burned
                          footprint (every perimeter unioned to the last step),
  * ``avg_step_iou``    - mean per-step IoU, i.e. step-by-step spread quality,
  * ``precision_final`` - of the cells called burned at the end, the fraction
                          that really burned (drops when the predicted union
                          runs away),
  * ``recall_final``    - of the cells that really burned, the fraction found
                          (stays high under that same saturation).

All four are recorded per fire and averaged over the validation set; the
precision/recall pair is what makes a low ``final_iou`` interpretable. Other
registered metrics (dice, arrival MAE, persistence baseline, ...) are opt-in
with ``--metrics name,name`` or ``--metrics all``.

Figures: the forecast-GIF suite of ``wildfire.viz.forecast``, one directory per
fire, drawn from the same bundles a model would be scored on::

  <out>/fires/<name>_<fire_id>/
    bundles/<fire_id>_s<start>.npz   raw inputs, start perimeter, truth, forecast
    <fire_id>_s<start>.gif           one chain: forecast vs observed, frame by frame
    <fire_id>_s<start>.png           that chain's last frame
    <fire_id>_all.gif                every chain as one animation (``--single``)

The bundles carry the chain's raw canvas fields, so the figure shows what the
model was given, not a re-normalized view. A real product missing any field the
renderer draws (``wildfire.viz.bundles.REQUIRED_CHANNELS``) skips the figures and
still writes the metrics.

Fires are a seeded sample (``--num-visuals``, default 5), one named fire, or
every selected fire (``--all-fires``), which is ``eval_mtt``'s ``--all-chains``.

    # whole validation set, 5 figures, default metrics
    python -m wildfire.runners.eval_baseline --run-dir /mnt/wildfire/surrogate-model/real-baseline \
        --real-data /mnt/wildfire/real-data/v5_wildfires_2026-10-08

    # every fire of the split, one animation each
    python -m wildfire.runners.eval_baseline --run-dir ... --real-data ... \
        --all-fires --single

    # one specific fire as a single animation, extra metrics
    python -m wildfire.runners.eval_baseline --run-dir ... --real-data ... \
        --fire-name "Camp" --year 2020 --metrics all --single
"""

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

from wildfire.metrics import real as rm
from wildfire.viz import bundles as bviz
from wildfire.baseline.dataset import RealDataStore
from wildfire.baseline.evaluation import (FULL_LIFE, PROTOCOLS, SIX_DAY,
                                          chain_cuts, score_windows)
from wildfire.baseline.infer import build_model, chain_rollout

_DEFAULT_METRICS = ",".join(rm.DEFAULT_METRICS)


def _load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _resolve_config(args):
    """Config from the run directory (preferred) or an explicit file."""
    candidates = []
    if args.run_dir:
        candidates.append(Path(args.run_dir) / "config.resolved.yaml")
    if args.config:
        candidates.append(Path(args.config))
    for path in candidates:
        if path.is_file():
            return _load_yaml(path), path
    raise SystemExit("no config found; pass --run-dir (with a trained run) or "
                     "--config")


def _resolve_checkpoint(args, cfg):
    if args.checkpoint:
        return Path(args.checkpoint)
    run_dir = args.run_dir or cfg.get("output_dir")
    if not run_dir:
        raise SystemExit("pass --checkpoint or --run-dir")
    ckpt_dir = Path(run_dir) / "checkpoints"
    files = sorted(ckpt_dir.glob("best-model-*.pt"))

    def val_loss(p):
        try:
            return float(p.stem.split("-")[-1])
        except ValueError:
            return float("inf")

    if not files:
        raise SystemExit(f"no checkpoints in {ckpt_dir}")
    return min(files, key=val_loss)


def _metric_names(spec):
    if spec in (None, "", "default"):
        return list(rm.DEFAULT_METRICS)
    if spec == "all":
        return rm.available_metrics()
    return [s.strip() for s in spec.split(",") if s.strip()]


def _slug(name, fire_id):
    keep = [c if (c.isalnum() or c in "-_") else "_" for c in str(name)]
    return f"{''.join(keep)}_{fire_id}"


def _print_summary(summary, names, label="validation summary"):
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


def make_deterministic(device):
    """Pin evaluation to bit-reproducible kernels.

    Reported metrics are measurements: two invocations of the same checkpoint on
    the same data must agree exactly. They do not by default. cuDNN's
    ``benchmark`` autotuning picks a convolution algorithm by timing, and that
    choice varies between processes; with output probabilities sitting within
    float noise of the 0.5 mask threshold, a few cells flip, and a single fire's
    IoU moves by ~1 pp (measured: 43 of 109 val fires, up to ±153 cells,
    per-fire IoU up to 0.014 — while the set-wide mean moves only 4e-4).

    Training deliberately keeps ``benchmark`` on: it is a speed win there, and
    training runs are not claimed to be bit-reproducible anyway.
    """
    if device.type != "cuda":
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def main(argv=None):
    p = argparse.ArgumentParser(description="real-data baseline evaluation")
    p.add_argument("--run-dir", help="trained run directory (checkpoints + config)")
    p.add_argument("--checkpoint", help="explicit checkpoint path")
    p.add_argument("--config", help="explicit config (used with --checkpoint)")
    p.add_argument("--real-data", help="override the real-data root")
    p.add_argument("--data-cache", help="decompressed .npy sample cache "
                                       "(default: from the run's config)")
    p.add_argument("--output-dir", help="default <run-dir>/real_eval")
    p.add_argument("--split-key", default="val",
                   help="frozen split to score ('val' default, or 'all')")
    p.add_argument("--metrics", default=_DEFAULT_METRICS,
                   help=f"comma-separated metric names, or 'all' "
                        f"(default {_DEFAULT_METRICS})")
    p.add_argument("--num-visuals", type=int, default=5,
                   help="how many fires to draw figures for (0 = none)")
    p.add_argument("--all-fires", action="store_true",
                   help="draw every selected fire, not just the --num-visuals "
                        "sample")
    p.add_argument("--single", action="store_true",
                   help="one combined animation per fire instead of one GIF "
                        "per chain")
    p.add_argument("--fire-id", help="visualize a specific real-data fire id")
    p.add_argument("--fire-name", help="fire name to visualize")
    p.add_argument("--year", type=int, help="year paired with --fire-name")
    p.add_argument("--max-fires", type=int, default=None,
                   help="score only the first N fires (debug)")
    p.add_argument("--metrics-only", action="store_true")
    p.add_argument("--vis-only", action="store_true")
    p.add_argument("--eval-protocol", choices=PROTOCOLS, default=SIX_DAY,
                   help="six_day = independent 6-day windows (default); "
                        "full_life = one chain per fire")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    cfg, cfg_path = _resolve_config(args)
    real_data = args.real_data or cfg.get("real_data")
    if not real_data:
        p.error("--real-data or `real_data` in the config is required")

    device = torch.device(args.device or
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    make_deterministic(device)
    checkpoint = _resolve_checkpoint(args, cfg)
    out_dir = Path(args.output_dir) if args.output_dir else (
        (Path(args.run_dir) if args.run_dir else Path.cwd()) / "real_eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    metric_names = _metric_names(args.metrics)

    store = RealDataStore(real_data, channels=cfg.get("data_channels"),
                          norm_stats=cfg.get("norm_stats"),
                          arrays_cache=args.data_cache or cfg.get("data_cache"))
    model = build_model(store, cfg.get("model_channels"))
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state["model"] if "model" in state else state)
    model.to(device).eval()
    print(f"config:     {cfg_path}")
    print(f"checkpoint: {checkpoint} (epoch {state.get('epoch', '?')})")
    print(f"{store.describe()}")
    print(f"device: {device}   metrics: {metric_names}")

    all_fire_ids = [str(f) for f in store.fires["fire_id"]]
    if args.split_key == "all":
        fire_ids = all_fire_ids
    else:
        fire_ids = store.split_fires(args.split_key)
    if args.max_fires is not None:
        fire_ids = fire_ids[:args.max_fires]
    print(f"scoring {len(fire_ids)} fires from split {args.split_key!r}")

    # --- inference + metrics ---------------------------------------------
    def score_fire(fire_id):
        """The protocol's window rollouts for one fire, in start order."""
        return [(start, chain_rollout(model, store, fire_id, start, length,
                                      device=device))
                for start, length in chain_cuts(store, fire_id,
                                                args.eval_protocol)]

    window_rollouts, windows_by_fire, window_entries = {}, {}, []
    per_window, per_fire, summary, summary_per_fire = {}, {}, {}, {}
    skipped = []
    if not args.vis_only:
        for fire_id in tqdm(fire_ids, desc="Rollouts", unit="fire"):
            try:
                scored = score_fire(fire_id)
            except Exception as exc:  # noqa: BLE001 - one fire must not abort
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                # The reason is recorded in metrics.json so it stays auditable.
                skipped.append(f"{fire_id}: {type(exc).__name__}: {exc}")
                continue
            if not scored:
                skipped.append(f"{fire_id}: no {args.eval_protocol} window")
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
        print(f"skipped {len(skipped)} fires: {skipped}")

    # --- choose fires to draw -------------------------------------------
    vis_fires, outside_split = [], []
    if args.fire_id or args.fire_name:
        fire_id = store.resolve_fire(name=args.fire_name, year=args.year,
                                     fire_id=args.fire_id)
        vis_fires = [fire_id]
        if fire_id not in per_fire:
            outside_split = [fire_id]
    elif args.metrics_only:
        vis_fires = []
    elif args.all_fires:
        # Every selected fire (--split-key/--max-fires already applied), scored
        # or not: the figure loop falls back to a full-life chain.
        vis_fires = sorted(fire_ids)
    elif args.num_visuals:
        # When nothing was scored (--vis-only) fall back to the split's fires.
        # Short fires with no protocol window are still eligible: the figure
        # loop draws their full life instead.
        pool = sorted(per_fire) or sorted(fire_ids)
        vis_fires = sorted(random.Random(args.seed).sample(
            pool, min(args.num_visuals, len(pool))))

    # --- figures ----------------------------------------------------------
    if vis_fires:
        missing = bviz.missing_channels(store.root)
        if missing:
            print(f"skipping figures: {store.root} lacks channels {missing}")
            vis_fires = []

    written = []
    per_fire_extra = {}
    for fire_id in vis_fires:
        cuts = chain_cuts(store, fire_id, args.eval_protocol)
        if not cuts:
            # No protocol window (a short fire): draw the whole life instead of
            # losing the figure.
            cuts = [(store.first_fire_step(fire_id), None)]
        rollouts = []
        for start, length in cuts:
            rollout = window_rollouts.get((fire_id, start))
            if rollout is None:
                try:
                    rollout = chain_rollout(model, store, fire_id, start,
                                            length, device=device)
                except Exception as exc:  # noqa: BLE001 - reported, not fatal
                    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                        raise
                    print(f"  skip figure {fire_id}@{start}: "
                          f"{type(exc).__name__}: {exc}")
                    continue
            rollouts.append(rollout)
        if not rollouts:
            continue
        if fire_id not in per_fire:
            extra = score_windows(
                [(fire_id, r.start_step, r) for r in rollouts], metric_names)
            if str(fire_id) in extra["per_fire"]:
                per_fire_extra[fire_id] = extra["per_fire"][str(fire_id)]
        fig_dir = out_dir / "fires" / _slug(rollouts[0].name, fire_id)
        rendered = bviz.render_rollouts(store.root, rollouts, fig_dir,
                                        single=args.single)
        written.append({
            "fire_id": fire_id, "dir": str(fig_dir),
            "bundles": [str(p) for p in rendered["bundles"]],
            "gifs": [str(p) for p in rendered["gifs"]],
            "animation": (str(rendered["animation"])
                          if rendered["animation"] else None),
        })
        print(f"  figures: {fig_dir}")

    # --- dump -------------------------------------------------------------
    metrics_path = out_dir / "metrics.json"
    payload = {
        "config": str(cfg_path),
        "checkpoint": str(checkpoint),
        "checkpoint_epoch": state.get("epoch"),
        "real_data": str(real_data),
        "split_key": args.split_key,
        "metrics": metric_names,
        "eval_protocol": args.eval_protocol,
        "n_fires": len(per_fire),
        "n_windows": len(per_window),
        "summary": summary,
        "summary_per_fire": summary_per_fire,
        "per_fire": per_fire,
        "per_window": per_window if args.eval_protocol == SIX_DAY else {},
        "skipped": skipped,
        "visualized": [v["fire_id"] for v in written],
        # fires drawn but outside the scored set (e.g. --fire-name, --max-fires)
        "per_fire_extra": per_fire_extra,
        "figures": written,
    }
    if per_fire:
        with open(metrics_path, "w") as f:
            json.dump(payload, f, indent=2)
        csv_path = out_dir / "per_fire.csv"
        keys = ["fire_id", "name", "year", "state", "county", "start_step",
                "n_steps", "n_windows", "seed_cells", "real_cells",
                "pred_cells", *metric_names]
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for fire_id, m in per_fire.items():
                start, rollout = min(windows_by_fire[fire_id],
                                     key=lambda w: w[0])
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
                    "pred_cells": rollout.pred_cells, **m,
                })
        print(f"wrote {metrics_path}")
        print(f"wrote {csv_path}")
        if args.eval_protocol == SIX_DAY:
            window_csv = out_dir / "per_window.csv"
            window_keys = ["fire_id", "name", "year", "state", "county",
                           "window_start", "window_len", "seed_cells",
                           "real_cells", "pred_cells", *metric_names]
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
                        "pred_cells": rollout.pred_cells, **m,
                    })
            print(f"wrote {window_csv}")

    if outside_split:
        print(f"note: {outside_split} is outside the scored set "
              f"(split {args.split_key!r}, {len(fire_ids)} fires scored); its "
              f"metrics are in metrics.json per_fire_extra and excluded from "
              f"the summary")
    print(f"figures: {out_dir / 'fires'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
