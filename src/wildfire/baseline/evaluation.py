"""Shared chain protocols for scoring every real-data model the same way.

Two protocols run over the same canvas chains
(``wildfire.baseline.rollout``), so the learned baseline, the MTT baseline and
any future model are comparable:

* ``six_day`` — independent six-day windows (samples 0, 12, 24, ...). This is
  the overall number: every window is a forecast issued from an observed
  perimeter, and no window can read the fire's later direction.
* ``full_life`` — one chain per fire, from its first real sample to its last,
  for a per-fire trajectory.

Both runners (``wildfire.runners.eval_baseline``,
``wildfire.runners.eval_mtt``) cut, score and aggregate through this module;
neither re-implements the cuts.
"""
from __future__ import annotations

import numpy as np

from wildfire.baseline import rollout as rollout_ops
from wildfire.metrics import real as rm

SIX_DAY = "six_day"
FULL_LIFE = "full_life"
PROTOCOLS = (SIX_DAY, FULL_LIFE)


def chain_cuts(store, fire_id, protocol):
    """``[(start, length)]`` for one fire; length ``None`` means to the end."""
    n = store.n_samples(fire_id)
    if protocol == SIX_DAY:
        return [(c.start, c.length)
                for c in rollout_ops.evaluation_windows(n, str(fire_id))]
    if protocol == FULL_LIFE:
        start = store.first_fire_step(fire_id)
        return [] if n - start < 2 else [(int(start), None)]
    raise ValueError(f"unknown evaluation protocol {protocol!r}")


def score_windows(entries, metric_names):
    """Score ``[(fire_id, start, FireRollout)]`` per window and per fire."""
    per_window, by_fire = {}, {}
    for fire_id, start, rollout in entries:
        key = f"{fire_id}@{int(start)}"
        metrics = rm.compute_metrics(rollout, metric_names)
        per_window[key] = metrics
        by_fire.setdefault(str(fire_id), []).append(metrics)
    per_fire = {f: _mean_finite(rows, metric_names)
                for f, rows in by_fire.items()}
    return {
        "per_window": per_window,
        "per_fire": per_fire,
        "summary": rm.aggregate(per_window),
        "summary_per_fire": rm.aggregate(per_fire),
    }


def _mean_finite(rows, metric_names):
    out = {}
    for name in metric_names:
        vals = [r[name] for r in rows
                if name in r and np.isfinite(r[name])]
        if vals:
            out[name] = float(np.mean(vals))
    return out
