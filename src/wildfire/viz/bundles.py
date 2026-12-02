"""Forecast bundles written from a rollout, and several of them as one animation.

``wildfire.viz.forecast`` renders one bundle: one start state and the next
``meta["length"]`` steps of a forecast against the observed perimeter. A fire
evaluated as a series of six-day windows is a series of bundles, and the frames
of one follow the frames of the previous one. This module writes the bundles a
rollout (:class:`wildfire.metrics.real.FireRollout`) becomes and renders them,
so every runner draws the same figures from the same contract.

Any ordered list of bundles works: the bundles only have to line up on the same
grid, which the chain writer (``wildfire.baseline.rollout.save_bundle``) already
guarantees for the windows of one fire.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from wildfire.baseline import rollout as chain_ops
from wildfire.viz import forecast as fviz

# Every channel the renderer draws. ``write_rollout_bundle`` reads them from the
# raw canvas, and a missing one fails deep inside the figure code, so runners
# preflight with ``missing_channels`` and skip the figures instead.
REQUIRED_CHANNELS = frozenset({
    "perimeter", "frp", "n_detections", "elev", "fbfm_nonburnable",
    "fbfm_mode", "lc_water_barren", "wn_u10", "wn_v10", "rh2", "cc", "wfpi",
})


def missing_channels(real_data) -> list[str]:
    """Required renderer channels the real product does not carry."""
    return sorted(REQUIRED_CHANNELS - set(chain_ops.channel_names(real_data)))


def write_rollout_bundle(real_data, rollout, path) -> Path:
    """One rollout as a forecast bundle; returns the written path.

    The bundle's inputs are re-read from the chain's raw canvas fields, never
    from model tensors or normalized data, so the picture shows what the model
    was given. Only the forecast masks come from the rollout.
    """
    chain = chain_ops.Chain(str(rollout.fire_id), int(rollout.start_step),
                            int(rollout.n_steps))
    cd = chain_ops.chain_data(chain, real_data, Path(real_data) / "canvas")
    forecast = np.stack(rollout.pred).astype(bool)
    if forecast.shape[0] != cd.chain.length:
        raise ValueError(
            f"{rollout.fire_id}@{chain.start}: rollout has {forecast.shape[0]} "
            f"steps but the chain has {cd.chain.length}")
    if forecast.shape[1:] != cd.start.shape:
        raise ValueError(
            f"{rollout.fire_id}@{chain.start}: forecast grid "
            f"{forecast.shape[1:]} != chain grid {cd.start.shape}")
    path = Path(path)
    chain_ops.save_bundle(path, cd, forecast,
                          str(rollout.name or rollout.fire_id),
                          str(rollout.pred_label))
    return path


def frames(bundle) -> tuple[dict, list[Image.Image]]:
    """One bundle loaded and rendered: its fields and one image per step.

    The start state is frame 0, so a bundle of length ``n`` yields ``n + 1``
    frames -- the same count ``fviz.fire_gif`` writes.
    """
    f = fviz.load(bundle)
    box = fviz.crop(f)
    rel = fviz.relief(f["elev"])
    n = int(f["meta"]["length"])
    return f, [fviz.frame(f, step, box, rel) for step in range(n + 1)]


def render_sequence(bundles, out) -> Path:
    """Every bundle of one fire as one GIF, plus the last frame as a PNG.

    Each chain restarts from the previous chain's last state, so the first frame
    of every bundle after the first repeats a frame already shown and is
    dropped. The timing matches a single bundle: the first frame holds, the
    middle frames are quick, the last frame holds longest.
    """
    bundles = list(bundles)
    if not bundles:
        raise ValueError("no bundles to render")
    all_frames = []
    for i, bundle in enumerate(bundles):
        _, frames_of = frames(bundle)
        all_frames.extend(frames_of if i == 0 else frames_of[1:])
    durations = [1200] + [700] * (len(all_frames) - 2) + [3000] if len(all_frames) > 1 else [1200]
    out = Path(out)
    fviz.save_gif(all_frames, out, durations)
    all_frames[-1].save(out.with_suffix(".png"))
    return out


def render_rollouts(real_data, rollouts, out_dir, *, single=False) -> dict:
    """One fire's rollouts as bundles, per-chain GIFs or one combined animation.

    ``single`` skips the per-chain GIFs and concatenates the same bundles into
    ``<fire_id>_all.gif``, whose last frame is also written as a PNG. The
    bundles are always written, so either mode leaves the inputs behind for a
    later re-render.

    Returns ``{"dir", "bundles", "gifs", "animation"}`` with the written paths.
    """
    rollouts = sorted(list(rollouts), key=lambda r: int(r.start_step))
    if not rollouts:
        raise ValueError("no rollouts to render")
    fires = sorted({str(r.fire_id) for r in rollouts})
    if len(fires) > 1:
        raise ValueError(f"rollouts span several fires: {fires}")

    fire_id = str(rollouts[0].fire_id)
    out_dir = Path(out_dir)
    bundles_dir = out_dir / "bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)

    bundles = [write_rollout_bundle(
        real_data, rollout,
        bundles_dir / f"{fire_id}_s{int(rollout.start_step):02d}.npz")
        for rollout in rollouts]

    gifs, animation = [], None
    if single:
        animation = render_sequence(bundles, out_dir / f"{fire_id}_all.gif")
    else:
        gifs = [fviz.fire_gif(bundle, out_dir / Path(bundle).with_suffix(".gif").name)
                for bundle in bundles]
    return {"dir": out_dir, "bundles": bundles, "gifs": gifs,
            "animation": animation}
