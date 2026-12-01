"""Several forecast bundles as one animation.

``wildfire.viz.forecast`` renders one bundle: one start state and the next
``meta["length"]`` steps of a forecast against the observed perimeter. A fire
evaluated as a series of six-day windows is a series of bundles, and the frames
of one follow the frames of the previous one. This module concatenates them, so
the whole fire plays as one animation.

Any ordered list of bundles works: the bundles only have to line up on the same
grid, which the chain writer (``wildfire.baseline.rollout.save_bundle``) already
guarantees for the windows of one fire.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from wildfire.viz import forecast as fviz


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
