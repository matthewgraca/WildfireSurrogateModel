"""Real-fire rollout: build a 500x500 sample from a resampled landscape and
run one autoregressive step with per-step wind.

The model-side half of real-fire inference, kept decoupled from the
farsite-docker tools: the driver (``wildfire.runners.infer_real``) computes the
crop cell size, ingests + resamples the landscape, runs WindNinja, and hands
the raw arrays here. The renderer lives in ``wildfire.viz.realfire``.

* ``build_sample`` reproduces ``WildfireDataset._load_raw_channels`` channel
  order (13 channels, crop 500x500 around the ignition) so the sample is
  indistinguishable from a training sample apart from the synthetic fire seed.
* ``fire_burn_step_wind`` is ``wildfire.surrogate.simulator.fire_burn_step``
  with per-step wind injection on channels 10/11 (the training model only ever
  saw one static wind field; this is deliberately out-of-distribution).
"""

import copy

import numpy as np
import torch

from wildfire.core.arrays import crop_to_original, pad_to_multiple_center

CROP = 500
HALF = 250


def build_sample(resampled_landscape, wind_u, wind_v, cy, cx,
                 foliar_moisture, dt=0.0, max_val_fat=1.0, half=HALF,
                 seed_radius=0):
    """Build the raw ``(13, 500, 500)`` float32 input crop.

    Mirrors ``WildfireDataset._load_raw_channels`` exactly:
    ``[fire_mask, fire_arr, elev, slope, aspect, fuel, cc, ch, cbh, cbd,
    wind_u, wind_v, foliar_moisture]``.

    The fire seed is a disc of radius ``seed_radius`` at the crop center
    [250, 250], all with ``FAT = dt * max_val_fat`` (constant). A radius of 0
    gives the original single-pixel seed.

    Parameters
    ----------
    resampled_landscape : ndarray, shape (8, H, W)
        The resampled landscape bands (elevation, slope, aspect, fuel,
        canopy_cover, stand_height, canopy_base_height, canopy_bulk_density),
        best read via ``rasterio`` so band order matches band 1..8.
    wind_u, wind_v : ndarray, shape (H, W)
        First-hour wind U/V components (m/s convention as in the dataset).
    cy, cx : int
        Fire ignition pixel (row, col) in the resampled landscape.
    foliar_moisture : float
        Raw foliar-moisture scalar (training units, ~100-130).
    dt : float
        Normalized time step; the synthetic seed FAT is ``dt * max_val_fat`` so
        the normalized seed arrival equals ``dt``.
    max_val_fat : float
        ``norm_stats`` max for channel 1 (arrival time).
    seed_radius : int
        Radius (in cells) of the seeded ignition disc. The model was trained
        on fire states that have already grown a small region by ``t=dt`` (the
        smallest training seed is ~16 cells), so a radius > 0 keeps the seed
        in-distribution and lets the model grow a connected fire.
    """
    resampled_landscape = np.asarray(resampled_landscape, dtype=np.float32)
    if resampled_landscape.ndim != 3 or resampled_landscape.shape[0] != 8:
        raise ValueError(
            "resampled_landscape must be (8, H, W) 8-band float32, "
            f"got shape {resampled_landscape.shape}"
        )
    cy, cx = int(cy), int(cx)
    cy0, cy1 = cy - half, cy + half
    cx0, cx1 = cx - half, cx + half

    crops = [
        np.asarray(resampled_landscape[i][cy0:cy1, cx0:cx1], dtype=np.float32)
        for i in range(8)
    ]

    fire_mask = np.zeros((CROP, CROP), dtype=np.float32)
    fire_arr = np.zeros((CROP, CROP), dtype=np.float32)
    seed_val = dt * max_val_fat
    if seed_radius and seed_radius > 0:
        yy, xx = np.ogrid[:CROP, :CROP]
        disc = (yy - 250) ** 2 + (xx - 250) ** 2 <= float(seed_radius) ** 2
        fire_mask[disc] = 1.0
        fire_arr[disc] = seed_val
    else:
        fire_mask[250, 250] = 1.0
        fire_arr[250, 250] = seed_val

    wu = np.asarray(wind_u[cy0:cy1, cx0:cx1], dtype=np.float32)
    wv = np.asarray(wind_v[cy0:cy1, cx0:cx1], dtype=np.float32)
    fm = np.full((CROP, CROP), foliar_moisture, dtype=np.float32)

    return np.stack([fire_mask, fire_arr, *crops, wu, wv, fm], axis=0)


def fire_burn_step_wind(t, model, inputs_norm, dt, wind_u_norm, wind_v_norm):
    """One autoregressive step with per-step wind injected on channels 10/11.

    Identical to ``simulators.fire_burn_step`` (symmetric padding to a multiple
    of 32, threshold 0.5, ``FAT = t + dt``) except the normalized wind U/V
    channels are overwritten
    before the time channel is appended, so the time-varying wind reaches the
    network every step. ``inputs_norm`` is ``(1, 13, 500, 500)`` normalized;
    ``wind_u_norm``/``wind_v_norm`` are ``(500, 500)`` normalized grids.
    Returns ``(1, 13, 500, 500)`` (mirroring the ``fire_burn_step`` contract).
    """
    inputs = copy.deepcopy(inputs_norm)
    wind = torch.stack([wind_u_norm, wind_v_norm], dim=0).unsqueeze(0)
    inputs[:, 10:12] = wind
    # time channel
    inputs = torch.cat(
        (inputs, torch.full((1, 1, CROP, CROP), t, device=inputs.device)),
        dim=1,
    )  # (1, 14, 500, 500)
    inputs, crop = pad_to_multiple_center(inputs, 32)
    with torch.no_grad():
        pred = model(inputs)
        if isinstance(pred, (list, tuple)):
            pred = pred[0]
        pred_mask = (crop_to_original(pred[0, 0].detach(), crop) > 0.5).float()
        inputs = crop_to_original(inputs, crop)
        inputs[0, 0] = pred_mask
        if dt is not None:
            current_fat = inputs[0, 1]
            newly_burned = (pred_mask == 1) & (current_fat == 0)
            inputs[0, 1][newly_burned] = t + dt
    return inputs[:, :13]


