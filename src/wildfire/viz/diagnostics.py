"""Data-diagnostics figures: the burn process at each discrete time step
(what the model sees versus its target) and the static landscape channels."""

from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt


def plot_burn_process(burner, sample_transformed, times, out_path):
    """Draw input arrival, target arrival and target mask at each time step.

    Prints the burned-pixel count per step and the saved path, as the
    interactive data check always has.
    """
    dt = float(times[1] - times[0]) if len(times) > 1 else 1.0

    # Create figure: 3 rows (input arrival, target arrival, target mask) x num_steps columns
    fig, axes = plt.subplots(3, len(times), figsize=(len(times) * 3, 9), squeeze=False)

    for col, t in enumerate(times):
        # What the model sees as input at this time step
        burned_input = burner(sample_transformed, t)
        # Quantize FAT to match training (ceil to next dt boundary)
        fat = burned_input[1]
        fat_nonzero = fat > 0
        burned_input[1][fat_nonzero] = torch.ceil(fat[fat_nonzero] / dt) * dt

        # What the model should predict (target at t + dt)
        burned_target = burner(sample_transformed, t + dt)

        arrival_input = burned_input[1].numpy()
        arrival_target = burned_target[1].numpy()
        mask_target = burned_target[0].numpy()

        # Count burned pixels
        n_burned_input = (burned_input[0].numpy() > 0).sum()
        n_burned_target = (mask_target > 0).sum()

        # Row 0: Input arrival time
        arrival_input_display = np.where(arrival_input == 0, np.nan, arrival_input)
        axes[0, col].imshow(arrival_input_display, cmap='YlOrRd', vmin=0, vmax=1, aspect='equal')
        axes[0, col].set_title(f"t={t:.3f}\n({n_burned_input} px)", fontsize=8)
        axes[0, col].axis('off')

        # Row 1: Target arrival time
        arrival_target_display = np.where(arrival_target == 0, np.nan, arrival_target)
        axes[1, col].imshow(arrival_target_display, cmap='YlOrRd', vmin=0, vmax=1, aspect='equal')
        axes[1, col].axis('off')

        # Row 2: Target fire mask
        target_mask_display = np.where(mask_target == 0, np.nan, mask_target)
        axes[2, col].imshow(target_mask_display, cmap='YlOrRd', vmin=0, vmax=1, aspect='equal')
        axes[2, col].set_title(f"target\n({n_burned_target} px)", fontsize=7)
        axes[2, col].axis('off')

        print(f"  t={t:.4f}: input={n_burned_input:6d} px burned, target={n_burned_target:6d} px burned (Δ={n_burned_target - n_burned_input})")

    fig.suptitle(f"Model Input/Target at Each Time Step\n(normalized space, dt={dt:.4f})", fontsize=12)
    fig.tight_layout()
    fig.subplots_adjust(left=0.07)

    fig.text(0.025, 0.78, "Input\nArrival Time", va='center', ha='center', fontsize=11, rotation=90)
    fig.text(0.025, 0.48, "Target\nArrival Time", va='center', ha='center', fontsize=11, rotation=90)
    fig.text(0.025, 0.18, "Target\nFire Mask", va='center', ha='center', fontsize=11, rotation=90)

    # Save
    output_path = Path(out_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  Saved: {output_path}")


def plot_static_channels(sample, output_path):
    """Visualize static landscape channels (2-12) with a wind quiver plot."""
    # Channel mapping:
    # 2: Elevation, 3: Slope, 4: Aspect, 5: Fuel model (FBFM40)
    # 6: Canopy cover, 7: Stand height, 8: Canopy base height, 9: Canopy bulk density
    # 10: Wind U, 11: Wind V (per-cell fields when the trial has terrain-aware
    # WindNinja sidecar grids; uniform broadcasts for v1 scalar-wind trials),
    # 12: Foliar moisture (scalar)

    channel_info = [
        (2, "Elevation", "terrain", "m"),
        (3, "Slope", "YlOrBr", "°"),
        (4, "Aspect", "hsv", "°"),
        (5, "Fuel Model\n(FBFM40)", "Set3", ""),
        (6, "Canopy Cover", "Greens", "%"),
        (7, "Stand Height", "Greens", "m"),
        (8, "Canopy Base\nHeight", "Greens", "m"),
        (9, "Canopy Bulk\nDensity", "Greens", "kg/m³"),
    ]

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))

    # Plot spatial channels (2-9) in first 8 panels
    for i, (ch_idx, name, cmap, unit) in enumerate(channel_info):
        row, col = divmod(i, 5)
        ax = axes[row, col]
        data = sample[ch_idx].numpy()

        im = ax.imshow(data, cmap=cmap, aspect='equal')
        ax.set_title(f"{name}", fontsize=10)
        ax.axis('off')

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        if unit:
            cbar.set_label(unit, fontsize=8)

    # Wind quiver plot (panel at row 1, col 3)
    # Channels 10/11 are U/V. For v2 trials these are per-cell terrain-aware
    # fields (WindNinja sidecar grids); for v1 they are uniform broadcasts,
    # so a coarse grid of identical arrows suffices.
    ax_wind = axes[1, 3]
    wind_u = sample[10].numpy()
    wind_v = sample[11].numpy()
    terrain_aware = float(np.ptp(wind_u)) > 0.0 or float(np.ptp(wind_v)) > 0.0
    wind_speed = np.sqrt(wind_u**2 + wind_v**2)
    mean_speed = float(wind_speed.mean())
    mean_dir = (np.degrees(np.arctan2(-float(wind_u.mean()), -float(wind_v.mean()))) + 360) % 360

    if terrain_aware:
        # Subsample the actual per-cell field so the quiver stays readable.
        step = 25
        X, Y = np.meshgrid(np.arange(0, 500, step), np.arange(0, 500, step))
        U = wind_u[::step, ::step]
        V = wind_v[::step, ::step]
    else:
        grid_size = 10
        x = np.linspace(0, 500, grid_size)
        y = np.linspace(0, 500, grid_size)
        X, Y = np.meshgrid(x, y)
        U = np.full_like(X, float(wind_u[0, 0]))
        V = np.full_like(Y, float(wind_v[0, 0]))

    ax_wind.quiver(X, Y, U, V, scale=max(mean_speed, 1e-6) * 15, color='navy', alpha=0.7)
    ax_wind.set_xlim(0, 500)
    ax_wind.set_ylim(500, 0)  # flip y to match image coordinates
    ax_wind.set_aspect('equal')
    if terrain_aware:
        ax_wind.set_title(f"Wind (terrain-aware)\n{mean_speed:.0f} avg units @ {mean_dir:.0f}°", fontsize=10)
    else:
        ax_wind.set_title(f"Wind\n{mean_speed:.0f} units @ {mean_dir:.0f}°", fontsize=10)
    ax_wind.axis('off')

    # Foliar moisture (panel at row 1, col 4)
    ax_fm = axes[1, 4]
    foliar_moisture = sample[12, 0, 0].item()
    ax_fm.text(0.5, 0.5, f"Foliar\nMoisture\n\n{foliar_moisture:.0f}%",
               ha='center', va='center', fontsize=14,
               transform=ax_fm.transAxes)
    ax_fm.axis('off')

    fig.suptitle("Static Input Channels (Landscape Features)", fontsize=13)
    fig.tight_layout()

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
