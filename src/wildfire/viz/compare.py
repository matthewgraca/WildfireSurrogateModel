"""Surrogate-vs-real comparison figures: per-step GIF, arrival maps, a
combined basemap, and the frame-alignment timeline."""

import os

import numpy as np

from wildfire.baseline.product import WIN
from wildfire.viz import realfire as rf

EPSG_5070 = "EPSG:5070"


def render_side_by_side_gif(pairs, grid, out_gif):
    """Write a per-step GIF: real (left) vs model (right), same extent.

    ``pairs`` is a list of ``(truth_time, surr_time, iou, pred, truth)`` where
    ``pred``/``truth`` are ``(WIN, WIN)`` 0/1 arrays aligned on ``grid``.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from io import BytesIO
    from PIL import Image
    from matplotlib.colors import ListedColormap
    from matplotlib.ticker import MaxNLocator

    lon0, lat0, cell = grid["lon0"], grid["lat0"], grid["cell"]
    extent = [lon0, lon0 + WIN * cell, lat0, lat0 + WIN * cell]
    cmap_real = ListedColormap(["#ffffff", "#e4572e"])
    cmap_model = ListedColormap(["#ffffff", "#17becf"])

    def _frame(truth_time, surr_time, iv, pred, truth, step_label):
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
        axes[0].imshow(truth.astype(float), cmap=cmap_real, vmin=0, vmax=1,
                       origin="lower", extent=extent, aspect="equal")
        axes[0].set_title(f"Real FEDS  {truth_time:%Y-%m-%d %H:%M}")
        axes[1].imshow(pred.astype(float), cmap=cmap_model, vmin=0, vmax=1,
                       origin="lower", extent=extent, aspect="equal")
        axes[1].set_title(f"Model  {surr_time:%Y-%m-%d %H:%M}")
        for ax in axes:
            ax.set_xlabel("lon")
            ax.set_ylabel("lat")
            ax.xaxis.set_major_locator(MaxNLocator(2))
            ax.yaxis.set_major_locator(MaxNLocator(2))
        fig.suptitle(f"{step_label}   IoU = {iv:.3f}")
        fig.tight_layout()
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=100)
        plt.close(fig)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    frames = []
    for k, (tt, st, iv, pred, truth) in enumerate(pairs):
        frames.append(_frame(tt, st, iv, pred, truth,
                             f"Spread step {k + 1}/{len(pairs)}"))
    if not frames:
        # a single placeholder frame so the output file exists
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.axis("off")
        ax.text(0.5, 0.5, "no real-data steps aligned in window",
                ha="center", va="center")
        fig.tight_layout()
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=80)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("RGB"))
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], loop=0,
                   duration=int(max(100, 1200 / len(frames))))
    return out_gif, len(pairs)


def render_arrival_compare(real_arr, surr_arr, grid, out_png):
    """Two-panel arrival-time PNG sharing one color scale; NaN -> transparent."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.ticker import MaxNLocator

    lon0, lat0, cell = grid["lon0"], grid["lat0"], grid["cell"]
    extent = [lon0, lon0 + WIN * cell, lat0, lat0 + WIN * cell]
    finite = np.concatenate([real_arr[np.isfinite(real_arr)],
                             surr_arr[np.isfinite(surr_arr)]])
    vmax = float(finite.max()) if finite.size else 1.0
    vmax = max(vmax, 1e-6)
    norm = Normalize(vmin=0.0, vmax=vmax)
    cmap = plt.get_cmap("YlOrRd")
    mappable = ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, arr, title in ((axes[0], real_arr, "Real fire arrival (h)"),
                           (axes[1], surr_arr, "Model fire arrival (h)")):
        ax.imshow(arr, cmap=cmap, norm=norm, origin="lower", extent=extent,
                  aspect="equal")
        ax.set_title(title)
        ax.set_xlabel("lon")
        ax.set_ylabel("lat")
        ax.xaxis.set_major_locator(MaxNLocator(2))
        ax.yaxis.set_major_locator(MaxNLocator(2))
    cbar = fig.colorbar(mappable, ax=axes, fraction=0.046, pad=0.04)
    cbar.set_label("fire arrival (hours since chain start)")
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out_png


def render_combined_fire_map(run_dir, grid, real_arr, surr_arr, ign_lonlat,
                             out_png, title="", providers=("imagery", "osm"),
                             max_zoom=16, max_tiles=64):
    """One map layering (bottom to top): basemap, VIIRS fire arrival, model
    fire arrival, CALFIRE reference perimeter outline, ignition point.

    ``real_arr``/``surr_arr`` are ``(WIN, WIN)`` hour arrays on the chain
    window grid (row 0 = south); ``grid`` describes that window; ``ign_lonlat``
    is the ignition ``(lon, lat)``. The two arrival rasters share one
    ``vmin/vmax`` so they are directly comparable but use distinct colormaps
    (viridis for VIIRS, plasma for the model).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import geopandas as gpd
    from shapely.ops import transform as sh_transform
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    # CALFIRE reference perimeter -> EPSG:5070 -> EPSG:3857
    ref_gdf = gpd.read_file(os.path.join(run_dir, "reference_perimeter.shp"))
    ref_gdf = ref_gdf.to_crs(EPSG_5070)
    ref_geom = ref_gdf.union_all().buffer(0)
    to3857 = rf.transformer(4326, 3857)
    ref_to3857 = rf.transformer(EPSG_5070, 3857)
    ref_3857 = sh_transform(ref_to3857.transform, ref_geom)
    ign_3857 = to3857.transform(ign_lonlat[0], ign_lonlat[1])

    # chain-window corners -> EPSG:3857
    lon0, lat0, cell = grid["lon0"], grid["lat0"], grid["cell"]
    w = WIN * cell
    corners = [(lon0, lat0), (lon0 + w, lat0), (lon0, lat0 + w), (lon0 + w, lat0 + w)]
    wpts = [to3857.transform(lon, lat) for lon, lat in corners]
    win_extent = (min(p[0] for p in wpts), max(p[0] for p in wpts),
                  min(p[1] for p in wpts), max(p[1] for p in wpts))

    # combined plot bounds = window + CALFIRE perimeter + ignition
    rb = ref_3857.bounds
    bounds = (min(win_extent[0], rb[0]), min(win_extent[2], rb[1]),
              max(win_extent[1], rb[2]), max(win_extent[3], rb[3]))
    zoom = rf.choose_zoom(bounds[2] - bounds[0], max_zoom)
    basemap = rf.fetch_basemap(providers, bounds, zoom, max_tiles)
    if basemap is None:
        print("  combined map: no basemap available; drawing on plain frame")

    # shared color scale across both arrival rasters
    finite = np.concatenate([real_arr[np.isfinite(real_arr)],
                             surr_arr[np.isfinite(surr_arr)]])
    vmax = float(finite.max()) if finite.size else 1.0
    vmax = max(vmax, 1e-6)
    norm = Normalize(vmin=0.0, vmax=vmax)
    cmap_v = plt.get_cmap("viridis")
    cmap_m = plt.get_cmap("YlOrRd")

    fig, ax = plt.subplots(figsize=(9, 8))
    if basemap is not None:
        mosaic, (bx0, bx1, by0, by1), _ = basemap
        ax.imshow(mosaic, extent=(bx0, bx1, by0, by1), interpolation="nearest",
                  zorder=0)
    ax.imshow(real_arr, cmap=cmap_v, norm=norm, extent=win_extent,
              origin="lower", aspect="equal", zorder=1, alpha=0.55)
    ax.imshow(surr_arr, cmap=cmap_m, norm=norm, extent=win_extent,
              origin="lower", aspect="equal", zorder=2, alpha=0.55)
    ax.add_patch(rf.path_patch(ref_3857, 0, 0, facecolor="none",
                                edgecolor="red", linewidth=1.6, zorder=3))
    ax.plot([ign_3857[0]], [ign_3857[1]], marker="*", markersize=18,
            color="magenta", markeredgecolor="black", zorder=4)

    pad = max(bounds[2] - bounds[0], bounds[3] - bounds[1], 1.0) * 0.05
    ax.set_xlim(bounds[0] - pad, bounds[2] + pad)
    ax.set_ylim(bounds[1] - pad, bounds[3] + pad)
    ax.set_aspect("equal")
    ax.set_title(f"{title}\nfire arrival (h since chain start):"
                 "  VIIRS vs model", fontsize=10)
    ax.tick_params(axis="both", which="both", bottom=False, labelbottom=False,
                   left=False, labelleft=False)

    divider = make_axes_locatable(ax)
    cax_v = divider.append_axes("right", size="4%", pad=0.10)
    cax_m = divider.append_axes("right", size="4%", pad=0.36)
    sm_v = ScalarMappable(norm=norm, cmap=cmap_v)
    sm_v.set_array([])
    sm_m = ScalarMappable(norm=norm, cmap=cmap_m)
    sm_m.set_array([])
    cb_v = fig.colorbar(sm_v, cax=cax_v)
    cb_v.set_label("VIIRS arrival (h)", fontsize=7)
    cb_v.ax.tick_params(labelsize=6)
    cb_m = fig.colorbar(sm_m, cax=cax_m)
    cb_m.set_label("Model arrival (h)", fontsize=7)
    cb_m.ax.tick_params(labelsize=6)

    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_png


def render_timeline_gantt(surr_times, truth_times, aligned, ious, window=None,
                          ignition=None, fire_label="", out_png=None):
    """Two-row timeline showing every frame's timestamp and the alignment.

    Top row: the surrogate model's per-step extent times (``surr_times``);
    bottom row: the real-data (VIIRS) per-step truth times (``truth_times``).
    Each frame is a colored marker labelled with its index (``M{i}`` / ``R{k}``),
    and a dashed connector runs from each real frame to the model frame it is
    aligned to (``aligned``), so the pairing and any offset are visible at a
    glance. ``window=(start, end)`` shades the model's forecast horizon and
    ``ignition`` (when given) moves the shading's left edge to the ignition and
    marks it. Returns the figure (for the caller to save) or writes ``out_png``.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from datetime import timedelta
    from matplotlib.dates import DateFormatter, AutoDateLocator
    from matplotlib.lines import Line2D

    y_model, y_real = 1.0, 0.0
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.axhline(0, color="0.7", lw=0.8)
    ax.axhline(1, color="0.7", lw=0.8)
    if window is not None:
        w0 = window[0]
        if ignition is not None and ignition > w0:
            w0 = ignition
        ax.axvspan(w0, window[1], color="tab:blue", alpha=0.08, zorder=0)
    if ignition is not None:
        ax.axvline(ignition, color="green", lw=1.0, ls=":", zorder=1)
        ax.annotate("ignition", (ignition, y_model), textcoords="offset points",
                    xytext=(0, 14), ha="center", fontsize=7, color="green")
        # the model's 16-cell ignition seed sits here on the model row
        ax.plot([ignition], [y_model], marker="s", markersize=8, color="#2ca02c",
                zorder=3)
        ax.annotate("seed", (ignition, y_model), textcoords="offset points",
                    xytext=(0, -14), ha="center", fontsize=7, color="#2ca02c")

    # model frames
    for i, st in enumerate(surr_times):
        ax.plot([st], [y_model], "o", color="#17becf", markersize=9, zorder=3)
        ax.annotate(f"M{i}", (st, y_model), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=7, color="#0d6e7f")
    # real frames
    for k, tt in enumerate(truth_times):
        ax.plot([tt], [y_real], "o", color="#e4572e", markersize=9, zorder=3)
        ax.annotate(f"R{k}", (tt, y_real), textcoords="offset points",
                    xytext=(0, -14), ha="center", fontsize=7, color="#a83a1e")

    # alignment connectors (real -> matched model)
    for k, (tt, mi) in enumerate(zip(truth_times, aligned)):
        if mi >= len(surr_times):
            continue
        ax.plot([tt, surr_times[mi]], [y_real, y_model], "--", color="0.45",
                linewidth=1.1, alpha=0.8, zorder=2)
        if ious[k] is not None:
            mid = tt + (surr_times[mi] - tt) / 2
            ax.annotate(f"{ious[k]:.3f}", (mid, 0.5), ha="center", fontsize=6,
                        color="0.35", zorder=4)

    ax.set_ylim(-0.75, 1.75)
    ax.set_yticks([y_model, y_real])
    ax.set_yticklabels(["Surrogate model", "VIIRS data"])
    ax.set_xlabel("time (UTC)")
    ax.xaxis.set_major_locator(AutoDateLocator())
    ax.xaxis.set_major_formatter(DateFormatter("%m-%d %H:%M"))
    fig.autofmt_xdate(rotation=0, ha="center")
    ax.set_title(f"{fire_label}\nFAT alignment: surrogate model vs VIIRS "
                 "(dashed = model frame a real frame is aligned to)", fontsize=10)
    legend = [Line2D([0], [0], marker="o", color="w", markerfacecolor="#17becf",
                     markersize=9, label="Surrogate model (extent time)"),
              Line2D([0], [0], marker="s", color="w", markerfacecolor="#2ca02c",
                     markersize=7, label="Surrogate ignition seed"),
              Line2D([0], [0], marker="o", color="w", markerfacecolor="#e4572e",
                     markersize=9, label="VIIRS (truth time)")]
    ax.legend(handles=legend, loc="lower left", fontsize=8, frameon=False)
    fig.tight_layout()

    if out_png is not None:
        fig.savefig(out_png, dpi=130, bbox_inches="tight")
        plt.close(fig)
        return out_png
    return fig
