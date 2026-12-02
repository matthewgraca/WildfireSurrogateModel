"""One fire's six-day forecast as a GIF, a frame every 12 hours.

Top row, over shaded elevation:
    <label> forecast                the burn by arrival time, pale early, dark late
    Ground truth                    drawn the same way
    Forecast against ground truth   yellow = forecast burn that really burned, red = real burn the forecast
                                    missed, blue = forecast burn that did not happen
Bottom row: eight of the inputs at the forecast start, on the same frame.

    python viz.py bundle.npz [--out palisades.gif]

The bundle is what rollout.save_bundle writes: the chain (raw inputs, start perimeter, ground truth), the
forecast masks, the fire's name and the ``label`` of what produced the forecast (``VIIRS Model`` for the
learned baseline, ``MTT`` for the simulator), which titles the forecast panel and the score rows. Rows run
south to north in the arrays and are flipped for drawing.
"""
from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path

import matplotlib
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LightSource, LinearSegmentedColormap, LogNorm, to_rgb
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image
from scipy import ndimage as ndi

matplotlib.use("Agg")

SLIDE_W, SLIDE_H, DPI = 18.0, 7.2, 110
INK, MUTED = "#1c1c1c", "#555"
STEPS = 12
CELL_M = 300.0
ACRE_M2 = 4046.8564224
DETECT_NEAR_CELLS = 10
UP = 4

RAMP = ["#fde68a", "#fbbf24", "#f97316", "#dc2626", "#991b1b", "#581c87"]
START_C, FIRE_OPACITY = "#60676f", 0.6
OVERLAY = {1: "#7f7f7f", 2: "#d62728", 3: "#2a78d6", 4: "#ffdd00"}
TERRAIN = LinearSegmentedColormap.from_list("terrain_muted", ["#6f8f5f", "#a3b07a", "#c9b98a", "#b39b7a",
                                                             "#9c8a78", "#e8e4dc"])
WATER_C, NB_ALPHA = "#a9c4da", 0.75
DET_C = "#19c3d6"
FUEL_GROUPS = [("Nonburnable", 91, 99, "#9e9e9e"), ("Grass", 101, 109, "#f2dd6e"), ("Grass-shrub", 121, 124, "#cdb85a"),
               ("Shrub", 141, 149, "#c0803f"), ("Timber understory", 161, 165, "#5d9a45"),
               ("Timber litter", 181, 189, "#2f6e3d"), ("Slash", 201, 204, "#7b4a2a")]
INPUTS = [("start", "Fire at start"), ("frp", "Fire power, MW"), ("wind", "Wind, m/s"), ("rh", "Humidity, percent"),
          ("fuel", "Fuel type"), ("elev", "Elevation, m"), ("canopy", "Canopy, percent"), ("wfpi", "Wildfire potential")]
INPUT_CMAP = dict(wind="Blues", rh="BrBG", elev="terrain", canopy="Greens", wfpi="YlOrRd", frp="YlOrRd")
LAB = "Artificial Intelligence and\nData Science Research Lab"
LOGO = Path(__file__).resolve().parent / "cal_state_la_logo.png"
COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def load(path) -> dict:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    names = meta["channels"]
    raw, start, truth = z["raw"], z["start"].astype(bool), z["truth"].astype(bool)
    masks = z["forecast"].astype(bool)
    ch = lambda n, k=0: raw[k, names.index(n)].astype(np.float32)
    elev = ch("elev")
    arr, obs = arrival(masks, start), arrival(truth, start)
    return dict(meta=meta, raw=raw, names=names, start=start, truth=truth, masks=masks, ch=ch,
                detect=(np.nan_to_num(ch("n_detections")) > 0) & ndi.binary_dilation(start, iterations=DETECT_NEAR_CELLS),
                lat=z["lat"], lon=z["lon"], elev=elev,
                arr=arr, obs=obs,
                nonburn=np.nan_to_num(ch("fbfm_nonburnable")) > 0.5,
                water=np.isnan(elev) | ((np.rint(np.nan_to_num(ch("fbfm_mode"), nan=-1)) == 98)
                                        & (np.nan_to_num(ch("lc_water_barren")) > 0.5)))


def model_label(f) -> str:
    """What produced the forecast: the bundle's ``label`` (VIIRS Model, MTT, ...)."""
    return str(f["meta"].get("label") or "Model")


def arrival(masks: np.ndarray, start: np.ndarray) -> np.ndarray:
    a = np.zeros(start.shape, np.uint8)
    for k in range(len(masks) - 1, -1, -1):
        a[masks[k]] = k + 1
    a[start] = 255
    return a


def crop(f, pad=6, min_side=40) -> tuple:
    union = f["start"] | (f["arr"] > 0) | (f["obs"] > 0)
    rr, cc = np.nonzero(union)
    H, W = union.shape
    side = max(int(min(max(rr.max() - rr.min(), cc.max() - cc.min()) + 2 * pad, H)), min_side)
    r0 = int(np.clip(round((rr.min() + rr.max()) / 2 - side / 2), 0, H - side))
    c0 = int(np.clip(round((cc.min() + cc.max()) / 2 - side / 2), 0, W - side))
    return r0, r0 + side, c0, c0 + side


def cell_acres(lat, lon) -> float:
    dlat, dlon = abs(float(np.median(np.diff(lat)))), abs(float(np.median(np.diff(lon))))
    return dlat * 111320.0 * dlon * 111320.0 * math.cos(math.radians(float(np.mean(lat)))) / ACRE_M2


def scores(f, k: int) -> dict:
    S = f["start"]
    P, T = f["masks"][k - 1] | S, f["truth"][k - 1] | S
    new_p, new_t = P & ~S, T & ~S
    either = int((new_p | new_t).sum())
    acres = cell_acres(f["lat"], f["lon"])
    return dict(forecast_acres=P.sum() * acres, truth_acres=T.sum() * acres, start_acres=S.sum() * acres,
                growth_iou=(new_p & new_t).sum() / either if either else None,
                fire_iou=(P & T).sum() / (P | T).sum() if either else None)


def wind_of(f, k: int):
    u, v = float(np.nanmean(f["ch"]("wn_u10", k - 1))), float(np.nanmean(f["ch"]("wn_v10", k - 1)))
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    toward = math.degrees(math.atan2(u, v)) % 360.0
    return math.hypot(u, v), COMPASS[int((toward + 11.25) // 22.5) % 16]


def relief(elev: np.ndarray) -> np.ndarray:
    e = ndi.zoom(np.nan_to_num(elev, nan=float(np.nanmean(elev))), UP, order=3)
    rgb = LightSource(azdeg=315, altdeg=40).shade(e, cmap=TERRAIN, blend_mode="soft", vert_exag=2.0, dx=CELL_M / UP,
                                                  dy=CELL_M / UP, vmin=float(e.min()), vmax=float(e.max()))
    return rgb[..., :3]


def base_map(ax, rel, f, box) -> tuple:
    r0, r1, c0, c1 = box
    n = r1 - r0
    ext = (-0.5, n - 0.5, n - 0.5, -0.5)
    ax.imshow(np.flipud(rel[r0 * UP:r1 * UP, c0 * UP:c1 * UP]), extent=ext, interpolation="bilinear")
    nb = np.flipud(f["nonburn"][r0:r1, c0:c1]).astype(float)
    ax.imshow(np.dstack([np.zeros(nb.shape + (3,)), nb * NB_ALPHA]), extent=ext, interpolation="nearest")
    wa = np.flipud(f["water"][r0:r1, c0:c1]).astype(float)
    ax.imshow(np.dstack([np.ones(wa.shape + (3,)) * np.array(to_rgb(WATER_C)), wa]), extent=ext, interpolation="nearest")
    ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#c9c9c6")
    return ext


def layer(ax, rgba, box, ext):
    r0, r1, c0, c1 = box
    ax.imshow(np.flipud(rgba[r0:r1, c0:c1]), extent=ext, interpolation="nearest")


def tint(mask, color, alpha):
    rgba = np.zeros(mask.shape + (4,))
    rgba[mask, :3] = to_rgb(color); rgba[mask, 3] = alpha
    return rgba


def outline(ax, mask, box, color, lw):
    r0, r1, c0, c1 = box
    m = np.flipud(mask[r0:r1, c0:c1]).astype(float)
    if m.any():
        ax.contour(m, levels=[0.5], colors=[color], linewidths=lw)


def step_rgb(k: int) -> np.ndarray:
    x = (min(max(k, 1), STEPS) - 1) / (STEPS - 1) * (len(RAMP) - 1)
    i = min(int(math.floor(x)), len(RAMP) - 2)
    a, b = np.array(to_rgb(RAMP[i])), np.array(to_rgb(RAMP[i + 1]))
    return a + (x - i) * (b - a)


def arrival_rgba(codes: np.ndarray, step: int) -> np.ndarray:
    rgba = np.zeros(codes.shape + (4,))
    st = codes == 255
    rgba[st, :3] = to_rgb(START_C); rgba[st, 3] = 220 / 255 * FIRE_OPACITY
    for k in range(1, step + 1):
        m = codes == k
        rgba[m, :3] = step_rgb(k); rgba[m, 3] = FIRE_OPACITY
    return rgba


def overlay_rgba(start, pred, truth) -> np.ndarray:
    code = np.zeros(start.shape, int)
    code[start] = 1
    new_t, new_p = truth & ~start, pred & ~start
    code[new_t & ~new_p], code[new_p & ~new_t], code[new_t & new_p] = 2, 3, 4
    rgba = np.zeros(start.shape + (4,))
    for c, hexc in OVERLAY.items():
        rgba[code == c, :3] = to_rgb(hexc); rgba[code == c, 3] = 0.68
    return rgba


def wind_arrows(ax, u, v, box, n_arrows=3):
    r0, r1, c0, c1 = box
    n = r1 - r0
    u, v = u[r0:r1, c0:c1], v[r0:r1, c0:c1]
    every = n / n_arrows
    top = max(float(np.nanmax(np.hypot(u, v))), 1.0)
    for i in range(n_arrows):
        for j in range(n_arrows):
            rr, cc = int((i + 0.5) * every), int((j + 0.5) * every)
            uu, vv = float(u[rr, cc]), float(v[rr, cc])
            spd = math.hypot(uu, vv)
            if not np.isfinite(spd) or spd < 0.3:
                continue
            length = min(0.95 * every * math.sqrt(spd / top), 0.95 * every)
            dx, dy = uu / spd * length, -vv / spd * length
            x, y = cc, n - 1 - rr
            a = FancyArrowPatch((x - dx / 2, y - dy / 2), (x + dx / 2, y + dy / 2), arrowstyle="-|>",
                                mutation_scale=9, color=INK, lw=1.6, zorder=5)
            a.set_path_effects([pe.withStroke(linewidth=3.8, foreground="white")])
            ax.add_patch(a)


def input_map(fig, rect, key, lab, f, box, rel):
    S, ch = f["start"], f["ch"]
    r0, r1, c0, c1 = box
    ax = fig.add_axes(rect)
    ext = base_map(ax, rel, f, box)
    fig.text(rect[0], rect[1] + rect[3] + 0.016, lab, fontsize=9.5, fontweight="bold", color=INK, va="center")
    edge = lambda: (outline(ax, S, box, "white", 1.2), outline(ax, S, box, INK, 0.6))
    if key == "start":
        layer(ax, tint(S, START_C, 0.86), box, ext)
        layer(ax, tint(f["detect"], DET_C, 1.0), box, ext)
        return
    if key == "fuel":
        code = ch("fbfm_mode")
        rgba = np.zeros(code.shape + (4,))
        for _, lo, hi, col in FUEL_GROUPS:
            m = (code >= lo) & (code <= hi)
            rgba[m, :3] = to_rgb(col); rgba[m, 3] = 0.9
        layer(ax, rgba, box, ext); edge()
        return
    if key == "frp":
        v = np.nan_to_num(ch("frp")); v = np.where(v > 0, v, np.nan)
        sub = v[r0:r1, c0:c1]
        hi = float(np.nanmax(sub)) if np.isfinite(sub).any() else 1.0
        norm = LogNorm(max(hi / 300.0, 1e-2), max(hi, 1.0))
        layer(ax, tint(S, START_C, 0.55), box, ext)
    else:
        v = dict(wind=lambda: np.hypot(ch("wn_u10"), ch("wn_v10")), rh=lambda: ch("rh2"), elev=lambda: ch("elev"),
                 canopy=lambda: 100.0 * ch("cc"), wfpi=lambda: ch("wfpi"))[key]()
        sub = v[r0:r1, c0:c1]
        lo, hi = (float(np.nanpercentile(sub, 2)), float(np.nanpercentile(sub, 98))) if np.isfinite(sub).any() else (0, 1)
        if key in ("wind", "canopy", "wfpi"):
            lo = 0.0
        if key == "rh":
            lo, hi = 0.0, 100.0
        norm = plt.Normalize(lo, max(hi, lo + 1e-6))
    cmap = INPUT_CMAP[key]
    rgba = plt.get_cmap(cmap)(norm(np.where(f["water"], np.nan, v)))
    rgba[..., 3] = np.where(np.isfinite(v) & ~f["water"], 0.92 if key == "frp" else 0.8, 0.0)
    layer(ax, rgba, box, ext)
    if key != "frp":
        edge()
    if key == "wind":
        wind_arrows(ax, ch("wn_u10"), ch("wn_v10"), box)
    cax = fig.add_axes([rect[0] + rect[2] * 0.08, rect[1] - 0.020, rect[2] * 0.84, 0.008])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    fmt = lambda x: f"{x:,.0f}" if abs(norm.vmax) >= 10 else f"{x:.1f}"
    cb.set_ticks([norm.vmin, norm.vmax]); cb.ax.set_xticklabels([fmt(norm.vmin), fmt(norm.vmax)])
    cb.ax.minorticks_off(); cb.ax.tick_params(labelsize=7.5, colors=INK, length=2, pad=1)


def timeline(fig, x, y, w, h, step):
    ax = fig.add_axes([x, y, w, h])
    for k in range(1, STEPS + 1):
        ax.add_patch(Rectangle((k - 1, 0), 1, 1, color=step_rgb(k) if k <= step else "#e3e5e8", lw=0))
    ax.set_xlim(0, STEPS); ax.set_ylim(0, 1); ax.axis("off")
    for day in range(1, 7):
        fig.text(x + w * (2 * day) / STEPS, y - 0.03, f"day {day}", fontsize=10.5, color=MUTED, ha="right", va="center")


def legend(fig, x, y, dy=0.036, fs=10.5):
    rows = [("patch", START_C, "fire at the forecast start"), ("ramp", None, "burn, pale early, dark late"),
            ("patch", OVERLAY[4], "forecast burn that really burned"), ("patch", OVERLAY[2], "real burn the forecast missed"),
            ("patch", OVERLAY[3], "forecast burn that did not happen"), ("patch", DET_C, "satellite fire detections")]
    for i, (kind, col, lab) in enumerate(rows):
        yy = y - i * dy
        if kind == "patch":
            fig.add_artist(Rectangle((x, yy - 0.011), 0.016, 0.022, transform=fig.transFigure, fc=col, ec="none"))
        else:
            ax = fig.add_axes([x, yy - 0.011, 0.016, 0.022])
            ax.imshow(np.array([[step_rgb(k) for k in range(1, STEPS + 1)]]), aspect="auto"); ax.axis("off")
        fig.text(x + 0.024, yy, lab, fontsize=fs, color=INK, va="center")


def frame_figure(f, step, box, rel):
    """One frame as an open matplotlib figure (no file I/O)."""
    S, meta = f["start"], f["meta"]
    fig = plt.figure(figsize=(SLIDE_W, SLIDE_H))
    fig.text(0.012, 0.955, meta["name"], fontsize=15, fontweight="bold", color=INK, va="center")
    sh = 0.50; side = sh * SLIDE_H / SLIDE_W; y0 = 0.375
    th = 0.18; tw = th * SLIDE_H / SLIDE_W; ty = 0.112; tgap = 0.0105
    name = model_label(f)
    for i, lab in enumerate([f"{name} forecast", "Ground truth",
                             "Forecast against ground truth"]):
        x = 0.02 + i * (side + 0.012)
        ax = fig.add_axes([x, y0, side, sh])
        ext = base_map(ax, rel, f, box)
        if i == 0:
            layer(ax, arrival_rgba(f["arr"], step), box, ext)
        elif i == 1:
            layer(ax, arrival_rgba(f["obs"], step), box, ext)
        elif step == 0:
            layer(ax, tint(S, OVERLAY[1], 0.68), box, ext)
        else:
            layer(ax, overlay_rgba(S, f["masks"][step - 1] | S, f["truth"][step - 1] | S), box, ext)
        fig.text(x, y0 + sh + 0.026, lab, fontsize=13, fontweight="bold", color=INK, va="center")
    fig.text(0.02, ty + th + 0.052, "Inputs at the forecast start", fontsize=11.5, color=MUTED, va="center")
    for i, (key, lab) in enumerate(INPUTS):
        input_map(fig, [0.02 + i * (tw + tgap), ty, tw, th], key, lab, f, box, rel)
    xi = 0.02 + 3 * (side + 0.012) + 0.02
    w = 0.975 - xi
    t = meta["t_labels"][step - 1] if step else meta["t_inputs"][0]
    fig.text(xi, 0.875, "forecast start" if step == 0 else f"+{12 * step} h", fontsize=30, fontweight="bold",
             color=INK, va="center")
    ts = pd.Timestamp(t)      # %-d is a POSIX extension: MSVC raises on it
    fig.text(xi, 0.81, f"{ts.day} {ts.strftime('%b %Y')}", fontsize=14, color=MUTED, va="center")
    timeline(fig, xi, 0.725, w, 0.03, step)
    sc = scores(f, max(step, 1))
    if step == 0:
        rows = [("Fire at start", f"{sc['start_acres']:,.0f} acres")]
    else:
        num = lambda v: "" if v is None else f"{v:.2f}"
        rows = [(name, f"{sc['forecast_acres']:,.0f} acres"), ("Ground truth", f"{sc['truth_acres']:,.0f} acres"),
                ("Growth IoU", num(sc["growth_iou"])), ("Whole fire IoU", num(sc["fire_iou"]))]
        wind = wind_of(f, step)
        if wind:
            rows.append(("Wind", f"{wind[0]:.1f} m/s toward {wind[1]}"))
    for j, (a, b) in enumerate(rows):
        fig.text(xi, 0.615 - j * 0.047, a, fontsize=12.5, color=INK, va="center")
        fig.text(xi + w, 0.615 - j * 0.047, b, fontsize=12.5, color=INK, va="center", ha="right", fontweight="bold")
    legend(fig, 0.02 + 8 * (tw + tgap) + 0.012, 0.30)
    return fig


def frame(f, step, box, rel) -> Image.Image:
    """One frame rasterized, footer included."""
    fig = frame_figure(f, step, box, rel)
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=DPI, facecolor="white"); plt.close(fig)
    buf.seek(0)
    return footer(Image.open(buf).convert("RGB"))


def footer(im: Image.Image) -> Image.Image:
    from PIL import ImageDraw, ImageFont
    from matplotlib import font_manager
    W, H = im.size
    strip, lh = int(round(0.115 * H)), int(round(0.085 * H))
    logo = Image.open(LOGO).convert("RGBA")
    lw = int(round(lh * logo.width / logo.height))
    logo = logo.resize((lw, lh), Image.LANCZOS)
    font = ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold")),
                              max(int(round(0.026 * H)), 8))
    out = Image.new("RGB", (W, H + strip), "white"); out.paste(im, (0, 0))
    d = ImageDraw.Draw(out)
    box = d.multiline_textbbox((0, 0), LAB, font=font, spacing=int(0.008 * H))
    gap, right = int(0.010 * W), W - int(0.025 * W)
    x0 = right - (box[2] - box[0]) - gap - lw; yc = H + (strip - int(0.02 * H)) // 2
    out.paste(logo, (x0, yc - lh // 2), logo)
    d.multiline_text((x0 + lw + gap, yc), LAB, font=font, fill=(31, 31, 29), anchor="lm", spacing=int(0.008 * H))
    return out


def save_gif(frames, path, durations):
    w, h = frames[0].size
    sheet = Image.new("RGB", (w, h * len(frames)))
    for i, fr in enumerate(frames):
        sheet.paste(fr, (0, i * h))
    pal = sheet.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [fr.quantize(palette=pal, dither=Image.Dither.NONE) for fr in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=False, disposal=1)


def fire_gif(bundle, out=None) -> Path:
    f = load(bundle)
    box, rel = crop(f), relief(f["elev"])
    n = f["meta"]["length"]
    frames = [frame(f, step, box, rel) for step in range(0, n + 1)]
    out = Path(out) if out else Path(bundle).with_suffix(".gif")
    save_gif(frames, out, [1200] + [700] * (len(frames) - 2) + [3000])
    frames[-1].save(out.with_suffix(".png"))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    print("wrote", fire_gif(a.bundle, a.out))
