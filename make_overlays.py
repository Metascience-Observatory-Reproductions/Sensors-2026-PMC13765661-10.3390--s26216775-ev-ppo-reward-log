"""Draw RewardLog_AllSeeds.csv on the published Figure 3 and compare.

Reads the Figure 3 raster from the article PDF (sources/10.3390--s26216775.pdf, page 14, the
only image on the page), RewardLog_AllSeeds.csv and compare.csv. Writes

    overlays/figure_3_overlay.png       published figure | same figure with the file's curve
    figure_3_published_trace.csv        the published smoothed-mean line, read off the image
    figure_comparison.csv               published line vs the file's curve, per episode checked

The file's curve is computed as the supplementary PDF (Section S3) describes Figure 3: average
the 10 seeds per episode, then a 50-episode exponential moving average; the band is one standard
deviation across seeds (smoothed the same way). The axis calibration comes from the figure's
own tick marks (constants below); nothing is fitted to the data. The figure's y axis stops at
0; the right panel extends the canvas downwards on the same scale so the file's values (all
below -0.18) can be drawn.
"""

import csv
from pathlib import Path

import fitz  # PyMuPDF
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26216775.pdf"
PAGE = 13                                   # 0-based: page 14 of the PDF

# Axis calibration, in pixels of the embedded image (5634 x 2459), measured on the tick marks
# of the main panel. y: tick "0.8" at row 358.0, tick "0.0" at row 2059.5 (centres of the
# 4-6 px tick lines). x: tick "500" at column 1113.5, tick "2000" at column 3033.5.
Y_PX = (2059.5, 358.0)
Y_VAL = (0.0, 0.8)
X_PX = (1113.5, 3033.5)
X_VAL = (500.0, 2000.0)
TOL = 0.01                                  # reading accuracy: about the line's width (~20 px)
CHECK_EPISODES = [25, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200,
                  1300, 1400, 1500, 1600, 1700, 1850, 1900, 1990]
SCALE = 0.475                               # 446 pt wide image -> about 6 px per point


def x_px(ep):
    return X_PX[0] + (ep - X_VAL[0]) * (X_PX[1] - X_PX[0]) / (X_VAL[1] - X_VAL[0])


def y_px(v):
    return Y_PX[0] + (v - Y_VAL[0]) * (Y_PX[1] - Y_PX[0]) / (Y_VAL[1] - Y_VAL[0])


def y_val(px):
    return Y_VAL[0] + (px - Y_PX[0]) * (Y_VAL[1] - Y_VAL[0]) / (Y_PX[1] - Y_PX[0])


def ema(x, span=50):
    a = 2 / (span + 1)
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def load_file():
    vals = np.zeros((10, 2000))
    with open(HERE / "RewardLog_AllSeeds.csv", newline="") as f:
        for r in csv.DictReader(f):
            vals[int(r["seed"]), int(r["episode"]) - 1] = float(r["mean_reward"])
    reproduced = set()
    with open(HERE / "compare.csv", newline="") as f:
        for r in csv.DictReader(f):
            if f"{float(r['generated']):.4f}" == r["published"]:
                reproduced.add((int(r["seed"]), int(r["episode"])))
    return vals, reproduced


def figure_image():
    doc = fitz.open(PDF)
    page = doc[PAGE]
    xref = page.get_images()[0][0]
    pix = fitz.Pixmap(doc, xref)
    if pix.n - pix.alpha != 3:
        pix = fitz.Pixmap(fitz.csRGB, pix)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3]
    return img.copy()


def trace_line(img):
    """Published smoothed-mean line: dark navy pixels (legend colour about RGB 0, 80, 120)."""
    r, g, b = (img[..., i].astype(int) for i in range(3))
    mask = (r < 35) & (g > 55) & (g < 105) & (b > 90) & (b < 145)
    out = []
    for ep in CHECK_EPISODES:
        c = int(round(x_px(ep)))
        rows = np.where(mask[:2050, c - 1:c + 2].any(axis=1))[0]
        out.append((ep, c, len(rows), float(y_val(np.median(rows))) if len(rows) else float("nan")))
    return out


def main():
    vals, reproduced = load_file()
    n_rep = len(reproduced)
    mean = ema(vals.mean(axis=0))
    sd = ema(vals.std(axis=0, ddof=1))
    img = figure_image()
    trace = trace_line(img)

    with open(HERE / "figure_3_published_trace.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "image_column", "line_pixels", "published_smoothed_mean"])
        for ep, c, n, v in trace:
            w.writerow([ep, c, n, f"{v:.4f}"])
    agree = 0
    with open(HERE / "figure_comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["panel", "episode", "published_smoothed_mean", "file_smoothed_mean",
                    "difference", "within_tolerance", "tolerance"])
        for ep, c, n, v in trace:
            d = v - mean[ep - 1]
            ok = abs(d) <= TOL
            agree += ok
            w.writerow(["Fig. 3 main panel", ep, f"{v:.4f}", f"{mean[ep - 1]:.4f}", f"{d:.4f}",
                        int(ok), TOL])

    # ---- drawing -------------------------------------------------------------------------
    h, w_ = img.shape[:2]
    extra = int(np.ceil(y_px(-0.95) - h)) + 40          # rows to add below the figure
    canvas = np.full((h + extra, w_, 3), 255, dtype=np.uint8)
    canvas[:h] = img
    s = SCALE
    fig, axes = plt.subplots(1, 2, figsize=(2 * w_ * s / 100, (h + extra) * s / 100 + 1.2), dpi=100)
    for ax in axes:
        ax.set_axis_off()
    axes[0].imshow(canvas, extent=(0, w_, h + extra, 0))
    axes[0].set_title("Figure 3 as published", fontsize=40)
    ax = axes[1]
    ax.imshow(canvas, extent=(0, w_, h + extra, 0))
    eps = np.arange(1, 2001)
    px = x_px(eps)
    ax.fill_between(px, y_px(mean - sd), y_px(mean + sd), color="red", alpha=0.18, lw=0,
                    label="file: ±1 SD across seeds (50-ep EMA)")
    ax.plot(px, y_px(mean), color="red", lw=5,
            label=f"file: seed-mean reward, 50-ep EMA ({n_rep:,} reproduced cells)")
    # continue the published y axis on the same scale below 0
    x_axis = X_PX[0] - (X_VAL[0] - 1) * (X_PX[1] - X_PX[0]) / (X_VAL[1] - X_VAL[0])
    ax.plot([x_axis, x_axis], [y_px(0.0), y_px(-0.9)], color="0.4", lw=3, ls=":")
    for v in (-0.2, -0.4, -0.6, -0.8):
        ax.plot([x_axis - 25, x_axis], [y_px(v)] * 2, color="0.4", lw=3)
        ax.text(x_axis - 35, y_px(v), f"{v:.1f}", ha="right", va="center", fontsize=34, color="0.4")
    ax.text(x_axis + 30, y_px(-0.93), "y axis continued below 0 on the figure's own scale",
            fontsize=30, color="0.4", va="center")
    for ep, c, n, v in trace:
        ax.plot(x_px(ep), y_px(v), marker="o", ms=16, mfc="none", mec="black", mew=3)
    ax.plot([], [], marker="o", ms=16, mfc="none", mec="black", mew=3, ls="none",
            label="published smoothed mean, read off the image")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.06), fontsize=30, framealpha=0.95)
    ax.set_title(f"Fig. 3: 0 of {len(trace)} checked episodes within ±{TOL} of the file's curve\n"
                 f"(episode 1990: file {mean[1989]:.3f}, figure {trace[-1][3]:.3f})" if agree == 0 else
                 f"Fig. 3: {agree} of {len(trace)} checked episodes within ±{TOL}", fontsize=36)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = HERE / "overlays"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "figure_3_overlay.png", dpi=100)
    from PIL import Image                   # palette PNG keeps the file under 1 MB
    im = Image.open(out / "figure_3_overlay.png").convert("RGB")
    im = im.resize((im.width * 6 // 10, im.height * 6 // 10), Image.LANCZOS)
    im.quantize(colors=128).save(out / "figure_3_overlay.png", optimize=True)
    print(f"Fig. 3: {agree} of {len(trace)} checked episodes agree within ±{TOL}")
    print("wrote overlays/figure_3_overlay.png, figure_3_published_trace.csv, figure_comparison.csv")


if __name__ == "__main__":
    main()
