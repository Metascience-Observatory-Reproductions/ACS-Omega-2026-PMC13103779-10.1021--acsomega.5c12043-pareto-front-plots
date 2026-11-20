"""Read the plotted dots of Figures 6 and 7 out of the article PDF and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as
sources/10.1021--acsomega.5c12043.pdf (open access, not redistributed with this repository).
Writes the two CSV files that the other scripts of this repository read:

  axes.csv     tick marks of the two plots: PDF coordinate (pt) and the tick label
  <name>.csv   one row per plotted dot, in the order in which the PDF draws them (which is the order
               of the plotted data): figure, series, dot number, draw order, PDF x and y (pt) and the
               values read off the axes (Power Regulation Deviation Rate in %, Annual Profit in 10^4 Yuan)

How it works: Figures 6 and 7 are MATLAB plots on page 8. Every data dot is a filled circle
(four Bezier curves, 3.59 pt wide), and its centre is the centre of its bounding box. The legend key
is a slightly larger circle (3.93 pt) and is not exported; the green shapes inside the yellow
Knee-Region disc of Figure 7 are blended copies of blue dots and are not exported either.
The axes are calibrated from the tick marks (short dark lines; the tick labels are outlines, not
text, so the labels 0-5 and 60-90 are read from the printed figure): value = a + b * coordinate,
fitted by least squares; the largest tick residual is printed.

Run:  python extract_figure_points.py
"""

import csv
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1021--acsomega.5c12043.pdf"
OUT = HERE / "ACS-Omega-2026-PMC13103779-10.1021--acsomega.5c12043-pareto-front-plots.csv"
AXES = HERE / "axes.csv"
PAGE = 8
X_LABELS = [0, 1, 2, 3, 4, 5]                   # x tick labels left to right
Y_LABELS = [60, 65, 70, 75, 80, 85, 90]         # y tick labels bottom to top
DARK = (0.15, 0.15, 0.15)
# fill colour of the data dots -> (figure, series)
SERIES = {(0.8, 0.4, 0.2): ("Figure 6", "NSGA-III"), (0.2, 0.6, 0.8): ("Figure 7", "IKR-NSGA-III")}


def dots_and_ticks(page):
    """Data dots (drawing order) and the short dark tick marks of both plots."""
    dots, xt, yt = [], [], []
    order = 0
    for d in page.get_drawings(extended=True):
        if "rect" not in d or "items" not in d:
            continue
        order += 1
        r, ops = d["rect"], [it[0] for it in d["items"]]
        fill = tuple(round(float(v), 2) for v in (d.get("fill") or ()))
        if d.get("type") == "f" and ops == ["c"] * 4 and abs(r.width - 3.59) < 0.05 and fill in SERIES:
            dots.append({"order": order, "fill": fill, "x": (r.x0 + r.x1) / 2, "y": (r.y0 + r.y1) / 2})
        elif d.get("type") == "f" and set(ops) == {"l"} and fill == DARK and r.x0 < 300:
            if abs(r.width - 2.46) < 0.1 and r.height < 0.5 and r.x0 < 80:      # y-axis tick (left edge)
                yt.append(round((r.y0 + r.y1) / 2, 3))
            elif abs(r.height - 2.46) < 0.1 and r.width < 0.5:                   # x-axis tick
                xt.append((round((r.x0 + r.x1) / 2, 3), round(r.y1, 1)))
    return dots, xt, yt


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    dots, xt, yt = dots_and_ticks(page)
    yt = sorted(set(yt))
    cut = int(np.argmax(np.diff(yt))) + 1                       # large gap between the two plots
    ygroups = {"Figure 6": yt[:cut][::-1], "Figure 7": yt[cut:][::-1]}      # bottom to top, i.e. 60 ... 90
    # x ticks sit on both the bottom and the top frame line of each plot: keep the bottom ones
    bottoms = sorted({y for _, y in xt})
    bottom = {"Figure 6": bottoms[1], "Figure 7": bottoms[3]}
    xgroups = {fig: sorted({x for x, y in xt if y == bottom[fig]}) for fig in bottom}
    out, axes_rows, cal = [], [], {}
    for fig in ("Figure 6", "Figure 7"):
        ytk, xtk = ygroups[fig], xgroups[fig]
        assert len(ytk) == len(Y_LABELS) and len(xtk) == len(X_LABELS), (fig, len(ytk), len(xtk))
        by, ay = np.polyfit(ytk, Y_LABELS, 1)
        bx, ax = np.polyfit(xtk, X_LABELS, 1)
        cal[fig] = (ax, bx, ay, by)
        print(f"{fig}: x = {ax:.5f} + {bx:.6f} * x_pt (largest tick residual {np.abs(ax + bx * np.array(xtk) - X_LABELS).max():.1e}); "
              f"y = {ay:.5f} + {by:.6f} * y_pt (largest tick residual {np.abs(ay + by * np.array(ytk) - Y_LABELS).max():.1e})")
        for v, lab in zip(xtk, X_LABELS):
            axes_rows.append({"figure": fig, "axis": "x", "tick_pt": f"{v:.3f}", "tick_label": lab})
        for v, lab in zip(ytk, Y_LABELS):
            axes_rows.append({"figure": fig, "axis": "y", "tick_pt": f"{v:.3f}", "tick_label": lab})
    count = {}
    for d in sorted(dots, key=lambda d: d["order"]):
        fig, series = SERIES[d["fill"]]
        ax, bx, ay, by = cal[fig]
        count[fig] = count.get(fig, 0) + 1
        out.append({"figure": fig, "series": series, "dot": count[fig], "draw_order": d["order"],
                    "x_pt": f"{d['x']:.4f}", "y_pt": f"{d['y']:.4f}",
                    "Power Regulation Deviation Rate (%)": f"{ax + bx * d['x']:.6f}",
                    "Annual Profit (10^4 Yuan)": f"{ay + by * d['y']:.6f}"})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(axes_rows[0]))
        w.writeheader()
        w.writerows(axes_rows)
    print(f"wrote {OUT.name}: {count} dots; wrote {AXES.name}")


if __name__ == "__main__":
    main()
