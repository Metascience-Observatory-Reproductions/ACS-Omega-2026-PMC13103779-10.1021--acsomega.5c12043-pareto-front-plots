"""Overlay the generated points on Figures 6 and 7 of the article PDF.

For each figure: left, the figure as published; right, the same figure with
  - a red ring around every dot that replay.py reproduces,
  - a black + at the generated point (both coordinates of MATLAB rng(123); randn(), converted to the
    figure's axes with the same calibration as extract_figure_points.py),
  - a grey ring around every dot that is not reproduced (none in this paper),
  - a dashed ring with a black + for each generated point that has no dot although it lies inside the
    axes limits (x outside 0.5-4.5, see README),
  - each group labelled with its stream positions and constants.
Writes overlays/figure_6_overlay.png, overlays/figure_7_overlay.png and a close-up of the Knee Region,
overlays/figure_7_zoom_knee-region.png. Needs PyMuPDF, NumPy and matplotlib. Run replay.py first: it
writes compare.csv.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from replay import DATA, KEEP, RECIPE, TOL_PT, XCOL, YCOL, matlab_randn  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1021--acsomega.5c12043.pdf"
OUT = HERE / "overlays"
ZOOM = 6          # render scale (pixels per pt)
PAGE = 8
LABELS = [        # (figure, label, x and y of the label in axis units)
    ("Figure 7", "x: draws 0-149, 2.5 + 0.4 z\ny: draws 150-299, 75 + 2 z", (1.3, 61.0)),
    ("Figure 7", "x: draws 300-349, 2.5 + 1.8 z\ny: draws 350-399, 75 + 7 z", (3.7, 61.0)),
    ("Figure 6", "x: draws 400-599, 2.5 + 0.8 z\ny: draws 600-799, 75 + 3 z", (2.5, 61.0)),
]


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def main():
    OUT.mkdir(exist_ok=True)
    axes = list(csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")))
    cal = {}                                  # (figure, axis) -> (units per pt, units at pt 0)
    for fig in ("Figure 6", "Figure 7"):
        for ax in ("x", "y"):
            t = np.array([[float(r["tick_pt"]), float(r["tick_label"])] for r in axes
                          if r["figure"] == fig and r["axis"] == ax])
            cal[(fig, ax)] = tuple(np.polyfit(t[:, 0], t[:, 1], 1))

    def to_pt(fig, ax, v):                    # axis value -> page coordinate
        b, a = cal[(fig, ax)]
        return (np.asarray(v) - a) / b

    pts = {}                                  # figure -> dots in drawing order
    for r in csv.DictReader(open(DATA, encoding="utf-8")):
        pts.setdefault(r["figure"], []).append({"x": float(r["x_pt"]), "y": float(r["y_pt"]),
                                                "pub": (float(r[XCOL]), float(r[YCOL]))})
    cmp_ = {}
    for r in csv.DictReader(open(HERE / "compare.csv", encoding="utf-8")):
        cmp_.setdefault(r["figure"], {})[int(r["dot"])] = r
    z = matlab_randn(800, 123)

    doc = fitz.open(PDF)
    page = doc[PAGE - 1]
    for fig in ("Figure 6", "Figure 7"):
        dots = pts[fig]
        tol_x, tol_y = TOL_PT * abs(cal[(fig, "x")][0]), TOL_PT * abs(cal[(fig, "y")][0])
        rep, notrep, plus, group = [], [], [], []
        for k, d in enumerate(dots, 1):
            c = cmp_[fig].get(k)
            if c is not None and abs(float(c["x_published"]) - float(c["x_generated"])) <= tol_x \
                    and abs(float(c["y_published"]) - float(c["y_generated"])) <= tol_y:
                rep.append(d)
                gx, gy = float(c["x_generated"]), float(c["y_generated"])
                plus.append((float(to_pt(fig, "x", gx)), float(to_pt(fig, "y", gy))))
                group.append(int(c["stream_position_x"]))
            else:
                notrep.append(d)
        # generated points without a dot that lie inside the axes limits
        left_out = []
        for f, px0, py0, mx, sx, my, sy, n in RECIPE:
            if f != fig:
                continue
            for i in range(n):
                gx, gy = mx + sx * z[px0 + i], my + sy * z[py0 + i]
                if not (KEEP[0] <= gx <= KEEP[1]) and 0 <= gx <= 5 and 60 <= gy <= 90:
                    left_out.append((float(to_pt(fig, "x", gx)), float(to_pt(fig, "y", gy))))
        ytk = [float(r["tick_pt"]) for r in axes if r["figure"] == fig and r["axis"] == "y"]
        xtk = [float(r["tick_pt"]) for r in axes if r["figure"] == fig and r["axis"] == "x"]
        clip = fitz.Rect(40, min(ytk) - 11, max(xtk) + 14, max(ytk) + 29)
        img = render(page, clip)
        ext = [clip.x0, clip.x1, clip.y1, clip.y0]
        w_in = 6.4
        h_in = w_in * clip.height / clip.width + 0.9
        fig_, axs = plt.subplots(1, 2, figsize=(2 * w_in, h_in), dpi=150)
        for ax in axs:
            ax.imshow(img, extent=ext, interpolation="lanczos")
            ax.set_xlim(clip.x0, clip.x1)
            ax.set_ylim(clip.y1, clip.y0)
            ax.axis("off")
        axs[0].set_title(f"{fig} as published", fontsize=11)
        axs[1].set_title(f"{fig}: {len(rep)} of {len(dots)} dots reproduced by MATLAB rng(123); randn()", fontsize=10.5)
        ax = axs[1]
        if notrep:
            ax.scatter([d["x"] for d in notrep], [d["y"] for d in notrep], s=40, facecolors="none",
                       edgecolors="0.55", linewidths=0.7)
        ax.scatter([d["x"] for d in rep], [d["y"] for d in rep], s=40, facecolors="none", edgecolors="#d62728", linewidths=0.8)
        ax.scatter([p[0] for p in plus], [p[1] for p in plus], s=16, marker="+", color="black", linewidths=0.7)
        if left_out:
            ax.scatter([p[0] for p in left_out], [p[1] for p in left_out], s=55, facecolors="none", edgecolors="black",
                       linestyles="--", linewidths=0.7)
            ax.scatter([p[0] for p in left_out], [p[1] for p in left_out], s=16, marker="+", color="black", linewidths=0.7)
        for f, label, (lx, ly) in LABELS:
            if f == fig:
                ax.annotate(label, (float(to_pt(fig, "x", lx)), float(to_pt(fig, "y", ly))), ha="center", va="center",
                            fontsize=5.8, color="#d62728",
                            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#d62728", lw=0.4, alpha=0.92))
        handles = [
            Line2D([], [], ls="", marker="o", mfc="none", mec="#d62728", label="published dot, reproduced"),
            Line2D([], [], ls="", marker="+", color="black", label="generated value"),
            Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published dot, not reproduced"),
        ]
        if left_out:
            handles.append(Line2D([], [], ls="", marker="o", mfc="none", mec="black", mew=0.7,
                                  label="generated point without a dot (x outside 0.5-4.5)"))
        fig_.legend(handles=handles, loc="lower center", ncol=2, fontsize=7.5, frameon=False)
        worst = max(max(abs(float(c["x_published"]) - float(c["x_generated"])) / abs(cal[(fig, "x")][0]),
                        abs(float(c["y_published"]) - float(c["y_generated"])) / abs(cal[(fig, "y")][0]))
                    for c in cmp_[fig].values())
        fig_.text(0.5, 0.115, f"largest |published - generated| in this figure: {worst:.4f} pt", ha="center", fontsize=7, color="0.3")
        fig_.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.17, wspace=0.03)
        fig_.savefig(OUT / f"figure_{fig[-1]}_overlay.png")
        plt.close(fig_)

        if fig == "Figure 7":                  # close-up of the dense Knee Region
            zc = fitz.Rect(162.7 - 4, 514.9 - 4, 201.5 + 4, 553.7 + 4)
            zimg = render(page, zc)
            fz, axz = plt.subplots(figsize=(5.2, 5.2 * zc.height / zc.width + 0.7), dpi=170)
            axz.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
            inside = lambda p: zc.x0 < p[0] < zc.x1 and zc.y0 < p[1] < zc.y1
            rr = [(d["x"], d["y"]) for d in rep if inside((d["x"], d["y"]))]
            pp = [p for p in plus if inside(p)]
            axz.scatter([p[0] for p in rr], [p[1] for p in rr], s=120, facecolors="none", edgecolors="#d62728", linewidths=0.8)
            axz.scatter([p[0] for p in pp], [p[1] for p in pp], s=50, marker="+", color="black", linewidths=0.8)
            axz.set_xlim(zc.x0, zc.x1)
            axz.set_ylim(zc.y1, zc.y0)
            axz.axis("off")
            axz.set_title(f"Figure 7, Knee Region (close-up): {len(rr)} dots with a red ring,\nblack + = generated point", fontsize=8)
            fz.tight_layout()
            fz.savefig(OUT / "figure_7_zoom_knee-region.png")
            plt.close(fz)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
