"""Consistency checks on the plotted dots of Figures 6 and 7 that need no generator (1-4, 6-8), plus
the fit of round constants to the generated draws (5). Needs numpy; item 7 also reads
sources/10.1021--acsomega.5c12043.pdf when it is present (PyMuPDF).

Run:  python checks.py        (run replay.py first for compare.csv)
"""

import csv
from pathlib import Path

import numpy as np

from replay import KEEP, RECIPE, XCOL, YCOL, DATA, matlab_randn

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
axes = list(csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")))
dots = {f: np.array([[float(r[XCOL]), float(r[YCOL])] for r in rows if r["figure"] == f]) for f in ("Figure 6", "Figure 7")}
z = matlab_randn(800, 123)


def calib(fig, ax):
    t = np.array([[float(r["tick_pt"]), float(r["tick_label"])] for r in axes if r["figure"] == fig and r["axis"] == ax])
    return np.polyfit(t[:, 0], t[:, 1], 1), t


print("1. Axis calibration (tick marks of axes.csv; largest residual of a tick label, in axis units)")
for fig in dots:
    for ax in ("x", "y"):
        (b, a), t = calib(fig, ax)
        print(f"   {fig} {ax}: {len(t)} ticks, {b:+.6f} units per pt, largest residual {np.abs(a + b * t[:, 0] - t[:, 1]).max():.1e}")

print("\n2. Dots read from the PDF")
for fig, d in dots.items():
    print(f"   {fig}: {len(d)} dots; deviation rate {d[:, 0].min():.3f} to {d[:, 0].max():.3f} %, "
          f"annual profit {d[:, 1].min():.2f} to {d[:, 1].max():.2f} (10^4 Yuan)")

print("\n3. Are the plotted points a set of non-dominated solutions? (maximise profit, minimise deviation rate)")
for fig, d in dots.items():
    dom = 0
    for i in range(len(d)):
        better = (d[:, 1] >= d[i, 1]) & (d[:, 0] <= d[i, 0]) & ((d[:, 1] > d[i, 1]) | (d[:, 0] < d[i, 0]))
        dom += bool(better.any())
    r = np.corrcoef(d[:, 0], d[:, 1])[0, 1]
    print(f"   {fig}: {dom} of {len(d)} dots are dominated by another dot of the same figure "
          f"({len(d) - dom} on the front); correlation of the two objectives r = {r:+.3f}")

print("\n4. Draws without a dot (generated points whose x lies outside the kept interval)")
dropped, shown_x = [], []
for fig, px0, py0, mx, sx, my, sy, n in RECIPE:
    x = mx + sx * z[px0:px0 + n]
    y = my + sy * z[py0:py0 + n]
    keep = (x >= KEEP[0]) & (x <= KEEP[1])
    for i in np.where(~keep)[0]:
        dropped.append((fig, px0 + i, x[i], y[i]))
    shown_x += list(x[keep])
    print(f"   {fig}, draws {px0}-{px0 + n - 1} (x) and {py0}-{py0 + n - 1} (y): {n} points, {int((~keep).sum())} without a dot")
inside = [(f, p, x, y) for f, p, x, y in dropped if 0 <= x <= 5 and 60 <= y <= 90]
print(f"   {len(dropped)} points without a dot; {len(inside)} of them lie inside the axes limits (x 0-5, y 60-90), "
      f"so axis clipping alone does not explain them")
below = max(x for _, _, x, _ in dropped if x < 2.5)
above = min(x for _, _, x, _ in dropped if x > 2.5)
print(f"   dots exist for every generated point with x from {min(shown_x):.3f} to {max(shown_x):.3f}; "
      f"points without a dot have x <= {below:.3f} or x >= {above:.3f}, so any cut-offs between "
      f"{below:.3f}-{min(shown_x):.3f} and {max(shown_x):.3f}-{above:.3f} give the same figure (0.5 and 4.5 are used in replay.py)")

print("\n5. Least-squares fit of each series' dots to the generated draws (value = a + b z) vs the round constants used")
for fig in dots:
    d, pos = dots[fig], 0
    for f, px0, py0, mx, sx, my, sy, n in RECIPE:
        if f != fig:
            continue
        keep = (mx + sx * z[px0:px0 + n] >= KEEP[0]) & (mx + sx * z[px0:px0 + n] <= KEEP[1])
        idx = np.arange(n)[keep]
        part, pos = d[pos:pos + len(idx)], pos + len(idx)
        for col, p0, m, s, name in ((0, px0, mx, sx, "x"), (1, py0, my, sy, "y")):
            A = np.vstack([np.ones(len(idx)), z[p0 + idx]]).T
            a, b = np.linalg.lstsq(A, part[:, col], rcond=None)[0]
            print(f"   {fig}, draws {p0}-{p0 + n - 1}, {name}: {len(idx)} dots, fit {a:.5f} + {b:.5f} z (round constants {m} + {s} z)")

print("\n6. Statements of the paper checked against Tables 3 and 4 (Comparative Statistical Analysis)")
ikr = {"dev": [3.36, 2.28, 4.24], "rev": [86.4, 81.1, 95.4], "inc": [78.8, 75.9, 85.8]}
nsga = {"dev": [3.13, 3.91, 4.21], "rev": [78.6, 82.9, 89.1], "inc": [71.5, 74.1, 79.6]}
print(f"   Typical Day 3 comprehensive income: +{(ikr['inc'][2] / nsga['inc'][2] - 1) * 100:.1f} % "
      f"(total revenue from ammonia: +{(ikr['rev'][2] / nsga['rev'][2] - 1) * 100:.1f} %); the text says 'approximately 7.1%' for comprehensive income")
m1, m2 = np.mean(ikr["dev"]), np.mean(nsga["dev"])
print(f"   average tracking deviation rate over the three days: IKR {m1:.3f} %, NSGA-III {m2:.3f} %, "
      f"a decrease of {(1 - m1 / m2) * 100:.1f} %; the text says 13 %; it is higher for IKR on Days 1 and 3")

print("\n7. Knee-Region disc of Figure 7 (yellow disc in the PDF) vs the generating constants")
pdf = HERE / "sources" / "10.1021--acsomega.5c12043.pdf"
if pdf.exists():
    import fitz
    page = fitz.open(str(pdf))[7]
    for dd in page.get_drawings(extended=True):
        if "rect" in dd and dd.get("type") == "f" and dd.get("fill") and abs(dd["fill"][0] - 1.0) < 0.01 \
                and abs(dd["fill"][1] - 0.902) < 0.01 and 30 < dd["rect"].width < 60:
            r = dd["rect"]
            (bx, ax), _ = calib("Figure 7", "x")
            (by, ay), _ = calib("Figure 7", "y")
            cx, cy = ax + bx * (r.x0 + r.x1) / 2, ay + by * (r.y0 + r.y1) / 2
            print(f"   disc centre ({cx:.3f} %, {cy:.2f} x 10^4 Yuan), half-width {abs(bx) * r.width / 2:.3f} % and "
                  f"half-height {abs(by) * r.height / 2:.2f} x 10^4 Yuan; the generating means are 2.5 and 75")
else:
    print("   (PDF not in sources/: skipped)")

print("\n8. Text of the figure captions vs the data")
print("   Figure 6 caption: 'uniformly distributed nondominated solutions'; the 197 dots are generated from normal draws "
      "(item 5) and are not a front (item 3)")

print("\n9. The NumPy randn replay vs MATLAB itself (matlab_randn_seed123_0-799.txt: rng(123); randn(800,1) exported from MATLAB R2026b)")
ex = np.loadtxt(HERE / "matlab_randn_seed123_0-799.txt")
print(f"   largest |replay - MATLAB| over draws 0-799: {np.abs(ex - z).max():.1e}")
