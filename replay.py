"""Regenerate the plotted dots of Figures 6 and 7 from MATLAB's randn after rng(123).

Paper: "Collaborative Operation Optimization of a Hybrid Electrolyzer Fleet for an Integrated
Wind-Solar-to-Ammonia System", ACS Omega 11(15), 2026, 22816-22829.
https://doi.org/10.1021/acsomega.5c12043

The values are the positions of the dots in Figures 6 and 7 (page 8), read from the vector graphics
of the article PDF by extract_figure_points.py and written to the CSV next to this script
(Power Regulation Deviation Rate in %, Annual Profit in 10^4 Yuan). This script regenerates them
with NumPy only; the MATLAB program that does the same is

    rng(123);
    x7a = 2.5 + 0.4*randn(150,1);  y7a = 75 + 2*randn(150,1);    % Figure 7, 150 points, draws 1-300
    x7b = 2.5 + 1.8*randn(50,1);   y7b = 75 + 7*randn(50,1);     % Figure 7, 50 more points, draws 301-400
    x6  = 2.5 + 0.8*randn(200,1);  y6  = 75 + 3*randn(200,1);    % Figure 6, 200 points, draws 401-800
    % points with x outside [0.5, 4.5] have no dot: 0 of x7a, 15 of x7b, 3 of x6


and every plotted dot of those two series is compared with the generated point. A dot position in a
PDF has no printed digits: coordinates are stored to about 0.001 pt, so the comparison uses a
tolerance of TOL_PT = 0.005 pt (0.14 % of the 3.59 pt dot diameter), converted to axis units
with the axis calibration (about 0.0001 % deviation rate and 0.0009 x 10^4 Yuan).

MATLAB's randn (Marsaglia-Tsang ziggurat with 256 layers on the Mersenne Twister) is rebuilt here
from its algorithm: two 32-bit words per attempt. It matches an export from MATLAB itself to about
5e-15 over the first 800 draws. rng(123) seeds the Mersenne Twister like np.random.RandomState(123).

Run:  python replay.py      (needs only numpy; writes compare.csv; exits non-zero on any mismatch)
"""

import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "ACS-Omega-2026-PMC13103779-10.1021--acsomega.5c12043-pareto-front-plots.csv"
XCOL, YCOL = "Power Regulation Deviation Rate (%)", "Annual Profit (10^4 Yuan)"
TOL_PT = 0.005
SEED = 123

# (figure, first stream position of x, of y, mean x, sd x, mean y, sd y, points drawn), in drawing order.
# A drawn point gets a dot only when its x lies in KEEP (see the README): the dots of a figure are the
# kept points of its series, series after series.
RECIPE = [
    ("Figure 7", 0, 150, 2.5, 0.4, 75.0, 2.0, 150),
    ("Figure 7", 300, 350, 2.5, 1.8, 75.0, 7.0, 50),
    ("Figure 6", 400, 600, 2.5, 0.8, 75.0, 3.0, 200),
]
KEEP = (0.5, 4.5)


# ---------------------------------------------------------------- MATLAB randn (ziggurat on MT19937)
R_TAIL = 3.6541528853610088        # start of the tail (Marsaglia & Tsang, 256 layers)


def _ziggurat_tables():
    M = 2.0 ** 52
    v = R_TAIL * math.exp(-R_TAIL ** 2 / 2) + math.sqrt(math.pi / 2) * math.erfc(R_TAIL / math.sqrt(2))
    w, k, f = [0.0] * 256, [0.0] * 256, [0.0] * 256
    x1 = R_TAIL
    w[255], f[255] = x1 / M, math.exp(-0.5 * x1 * x1)
    k[0], w[0], f[0] = int(x1 * f[255] / v * M), v / f[255] / M, 1.0
    for i in range(254, 0, -1):
        x = math.sqrt(-2 * math.log(v / x1 + f[i + 1]))
        k[i + 1], w[i], f[i] = int(x / x1 * M), x / M, math.exp(-0.5 * x * x)
        x1 = x
    k[1] = 0.0
    return w, k, f


def matlab_randn(n, seed):
    """n draws of MATLAB's randn after rng(seed).  Per draw: two 32-bit words a, b;
    layer = (b >> 24) + 1 mod 256; mantissa = ((a >> 3) << 24 | b & 0xFFFFFF) - 2**52 (53 bits,
    signed); accepted when below the layer's bound, else a wedge test with one 53-bit uniform
    (two words) or, in the base layer, the tail algorithm (two uniforms per try)."""
    w, k, f = _ziggurat_tables()
    words = np.random.RandomState(seed).randint(0, 2 ** 32, size=int(n * 2.4) + 400, dtype=np.uint32)
    words = [int(x) for x in words]
    pos = 0

    def nxt():
        nonlocal pos
        pos += 1
        return words[pos - 1]

    def u53():
        a, b = nxt() >> 5, nxt() >> 6
        return (a * 67108864.0 + b) / 9007199254740992.0

    out = np.empty(n)
    for j in range(n):
        while True:
            a, b = nxt(), nxt()
            layer = ((b >> 24) + 1) & 255
            q = (((a >> 3) << 24) | (b & 0xFFFFFF)) - 2 ** 52
            x = q * w[layer]
            if abs(q) < k[layer]:
                break
            if layer == 0:                                   # tail
                while True:
                    xx, yy = -math.log(u53()) / R_TAIL, -math.log(u53())
                    if yy + yy >= xx * xx:
                        break
                x = (R_TAIL + xx) if q > 0 else -(R_TAIL + xx)
                break
            if f[layer] + u53() * (f[layer - 1] - f[layer]) < math.exp(-0.5 * x * x):
                break
        out[j] = x
    return out


def axis_scales():
    """Axis units per pt of each figure, from axes.csv (tick marks): used to turn TOL_PT into axis units."""
    rows = list(csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")))
    out = {}
    for fig in ("Figure 6", "Figure 7"):
        sc = {}
        for ax in ("x", "y"):
            t = np.array([[float(r["tick_pt"]), float(r["tick_label"])] for r in rows
                          if r["figure"] == fig and r["axis"] == ax])
            sc[ax] = abs(np.polyfit(t[:, 0], t[:, 1], 1)[0])
        out[fig] = sc
    return out


def main():
    z = matlab_randn(800, SEED)                              # randn(800, 1) after rng(123)
    scale = axis_scales()
    rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
    out, per_fig, worst = [], {}, {"x": 0.0, "y": 0.0}
    for fig in ("Figure 7", "Figure 6"):
        dots = [r for r in rows if r["figure"] == fig]
        gen = []                                                  # generated points that get a dot
        n_drawn = n_dropped = 0
        for f, px0, py0, mx, sx, my, sy, n in RECIPE:
            if f != fig:
                continue
            for i in range(n):
                gx, gy = float(mx + sx * z[px0 + i]), float(my + sy * z[py0 + i])
                n_drawn += 1
                if KEEP[0] <= gx <= KEEP[1]:
                    gen.append((gx, gy, px0 + i, py0 + i))
                else:
                    n_dropped += 1
        assert len(gen) == len(dots), (fig, len(gen), len(dots))
        tol_x, tol_y = TOL_PT * scale[fig]["x"], TOL_PT * scale[fig]["y"]
        ok_n = 0
        for r, (gx, gy, sxp, syp) in zip(dots, gen):              # dots are in drawing = data order
            pubx, puby = float(r[XCOL]), float(r[YCOL])
            dx, dy = pubx - gx, puby - gy
            ok = abs(dx) <= tol_x and abs(dy) <= tol_y
            ok_n += ok
            worst["x"], worst["y"] = max(worst["x"], abs(dx) / scale[fig]["x"]), max(worst["y"], abs(dy) / scale[fig]["y"])
            out.append({"figure": fig, "dot": r["dot"], "draw_order": r["draw_order"],
                        "stream_position_x": sxp, "stream_position_y": syp,
                        "x_published": r[XCOL], "x_generated": repr(gx), "x_diff": "0" if dx == 0 else f"{dx:.2e}",
                        "y_published": r[YCOL], "y_generated": repr(gy), "y_diff": "0" if dy == 0 else f"{dy:.2e}",
                        "within_tolerance": int(ok)})
        per_fig[fig] = (ok_n, len(dots), n_drawn, n_dropped)
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        cols = [c for c in out[0] if c != "within_tolerance"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    for fig, (a, n, n_drawn, n_dropped) in per_fig.items():
        print(f"{fig}: {n_drawn} points drawn, {n_dropped} with x outside {KEEP} left out, {a} of {n} dots "
              f"within {TOL_PT} pt of a generated point (both coordinates)")
    print(f"largest |published - generated|: {worst['x']:.4f} pt in x, {worst['y']:.4f} pt in y")
    tot, n_all = sum(v[0] for v in per_fig.values()), sum(v[1] for v in per_fig.values())
    print(f"\n{tot} of {n_all} plotted dots of Figures 6 and 7 within {TOL_PT} pt of MATLAB rng({SEED}) randn() draws")
    sys.exit(0 if tot == n_all else 1)


if __name__ == "__main__":
    main()
