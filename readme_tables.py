"""Print the HTML table of the README (published vs generated values) from compare.csv.

Run:  python readme_tables.py
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "compare.csv", encoding="utf-8")))
# blocks of consecutive rows with the same first stream position of x
blocks = []
for r in rows:
    key = (r["figure"], int(r["stream_position_x"]) // 50 if r["figure"] == "Figure 6" else (0 if int(r["stream_position_x"]) < 150 else 300))
    if blocks and blocks[-1][0] == key:
        blocks[-1][1].append(r)
    else:
        blocks.append((key, [r]))


def cell(v):
    return f"{float(v):.4f}"


out = ["<table>", "<tr><th rowspan=\"2\">Figure, dot</th><th rowspan=\"2\">draws (x, y)</th>"
       "<th colspan=\"2\">Power Regulation Deviation Rate (%)</th><th colspan=\"2\">Annual Profit (10<sup>4</sup> Yuan)</th></tr>",
       "<tr><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>"]
merged = {}
for (fig, _), rs in blocks:
    merged.setdefault((fig, rs[0]["stream_position_x"] if fig == "Figure 7" else "x"), []).extend(rs)
for (fig, _), rs in merged.items():
    if fig == "Figure 6":
        pass
    for part, sel in (("first", rs[:3]), ("last", rs[-2:])):
        for r in sel:
            out.append(f"<tr><td>{fig}, {r['dot']}</td><td>{r['stream_position_x']}, {r['stream_position_y']}</td>"
                       f"<td>{cell(r['x_published'])}</td><td>{cell(r['x_generated'])}</td>"
                       f"<td>{cell(r['y_published'])}</td><td>{cell(r['y_generated'])}</td></tr>")
        if part == "first":
            out.append(f"<tr><td colspan=\"6\" align=\"center\">{len(rs) - 5} more dots of this group in compare.csv</td></tr>")
out.append("</table>")
print("\n".join(out))
