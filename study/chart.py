"""Write a static, self-contained chart of every segment in the uniform experiment."""

import csv
from pathlib import Path

from .storage import RECORDS


def make_chart(destination: Path):
    with (RECORDS / "uniform.csv").open(encoding="utf8") as source:
        rows = list(csv.DictReader(source))
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="912" viewBox="0 0 1000 912" role="img">',
        "<title>Change in depth contrast after strict selection across 23 segments</title>",
        '<rect width="1000" height="912" rx="14" fill="#f8f8f5"/>',
        '<g font-family="Arial, sans-serif" fill="#1b313a">',
    ]

    def label(x, y, value, size=16, fill="#1b313a", anchor="start", weight=400):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{fill}">{value}</text>'
        )

    def rect(x, y, w, h, color):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" rx="2"/>')

    label(35, 45, "Surface contrast rose in 20 of 23 segments", 30, weight=700)
    label(
        35,
        74,
        "PHerc. 500 P2   /   Native CT profiles   /   266 tiles   /   Strict mask compared with all usable profiles",
        17,
    )
    label(35, 124, "Segment", 16, weight=700)
    label(510, 108, "Change in mean absolute contrast", 16, anchor="middle", weight=700)
    label(799, 124, "Change", 16, anchor="end", weight=700)
    label(949, 124, "Retained", 16, anchor="end", weight=700)
    for tick in range(-2, 9, 2):
        x = 368 + tick * 41
        label(x, 132, str(tick), 14, anchor="middle")
        rect(x, 143, 1, 694, "#819194" if tick == 0 else "#dbe1df")
    for i, row in enumerate(rows):
        y = 162 + i * 30
        gain = float(row["gain"])
        share = int(row["selected"]) / int(row["usable"])
        color = "#026965" if gain >= 0 else "#b64226"
        span = gain * 41
        label(35, y + 5, row["segment"])
        rect(368 + min(0, span), y - 7, max(1, abs(span)), 14, color)
        label(799, y + 5, f"{gain:+.2f}", 16, color, anchor="end", weight=700)
        label(949, y + 5, f"{share:.1%}", 16, anchor="end")
    label(
        35,
        878,
        "The mean change was +3.71 intensity units with equal weight per segment. Retained shows the share of usable profiles.",
        15,
    )
    parts.append("</g></svg>")
    destination.write_text("\n".join(parts) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    make_chart(RECORDS.parent / "figures" / "contrast.svg")
