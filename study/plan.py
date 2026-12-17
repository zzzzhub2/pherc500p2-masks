"""Choose CT tiles without using intensities, inferred fill flags or keep flags."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "evidence"
DATA = ROOT / "src" / "pherc_masks" / "data"
SIDE = 128
STEP = 20


def plan(data=DATA):
    """Sample complete supported tiles outside the earlier paired comparison."""
    rng = np.random.default_rng(458139)
    pairs = json.loads((RECORDS / "pairs.json").read_text())
    rows = []
    for segment in sorted({row["segment"] for row in pairs}):
        old = [(row["row"], row["col"]) for row in pairs if row["segment"] == segment]
        with Image.open(data / segment / "normalized_classes.tif") as image:
            supported = np.asarray(image) != 0
        height, width = ((n - 1) * STEP // SIDE for n in supported.shape)
        possible = []
        for row in range(height):
            for col in range(width):
                if any(max(abs(row - y), abs(col - x)) <= 1 for y, x in old):
                    continue
                y, x = row * SIDE, col * SIDE
                ys = slice(y // STEP, (y + SIDE - 1) // STEP + 2)
                xs = slice(x // STEP, (x + SIDE - 1) // STEP + 2)
                if supported[ys, xs].all():
                    possible.append((row, col))
        for idx in rng.choice(len(possible), size=12, replace=False):
            row, col = possible[idx]
            rows.append(
                dict(segment=segment, row=row, col=col, file=f"eval_{segment}_{row}_{col}.bin")
            )
    return rows


if __name__ == "__main__":
    expected = json.loads((RECORDS / "uniform.json").read_text())
    if plan() != expected:
        raise ValueError("Sample differs from the fixed uniform plan")
    print(f"Confirmed all {len(expected)} tile coordinates.")
