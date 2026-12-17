"""Reconstruct the geometry-only pairs and measure contrast across the central plane."""

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image

from pherc_masks import TrainingMask, segments
from pherc_masks.core import DATA, PITCH

from .plan import SIDE
from .storage import RECORDS, dump, load_json, read_chunk, table


def candidates(nodes: np.ndarray) -> np.ndarray:
    """Find tiles surrounded by a full one-node margin using rectangular prefix sums."""
    sums = np.pad(nodes.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    height, width = (n * PITCH // SIDE for n in nodes.shape)
    rows, cols = np.mgrid[1 : height - 1, 1 : width - 1]
    top, left = rows * SIDE // PITCH - 1, cols * SIDE // PITCH - 1
    bottom, right = (rows * SIDE + SIDE - 1) // PITCH + 3, (cols * SIDE + SIDE - 1) // PITCH + 3
    # Out-of-grid margins have no support. Clip only indices into the integral image.
    inside = (bottom <= nodes.shape[0]) & (right <= nodes.shape[1])
    bottom = np.minimum(bottom, nodes.shape[0])
    right = np.minimum(right, nodes.shape[1])
    count = sums[bottom, right] - sums[top, right] - sums[bottom, left] + sums[top, left]
    complete = inside & (count == (bottom - top) * (right - left))
    return np.column_stack((rows[complete], cols[complete]))


def pair_plan() -> list[dict]:
    rng = np.random.default_rng(20261217)
    rows = []
    for name in segments():
        with Image.open(DATA / name / "normalized_classes.tif") as image:
            flagged = candidates(np.asarray(image) == 2)
        with Image.open(DATA / name / "normalized_keep.tif") as image:
            retained = candidates(np.asarray(image) == 255)
        used = []
        for y, x in rng.permutation(flagged):
            if len(used) == 4 or not len(retained):
                break
            if any((r - y) ** 2 + (c - x) ** 2 < 36 for r, c in used):
                continue
            distance = ((retained - [y, x]) ** 2).sum(axis=1)
            nearest = int(np.argmin(distance))
            if distance[nearest] > 15**2:
                continue
            pair = len(used)
            used.append((y, x))
            for group, (row, col) in (("flag", (y, x)), ("keep", retained[nearest])):
                rows.append(
                    dict(
                        segment=name,
                        pair=pair,
                        group=group,
                        file=f"pair_{name}_{pair}_{group}.bin",
                        row=int(row),
                        col=int(col),
                    )
                )
            retained = np.delete(retained, nearest, axis=0)
    return rows


def segment_means(results):
    summaries = []
    for name in sorted({r["segment"] for r in results}):
        group = [r for r in results if r["segment"] == name]
        means = {
            key: float(np.mean([r[key] for r in group])) for key in ("flag", "keep", "difference")
        }
        summaries.append(dict(segment=name, pairs=len(group), **means))
    return summaries


def evaluate(raw: Path, out: Path) -> dict:
    rows = pair_plan()
    if rows != load_json(RECORDS / "pairs.json"):
        raise ValueError("Pair coordinates do not match the original selection")
    unavailable = {r["file"] for r in load_json(RECORDS / "excluded.json")}
    results, excluded = [], []
    for flag, keep in zip(rows[::2], rows[1::2], strict=True):
        mask = TrainingMask.open(flag["segment"])
        record = dict(segment=mask.segment, pair=flag["pair"])
        for row in (flag, keep):
            group = row["group"]
            record[group + "_y"], record[group + "_x"] = row["row"], row["col"]
            if row["file"] in unavailable:
                excluded.append(row)
                continue
            values = read_chunk(raw, row, (mask.height, mask.width))
            mean_profile = values.mean(axis=(1, 2))
            record[group] = float(abs(mean_profile[25:30].mean() - mean_profile[31:36].mean()))
            record[group + "_valid_fraction"] = float(values.any(axis=0).mean())
        if "flag" in record and "keep" in record:
            record["difference"] = record["keep"] - record["flag"]
            results.append(record)
    metrics = segment_means(results)
    delta = [row["difference"] for row in metrics]
    positive = sum(d > 0 for d in delta)
    negative = sum(d < 0 for d in delta)
    count = positive + negative
    sign = min(
        1, 2 * sum(math.comb(count, i) for i in range(min(positive, negative) + 1)) / 2**count
    )
    summary = dict(
        pairs=len(results),
        segments=len(metrics),
        positive=positive,
        negative=negative,
        p=sign,
        median_difference=float(np.median(delta)),
        avg_keep=float(np.mean([r["keep"] for r in results])),
        avg_flag=float(np.mean([r["flag"] for r in results])),
        missing_chunks=len(excluded),
    )
    full = [r for r in results if r["flag_valid_fraction"] == 1 and r["keep_valid_fraction"] == 1]
    summary["full_occupancy"] = dict(
        pairs=len(full),
        positive=sum(g["difference"] > 0 for g in segment_means(full)),
        avg_keep=float(np.mean([r["keep"] for r in full])),
        avg_flag=float(np.mean([r["flag"] for r in full])),
    )
    out.mkdir(parents=True, exist_ok=True)
    table(out / "pairs.csv", results)
    table(out / "contrast.csv", metrics)
    dump(out / "excluded.json", excluded)
    dump(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(evaluate(args.raw, args.out))
