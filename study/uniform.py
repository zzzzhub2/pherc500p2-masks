"""Evaluate profile sampling on the preselected uniform cohort."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from pherc_masks import TrainingMask, segments
from pherc_masks.core import PITCH, four_corners

from .plan import DATA, SIDE, plan
from .storage import RECORDS, dump, load_json, read_chunk, table


def profiles(raw: Path, rows: list[dict], mask: TrainingMask, relaxed: np.ndarray):
    """Produce per-column scores for usable profiles only. Never fill missing chunks."""
    for row in rows:
        volume = read_chunk(raw, row, (mask.height, mask.width))
        valid = volume.any(axis=0)
        score = np.abs(volume[25:30].mean(axis=0) - volume[31:36].mean(axis=0))
        y, x = row["row"] * SIDE, row["col"] * SIDE
        keep = mask.tile(x, y, SIDE, SIDE)
        r = (np.arange(SIDE) + y) // PITCH
        c = (np.arange(SIDE) + x) // PITCH
        loose = relaxed[r[:, None], c]
        if (keep & ~loose).any():
            raise ValueError("The strict selection must be a subset of the relaxed selection")
        yield score[valid], loose[valid], keep[valid]


def evaluate(raw: Path, out: Path) -> dict:
    settings = load_json(RECORDS / "uniform.json")
    if settings != plan():
        raise ValueError("Sampling plan differs from the fixed coordinates")
    missing = {r["file"] for r in load_json(RECORDS / "uniform-missing.json")}
    rng = np.random.default_rng(7259)
    results = []
    skipped = []
    for segment in segments():
        mask = TrainingMask.open(segment)
        rows = [r for r in settings if r["segment"] == segment and r["file"] not in missing]
        with Image.open(DATA / segment / "normalized_classes.tif") as image:
            relaxed = four_corners(np.asarray(image) == 1)
        batches = list(profiles(raw, rows, mask, relaxed))
        if not batches:
            skipped.append(segment)
            continue
        score, loose, keep = (np.concatenate(parts) for parts in zip(*batches, strict=True))
        count = int(keep.sum())
        if count == 0:
            skipped.append(segment)
            continue
        random = rng.choice(score, size=count, replace=False)
        results.append(
            dict(
                segment=segment,
                tiles=len(rows),
                usable=len(score),
                relaxed_count=int(loose.sum()),
                selected=count,
                all_mean=float(score.mean()),
                random_mean=float(random.mean()),
                relaxed_mean=float(score[loose].mean()),
                selected_mean=float(score[keep].mean()),
                gain=float(score[keep].mean() - score.mean()),
            )
        )

    out.mkdir(parents=True, exist_ok=True)
    table(out / "uniform.csv", results)
    difference = np.array([r["gain"] for r in results])
    stats = dict(
        planned=len(settings),
        missing_chunks=len(missing),
        segments=len(results),
        skipped=skipped,
        positive=int((difference > 0).sum()),
        negative=int((difference < 0).sum()),
        median_gain=float(np.median(difference)),
    )
    for name in ("tiles", "usable", "relaxed_count", "selected"):
        stats[name] = sum(r[name] for r in results)
    for name in ("all_mean", "random_mean", "relaxed_mean", "selected_mean", "gain"):
        stats[name] = float(np.mean([r[name] for r in results]))
    dump(out / "uniform-summary.json", stats)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(evaluate(args.raw, args.out))
