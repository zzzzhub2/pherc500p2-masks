"""A small, reproducible training example on real depth profiles with synthetic shifts."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pherc_masks import TrainingMask, segments
from pherc_masks.core import PITCH

from .geometry import read_xyz
from .storage import RECORDS, dump, load_json, read_chunk, table

ARMS = ("all", "random", "contrast", "coverage", "strict")
BOUNDARIES = [7000, 9000, 11000]
SAMPLE = np.s_[2::4, 2::4]


@dataclass
class Tile:
    segment: str
    file: str
    low: float
    high: float
    profiles: np.ndarray
    strict: np.ndarray
    coverage: np.ndarray

    @property
    def fold(self):
        return int(np.searchsorted(BOUNDARIES, (self.low + self.high) / 2))


def collect(raw: Path) -> list[Tile]:
    missing = {r["file"] for r in load_json(RECORDS / "uniform-missing.json")}
    tiles = []
    for segment in segments():
        strict = TrainingMask.open(segment)
        coverage = TrainingMask.open(segment, mode="coverage")
        z = read_xyz(raw, f"normalized_{segment}_")[:, :, 2]
        for row in load_json(RECORDS / "uniform.json"):
            if row["segment"] != segment or row["file"] in missing:
                continue
            y, x = row["row"] * 128, row["col"] * 128
            extent = z[y // PITCH : (y + 127) // PITCH + 2, x // PITCH : (x + 127) // PITCH + 2]
            ct = read_chunk(raw, row, (strict.height, strict.width))
            depth = ct.transpose(1, 2, 0)[SAMPLE]
            valid = depth.any(axis=-1)
            if not valid.any():
                continue
            tiles.append(
                Tile(
                    segment,
                    row["file"],
                    float(extent.min()),
                    float(extent.max()),
                    depth[valid],
                    strict.tile(x, y, 128, 128)[SAMPLE][valid],
                    coverage.tile(x, y, 128, 128)[SAMPLE][valid],
                )
            )
    return tiles


def design(profiles: np.ndarray, shift: int) -> np.ndarray:
    """Extract a window centered at plane 30 + shift. Never wrap at the edges."""
    window = profiles[:, 20 + shift : 41 + shift].astype(np.float64)
    return (window - window.mean(axis=1, keepdims=True)) / np.maximum(
        5, window.std(axis=1, keepdims=True)
    )


def sample_training(tiles: list[Tile], rng):
    """Apply each selection rule to the same pool and match retained profiles per segment."""
    selected = {arm: [] for arm in ARMS}
    for name in segments():
        group = [t for t in tiles if t.segment == name]
        if not group:
            continue
        profiles = np.concatenate([t.profiles for t in group])
        strict = np.concatenate([t.strict for t in group])
        coverage = np.concatenate([t.coverage for t in group])
        count = int(strict.sum())
        selected["all"].append(profiles)
        if not count:
            continue
        contrast = abs(profiles[:, 25:30].mean(axis=1) - profiles[:, 31:36].mean(axis=1))
        selected["contrast"].append(profiles[np.argsort(-contrast, kind="stable")[:count]])
        selected["random"].append(profiles[rng.choice(len(profiles), count, replace=False)])
        selected["coverage"].append(
            profiles[rng.choice(np.flatnonzero(coverage), count, replace=False)]
        )
        selected["strict"].append(profiles[strict])
    return {arm: np.concatenate(parts) for arm, parts in selected.items()}


def fit(profiles: np.ndarray) -> np.ndarray:
    """Solve three ridge regressions from small sufficient-statistic matrices."""
    gram = np.eye(21) * (3 * len(profiles) * 0.01)
    target = np.zeros((21, 3))
    for label, offset in enumerate((-5, 0, 5)):
        features = design(profiles, offset)
        gram += features.T @ features
        target[:, label] = features.sum(axis=0)
    return np.linalg.solve(gram, target)


def evaluate(raw: Path, out: Path) -> list[dict]:
    tiles = collect(raw)
    rng = np.random.default_rng(1849)
    rows, folds, weights = [], [], {}
    for fold in range(len(BOUNDARIES) + 1):
        test = [t for t in tiles if t.fold == fold]
        low, high = min(t.low for t in test), max(t.high for t in test)
        train = [t for t in tiles if t.high < low - 128 or t.low > high + 128]
        samples = sample_training(train, rng)
        models = {arm: fit(values) for arm, values in samples.items()}
        weights[str(fold)] = {arm: coef.tolist() for arm, coef in models.items()}
        folds.append(
            dict(
                fold=fold,
                test_low=low,
                test_high=high,
                train_tiles=len(train),
                test_tiles=len(test),
                omitted=len(tiles) - len(train) - len(test),
                **{a: len(s) for a, s in samples.items()},
            )
        )
        for tile in test:
            windows = [design(tile.profiles, offset) for offset in (-5, 0, 5)]
            for arm, coef in models.items():
                correct = np.stack(
                    [
                        (window @ coef).argmax(axis=1) == label
                        for label, window in enumerate(windows)
                    ]
                )
                subset = float(correct[:, tile.strict].mean()) if tile.strict.any() else None
                rows.append(
                    dict(
                        fold=fold,
                        segment=tile.segment,
                        file=tile.file,
                        arm=arm,
                        profiles=len(tile.profiles),
                        strict_profiles=int(tile.strict.sum()),
                        accuracy=float(correct.mean()),
                        strict_accuracy=subset,
                    )
                )
    summary = []
    for arm in ARMS:
        scores = [row for row in rows if row["arm"] == arm]
        subset = [row["strict_accuracy"] for row in scores if row["strict_accuracy"] is not None]
        summary.append(
            dict(
                arm=arm,
                tiles=len(scores),
                profiles=sum(r["profiles"] for r in scores),
                accuracy=float(np.mean([r["accuracy"] for r in scores])),
                strict_tiles=len(subset),
                strict_accuracy=float(np.mean(subset)),
            )
        )
    out.mkdir(parents=True, exist_ok=True)
    table(out / "offset-tiles.csv", rows)
    table(out / "offset-folds.csv", folds)
    table(out / "offset-summary.csv", summary)
    dump(out / "offset-coefficients.json", weights)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(evaluate(args.raw, args.out))
