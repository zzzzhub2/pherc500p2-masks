"""Compare cached lookup to a simple per-crop TIFF reader using the same 276 coordinates."""

import io
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image

from pherc_masks import TrainingMask
from pherc_masks.core import DATA, PITCH, four_corners

from .storage import RECORDS, load_json


def reference(segment: str, x: int, y: int):
    path = DATA / segment / "normalized_keep.tif"
    with Image.open(io.BytesIO(path.read_bytes())) as image:
        faces = four_corners(np.asarray(image) == 255)
    rows = (y + np.arange(128)) // PITCH
    cols = (x + np.arange(128)) // PITCH
    return faces[rows[:, None], cols]


def cached(segment: str, x: int, y: int):
    return TrainingMask.open(segment).tile(x, y, 128, 128)


def benchmark() -> None:
    cases = [
        (row["segment"], row["col"] * 128, row["row"] * 128)
        for row in load_json(RECORDS / "uniform.json")
    ]
    for args in cases:
        np.testing.assert_array_equal(reference(*args), cached(*args))
    print(f"All {len(cases)} masks match. Median of five warm passes, milliseconds per pass.")
    for function in (reference, cached):
        samples = []
        for _ in range(5):
            start = perf_counter()
            for args in cases:
                function(*args)
            samples.append((perf_counter() - start) * 1000)
        print(function.__name__, round(median(samples), 2))


if __name__ == "__main__":
    benchmark()
