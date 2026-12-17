"""Shared data formats for the reproduction scripts."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "evidence"


def load_json(path: Path):
    return json.loads(path.read_bytes())


def dump(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )


def table(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No observations for {path.name}")
    with path.open("w", newline="", encoding="utf8") as target:
        writer = csv.DictWriter(target, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_chunk(raw: Path, row: dict, canvas: tuple[int, int]) -> np.ndarray:
    """Read one full, uncompressed ZYX chunk from the pinned level-zero archive."""
    header = load_json(raw / f"hdr{row['segment']}.json")
    expected = dict(
        zarr_format=2,
        shape=[61, *canvas],
        chunks=[61, 128, 128],
        compressor=None,
        filters=None,
        dtype="|u1",
        order="C",
        dimension_separator="/",
    )
    if any(header.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Unexpected surface volume header for {row['segment']}")
    return np.fromfile(raw / row["file"], dtype=np.uint8).reshape(61, 128, 128)
