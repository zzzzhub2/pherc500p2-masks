"""Verified mesh-to-pixel selection for native PHerc. 500 P2 surface renders."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

VOLUME = "20250528085330"
GRID = "4.317um"
PITCH = 20
DATA = Path(__file__).with_name("data")
BoolGrid = NDArray[np.bool_]


@lru_cache(maxsize=1)
def _index() -> dict:
    return json.loads((DATA / "index.json").read_bytes())


def segments() -> tuple[str, ...]:
    """Return the keys of the 23 registered renders in ascending order."""
    return tuple(sorted(_index()))


def four_corners(nodes: BoolGrid) -> BoolGrid:
    """Keep a face only when every corner is eligible. Reject the outer strip."""
    if nodes.ndim != 2 or nodes.dtype != np.bool_:
        raise ValueError("Expected a two-dimensional Boolean node mask")
    faces = np.zeros_like(nodes)
    faces[:-1, :-1] = nodes[:-1, :-1] & nodes[1:, :-1] & nodes[:-1, 1:] & nodes[1:, 1:]
    return faces


def _integer(value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError("Tile bounds must be integers")
    return int(value)


@dataclass(frozen=True, eq=False)
class TrainingMask:
    """A cached face map. Coordinates are in native level-zero render pixels."""

    segment: str
    width: int
    height: int
    xyz_sha256: str
    mode: str
    _faces: BoolGrid = field(repr=False)

    @classmethod
    def open(
        cls, segment: str, *, volume: str = VOLUME, level: int = 0, mode: str = "strict"
    ) -> TrainingMask:
        """Load the registered segment or fail if the requested volume or level differs."""
        if volume != VOLUME or _integer(level) != 0:
            raise ValueError(f"Only level 0 of volume {VOLUME} is registered")
        if not isinstance(segment, str) or segment not in _index():
            raise ValueError("Unknown segment. Use pherc-masks list to see valid identifiers.")
        if mode not in ("strict", "coverage"):
            raise ValueError("Mode must be strict or coverage")
        return _load(segment, mode)

    @property
    def eligible_pixels(self) -> int:
        return int(self._faces.sum()) * PITCH**2

    def check_render(self, shape: tuple[int, ...], *, xyz_sha256: str | None = None) -> None:
        """Check the surface volume's (depth, height, width) and optionally its mesh digest."""
        if tuple(shape) != (61, self.height, self.width):
            raise ValueError(f"Expected render shape {(61, self.height, self.width)}")
        if xyz_sha256 is not None and xyz_sha256 != self.xyz_sha256:
            raise ValueError("XYZ digest differs from the registered mesh")

    def tile(self, x: int, y: int, width: int, height: int) -> BoolGrid:
        """Return a fresh Boolean array with shape (height, width). No implicit clipping."""
        x, y, width, height = map(_integer, (x, y, width, height))
        if min(x, y) < 0 or min(width, height) < 1:
            raise ValueError("Use a nonnegative origin and positive tile dimensions")
        if x + width > self.width or y + height > self.height:
            raise ValueError("Requested tile extends beyond the registered canvas")
        rows = np.arange(y, y + height) // PITCH
        cols = np.arange(x, x + width) // PITCH
        return self._faces[rows[:, None], cols]

    def supervision(self, x: int, y: int, label_valid: BoolGrid) -> BoolGrid:
        """Intersect a Boolean annotation-validity array with this mesh selection."""
        if label_valid.ndim != 2 or label_valid.dtype != np.bool_:
            raise ValueError("Supply a 2D Boolean validity mask, separate from ink values")
        height, width = label_valid.shape
        return self.tile(x, y, width, height) & label_valid


def _decode(segment: str, record: dict, contents: bytes, mode: str = "strict") -> TrainingMask:
    """Fail closed on altered files, dimensions, labels or registration metadata."""
    strict = mode == "strict"
    expected = record["sha256_keep" if strict else "sha256_classes"]
    if hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError(f"Keep mask failed checksum for {segment}")
    if (
        record["segment"] != segment
        or record["verified"] is not True
        or record["volume"] != VOLUME
        or record["grid"] != GRID
    ):
        raise ValueError(f"Unverified registration for {segment}")
    with Image.open(BytesIO(contents)) as image:
        nodes = np.asarray(image)
    if list(nodes.shape) != record["vertices"] or nodes.ndim != 2:
        raise ValueError("Vertex dimensions differ from registration")
    valid_codes = (0, 255) if strict else (0, 1, 2, 3)
    if nodes.dtype != np.uint8 or not np.isin(nodes, valid_codes).all():
        raise ValueError("Invalid node codes in the selection TIFF")
    height, width = (n * PITCH for n in nodes.shape)
    if record["canvas"] != [width, height]:
        raise ValueError("Unexpected render scale")
    faces = four_corners(nodes == (255 if strict else 1))
    if int(faces.sum()) != record["keep_quads" if strict else "coverage_quads"]:
        raise ValueError("Face count differs from registration")
    faces.flags.writeable = False
    return TrainingMask(segment, width, height, record["sha256_xyz"], mode, faces)


@lru_cache(maxsize=46)
def _load(segment: str, mode: str) -> TrainingMask:
    path = (
        DATA / segment / ("normalized_keep.tif" if mode == "strict" else "normalized_classes.tif")
    )
    return _decode(segment, _index()[segment], path.read_bytes(), mode)
