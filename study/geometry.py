"""Detect bilinear cell interiors and register their inferred classes in physical XYZ."""

from __future__ import annotations

import argparse
from enum import IntEnum
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

from .storage import dump

STRIDE = 6
LIMIT = 0.004
NEIGHBORHOOD = np.ones((3, 3), dtype=bool)
TRIANGLES = ((0, 1, 2), (3, 2, 1), (1, 0, 3), (2, 3, 0))


class Node(IntEnum):
    INVALID = 0
    CLEAR = 1
    SIGNATURE = 2
    UNCERTAIN = 3


class CellTests(NamedTuple):
    matches: np.ndarray
    valid: np.ndarray
    curvature: np.ndarray
    residual: np.ndarray


def read_xyz(folder: Path, prefix: str = "") -> np.ndarray:
    """Stack TIFXYZ channels into an H × W × 3 float64 array."""
    channels = []
    for axis in "xyz":
        with Image.open(folder / f"{prefix}{axis}.tif") as image:
            if len(image.getbands()) != 1:
                raise ValueError("Each coordinate TIFF must have one channel")
            channels.append(np.asarray(image, dtype=np.float64))
    return np.stack(channels, axis=-1)


def valid_nodes(xyz: np.ndarray) -> np.ndarray:
    return (np.isfinite(xyz) & (xyz >= 0)).all(axis=-1)


def classify(xyz: np.ndarray, offset: int = 0, limit: float = LIMIT) -> CellTests:
    """Test each complete 5 × 5 interior. Each of the four edges can mix contributions."""
    if xyz.ndim != 3 or xyz.shape[-1] != 3 or not 0 <= offset < STRIDE or limit < 0:
        raise ValueError("Expected H × W × 3 coordinates and a valid grid phase and tolerance")
    rows, cols = (max(0, (length - offset) // STRIDE) for length in xyz.shape[:2])
    block = xyz[offset : offset + rows * STRIDE, offset : offset + cols * STRIDE]
    cells = block.reshape(rows, STRIDE, cols, STRIDE, 3).transpose(0, 2, 1, 3, 4)
    interior = cells[:, :, 1:, 1:].astype(np.float64, copy=False)
    valid = valid_nodes(interior).all(axis=(2, 3))
    interior = np.where(valid[:, :, None, None, None], interior, 0.0)

    def max_norm(values):
        return np.linalg.norm(values, axis=-1).max(axis=(2, 3))

    curvature = np.maximum(
        max_norm(np.diff(interior, n=2, axis=2)), max_norm(np.diff(interior, n=2, axis=3))
    )
    weights = np.linspace(0, 1, STRIDE - 1)
    across = weights[None, None, None, :, None]
    down = weights[None, None, :, None, None]
    endpoints = (1 - across) * interior[:, :, :, :1] + across * interior[:, :, :, -1:]
    fit = (1 - down) * endpoints[:, :, :1] + down * endpoints[:, :, -1:]
    residual = max_norm(fit - interior)
    return CellTests(valid & (curvature <= limit) & (residual <= limit), valid, curvature, residual)


def source_classes(xyz: np.ndarray) -> tuple[np.ndarray, dict]:
    """Propagate signatures to their shared boundary. Preserve missing nodes."""
    tests = classify(xyz)
    offset = classify(xyz, offset=3)
    present = valid_nodes(xyz)
    classes = np.full(present.shape, Node.UNCERTAIN, dtype=np.uint8)
    complete = tests.valid.repeat(STRIDE, 0).repeat(STRIDE, 1)
    region = classes[: complete.shape[0], : complete.shape[1]]
    region[complete] = Node.CLEAR
    rows, cols = np.where(tests.matches)
    for dy in range(STRIDE + 1):
        for dx in range(STRIDE + 1):
            y, x = rows * STRIDE + dy, cols * STRIDE + dx
            inside = (y < classes.shape[0]) & (x < classes.shape[1])
            classes[y[inside], x[inside]] = Node.SIGNATURE
    classes[~present] = Node.INVALID
    incomplete = (classes == Node.INVALID) | (classes == Node.UNCERTAIN)
    classes[(classes == Node.CLEAR) & binary_dilation(incomplete, structure=NEIGHBORHOOD)] = (
        Node.UNCERTAIN
    )

    def count_at(limit):
        return int((tests.valid & (tests.curvature <= limit) & (tests.residual <= limit)).sum())

    stats = dict(
        valid_cells=int(tests.valid.sum()),
        signatures=int(tests.matches.sum()),
        shift_valid=int(offset.valid.sum()),
        shift_hits=int(offset.matches.sum()),
        tight=count_at(0.002),
        loose=count_at(0.008),
        max_residual=float(tests.residual[tests.matches].max(initial=0)),
    )
    return classes, stats


def _dot(first, second):
    return np.einsum("ij,ij->i", first, second)


def triangle_distance(points, origin, corner_u, corner_v):
    """Project onto a triangle. Reject degenerate faces and projections outside it."""
    u, v, relative = corner_u - origin, corner_v - origin, points - origin
    uu, vv, uv = _dot(u, u), _dot(v, v), _dot(u, v)
    determinant = uu * vv - uv * uv
    usable = determinant > 1.0e-6
    divisor = np.maximum(determinant, 1.0e-6)
    along_u, along_v = _dot(u, relative), _dot(v, relative)
    a = (along_u * vv - along_v * uv) / divisor
    b = (along_v * uu - along_u * uv) / divisor
    usable &= (a >= -0.001) & (b >= -0.001) & (a + b <= 1.001)
    distance = np.linalg.norm(relative - u * a[:, None] - v * b[:, None], axis=1)
    return np.where(usable, distance, np.inf)


def _closest_faces(source, classes, points, row, col):
    """Try the four adjacent quads and both triangulations in a fixed tie order."""
    best = np.full(len(points), np.inf)
    codes = np.full(len(points), Node.UNCERTAIN, np.uint8)
    height, width = classes.shape
    for dy, dx in ((0, 0), (-1, 0), (0, -1), (-1, -1)):
        y, x = row + dy, col + dx
        valid = (y >= 0) & (x >= 0) & (y + 1 < height) & (x + 1 < width)
        y, x = y.clip(0, height - 2), x.clip(0, width - 2)
        corners = ((y, x), (y, x + 1), (y + 1, x), (y + 1, x + 1))
        labels = np.stack([classes[index] for index in corners], axis=1)
        valid &= (labels != Node.INVALID).all(axis=1)
        state = np.where(
            (labels == Node.SIGNATURE).any(axis=1),
            Node.SIGNATURE,
            np.where((labels == Node.CLEAR).all(axis=1), Node.CLEAR, Node.UNCERTAIN),
        )
        vertices = [np.where(valid[:, None], source[index], 0.0) for index in corners]
        for a, b, c in TRIANGLES:
            distance = triangle_distance(points, vertices[a], vertices[b], vertices[c])
            better = valid & (distance < best)
            best[better] = distance[better]
            codes[better] = state[better]
    return codes, best


def register(
    source: np.ndarray, classes: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map by physical XYZ with competing-sheet and distance gates. Work in bounded batches."""
    if (
        source.shape != (*classes.shape, 3)
        or classes.ndim != 2
        or target.ndim != 3
        or target.shape[-1] != 3
    ):
        raise ValueError("Mesh and class dimensions disagree")
    available = (classes > 0) & valid_nodes(source)
    classes = np.where(available, classes, Node.INVALID)
    rows, cols = np.where(available)
    valid = valid_nodes(target)
    status = np.where(valid, Node.UNCERTAIN, Node.INVALID).astype(np.uint8)
    distance = np.full(valid.shape, np.nan, dtype=np.float32)
    if len(rows) < 4 or min(classes.shape) < 2:
        return status, distance
    tree = cKDTree(source[rows, cols])
    indices = np.flatnonzero(valid)
    for start in range(0, len(indices), 24000):
        batch = indices[start : start + 24000]
        points = target.reshape(-1, 3)[batch]
        distances, neighbors = tree.query(points, k=min(8, len(rows)), workers=1)
        row, col = rows[neighbors[:, 0]], cols[neighbors[:, 0]]
        nonlocal_row = abs(row[:, None] - rows[neighbors]) > 2
        nonlocal_col = abs(col[:, None] - cols[neighbors]) > 2
        competing = ((nonlocal_row | nonlocal_col) & (distances < distances[:, :1] + 4)).any(axis=1)
        codes, best = _closest_faces(source, classes, points, row, col)
        accepted = (best <= 0.5) & ~competing & (distances[:, 0] <= 22)
        status.flat[batch[accepted]] = codes[accepted]
        distance.flat[batch[accepted]] = best[accepted]
    return status, distance


def process(source: np.ndarray, target: np.ndarray, out: Path) -> dict:
    """Write three node TIFFs only after the signature and transfer checks pass."""
    original, stats = source_classes(source)
    if stats["signatures"] < 3 or stats["shift_hits"] * 10 > stats["signatures"]:
        raise ValueError("Weak or nonspecific signature")
    mapped, distance = register(source, original, target)
    matched = np.isfinite(distance)
    if not matched.any():
        raise ValueError("No unambiguous matches between the meshes")
    keep = ~binary_dilation(mapped != Node.CLEAR, structure=NEIGHBORHOOD, border_value=1)
    stats.update(
        norm_valid=int((mapped > 0).sum()),
        matched=int(matched.sum()),
        mapped_signature=int((mapped == Node.SIGNATURE).sum()),
        withheld=int((mapped == Node.UNCERTAIN).sum()),
        keep=int(keep.sum()),
        p95_residual=float(np.percentile(distance[matched], 95)),
    )
    out.mkdir(parents=True, exist_ok=False)
    for name, values in (
        ("original_classes", original),
        ("normalized_classes", mapped),
        ("normalized_keep", keep * 255),
    ):
        Image.fromarray(values.astype(np.uint8)).save(
            out / f"{name}.tif", compression="tiff_deflate"
        )
    dump(out / "stats.json", stats)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("normalized", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(process(read_xyz(args.original), read_xyz(args.normalized), args.out))
