"""Rebuild every registered mask from the original meshes, then compare decoded arrays."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from pherc_masks import GRID, VOLUME, segments
from pherc_masks.core import DATA, PITCH, four_corners

from .geometry import STRIDE, classify, process, read_xyz, source_classes
from .inputs import sha256, verify
from .storage import dump, load_json, table


def image_data(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image)


def registration(raw: Path, folder: Path, name: str, normalized: np.ndarray) -> dict:
    """Require identical coordinates, the declared canvas and the correct source scale."""
    public = read_xyz(raw, f"res4_{name}_")
    attributes = load_json(raw / f"p4attrs{name}.json")
    metadata = load_json(raw / f"normalized_{name}_meta.json")
    dims = list(normalized.shape[:2])
    canvas = [dims[1] * PITCH, dims[0] * PITCH]
    if not np.array_equal(normalized, public):
        raise ValueError(f"XYZ mismatch in {name}")
    if attributes["canvas_size"] != canvas or not np.allclose(metadata["scale"], [1 / PITCH] * 2):
        raise ValueError(f"Render pitch mismatch in {name}")
    if attributes["num_slices"] != 61 or attributes["chunk_size"] != [61, 128, 128]:
        raise ValueError(f"Unexpected ZYX volume in {name}")
    keep = image_data(folder / "normalized_keep.tif") == 255
    if list(keep.shape) != dims or np.any(keep & (normalized < 0).any(axis=-1)):
        raise ValueError(f"Keep mask intersects invalid vertices in {name}")
    xyz = np.ascontiguousarray(normalized, dtype="<f4")
    record = dict(
        segment=name,
        verified=True,
        volume=VOLUME,
        grid=GRID,
        canvas=canvas,
        vertices=dims,
        keep_quads=int(four_corners(keep).sum()),
        sha256_xyz=hashlib.sha256(xyz.tobytes()).hexdigest(),
    )
    dump(folder / "registration.json", record)
    record.update(
        sha256_keep=sha256(folder / "normalized_keep.tif"),
        sha256_classes=sha256(folder / "normalized_classes.tif"),
        coverage_quads=int(four_corners(image_data(folder / "normalized_classes.tif") == 1).sum()),
    )
    return record


def injections(xyz: np.ndarray, prefix: str) -> dict:
    """Interpolate chosen comparison cells from their four coarse corners at float32 precision."""
    xyz = xyz.copy()
    tests = classify(xyz)
    inserted = np.zeros_like(tests.matches)
    rng = np.random.default_rng(613)
    weights = np.arange(1, STRIDE, dtype="float32") / STRIDE
    down, across = weights[:, None, None], weights[None, :, None]
    for row, col in np.argwhere(tests.valid):
        y, x = STRIDE * row, STRIDE * col
        if y + STRIDE >= xyz.shape[0] or x + STRIDE >= xyz.shape[1] or rng.random() > 0.5:
            continue
        corners = xyz[y : y + STRIDE + 1 : STRIDE, x : x + STRIDE + 1 : STRIDE]
        if not (corners >= 0).all():
            continue
        endpoints = (1 - down) * corners[0] + down * corners[1]
        patch = (1 - across) * endpoints[:, 0:1] + across * endpoints[:, 1:2]
        xyz[y + 1 : y + STRIDE, x + 1 : x + STRIDE] = patch.astype("float32")
        inserted[row, col] = True
    found = classify(xyz).matches
    return dict(
        id=prefix,
        injected=int(inserted.sum()),
        recovered=int((inserted & found).sum()),
        unexpected=int((~inserted & found).sum()),
    )


def rebuild(raw: Path, out: Path) -> None:
    verify(raw)
    out.mkdir(exist_ok=False, parents=True)
    controls, simulations, results = [], [], []
    for name in ("20250609204953", "20250611153340"):
        prefix = f"control_{name}_"
        original = read_xyz(raw, prefix)
        uid = load_json(raw / f"{prefix}meta.json")["uuid"]
        controls.append(dict(segment=name, name=uid, **source_classes(original)[1]))
        simulations.append(injections(original, prefix))
    table(out / "control.csv", controls)
    dump(out / "injections.json", simulations)

    index = {}
    master = load_json(DATA / "index.json")
    for name in segments():
        prefix = f"p2_{name}_"
        original = read_xyz(raw, prefix)
        normalized = read_xyz(raw, f"normalized_{name}_")
        folder = out / "data" / name
        stats = process(original, normalized, folder)
        uid = load_json(raw / f"{prefix}meta.json")["uuid"]
        results.append(dict(segment=name, name=uid, **stats))
        record = registration(raw, folder, name, normalized)
        index[name] = record
        # TIFF codecs can encode identical arrays differently. Compare the decoded values.
        for filename in ("original_classes.tif", "normalized_classes.tif", "normalized_keep.tif"):
            if not np.array_equal(
                image_data(folder / filename), image_data(DATA / name / filename)
            ):
                raise ValueError(f"Different nodes in {name}/{filename}")
        for key, value in record.items():
            if key not in ("sha256_keep", "sha256_classes") and value != master[name][key]:
                raise ValueError(f"Different registration for {name} in {key}")
        print(f"{name} verified all three arrays and XYZ registration", flush=True)
    table(out / "results.csv", results)
    dump(out / "data" / "index.json", index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rebuild(args.raw, args.out)
