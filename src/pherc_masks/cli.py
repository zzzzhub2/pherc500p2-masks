"""Export a native supervision window, or a full two-dimensional Zarr array."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from . import GRID, VOLUME, TrainingMask, segments


def save_tile(mask: TrainingMask, path: Path, bounds: tuple[int, int, int, int]) -> int:
    """Write an exclusive, lossless 8-bit PNG or TIFF and return the kept count."""
    fmt = {".png": "PNG", ".tif": "TIFF", ".tiff": "TIFF"}.get(path.suffix.lower())
    if not fmt:
        raise ValueError("Choose .png, .tif or .tiff for a tile")
    area = mask.tile(*bounds)
    image = Image.fromarray(area.astype(np.uint8) * 255)
    with path.open("xb") as output:
        options = {"compression": "tiff_deflate"} if fmt == "TIFF" else {}
        image.save(output, format=fmt, **options)
    return int(area.sum())


def save_zarr(mask: TrainingMask, path: Path, chunk: int = 512) -> None:
    """Stream a compressed YX array. A temporary store isolates interrupted writes."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Choose a new path. {path} already exists")
    if not 32 <= chunk <= 4096:
        raise ValueError("Chunk edge must be between 32 and 4096 pixels")
    try:
        import zarr
        from numcodecs import Zlib
    except ImportError as exc:
        raise RuntimeError('Install the optional dependencies with pip install ".[zarr]"') from exc

    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        stage = Path(temp) / "selection.zarr"
        array = zarr.open_array(
            str(stage),
            mode="w-",
            shape=(mask.height, mask.width),
            chunks=(chunk, chunk),
            dtype="u1",
            fill_value=0,
            compressor=Zlib(level=3),
        )
        array.attrs.update(
            dict(
                _ARRAY_DIMENSIONS=["y", "x"],
                segment=mask.segment,
                volume=VOLUME,
                grid=GRID,
                level=0,
                mode=mask.mode,
                sha256_xyz=mask.xyz_sha256,
                excluded=0,
                eligible=255,
            )
        )
        for y in range(0, mask.height, chunk):
            for x in range(0, mask.width, chunk):
                height, width = min(chunk, mask.height - y), min(chunk, mask.width - x)
                tile = mask.tile(x, y, width, height)
                if tile.any():
                    array[y : y + height, x : x + width] = tile.astype(np.uint8) * 255
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        stage.rename(path)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List all verified segments with pixel counts")
    tile = commands.add_parser("tile", help="Write a PNG or TIFF crop")
    store = commands.add_parser("zarr", help="Export the complete native canvas")
    for command in (tile, store):
        command.add_argument("segment")
        command.add_argument("output", type=Path)
        command.add_argument("--mode", choices=["strict", "coverage"], default="strict")
    tile.add_argument("--xywh", type=int, nargs=4, required=True, metavar=("X", "Y", "W", "H"))
    store.add_argument("--chunk", type=int, default=512)
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            print("segment,width,height,strict_pixels,coverage_pixels")
            for segment in segments():
                strict = TrainingMask.open(segment)
                coverage = TrainingMask.open(segment, mode="coverage")
                print(
                    f"{segment},{strict.width},{strict.height},{strict.eligible_pixels},{coverage.eligible_pixels}"
                )
            return
        mask = TrainingMask.open(args.segment, mode=args.mode)
        if args.command == "tile":
            count = save_tile(mask, args.output, tuple(args.xywh))
            print(f"Kept {count} of {args.xywh[2] * args.xywh[3]} pixels")
        else:
            save_zarr(mask, args.output, args.chunk)
            print(
                f"Wrote {mask.height} by {mask.width} YX array with {mask.eligible_pixels} eligible pixels"
            )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
