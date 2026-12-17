"""Offline tests for all released data, for cropped supervision and for exports."""

import csv
import importlib.util
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from PIL import Image

from pherc_masks import TrainingMask, segments
from pherc_masks.cli import main, save_tile, save_zarr
from pherc_masks.core import DATA, _decode, _index, four_corners

FIRST = "20250611132918"


class MaskTests(unittest.TestCase):
    def setUp(self):
        self.mask = TrainingMask.open(FIRST)

    def test_all_segments(self):
        strict_count = coverage_count = 0
        self.assertEqual(len(segments()), 23)
        for name in segments():
            with self.subTest(segment=name):
                strict = TrainingMask.open(name)
                coverage = TrainingMask.open(name, mode="coverage")
                strict_count += strict.eligible_pixels
                coverage_count += coverage.eligible_pixels
                self.assertFalse((strict._faces & ~coverage._faces).any())
                self.assertFalse(strict.tile(strict.width - 20, 0, 20, strict.height).any())
                self.assertFalse(coverage.tile(0, coverage.height - 20, coverage.width, 20).any())
        self.assertEqual(strict_count, 353630400)
        self.assertEqual(coverage_count, 418070800)

    def test_cli_list(self):
        output = io.StringIO()
        with redirect_stdout(output):
            main(["list"])
        rows = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual(len(rows), 23)
        self.assertEqual(rows[0]["segment"], FIRST)

    def test_known_tiles(self):
        self.assertEqual(int(self.mask.tile(1280, 5760, 128, 128).sum()), 16384)
        self.assertFalse(self.mask.tile(1152, 5376, 128, 128).any())

    def test_non_aligned_window_against_independent_definition(self):
        rng = np.random.default_rng(102)
        for name in segments():
            mask = TrainingMask.open(name)
            with Image.open(DATA / name / "normalized_keep.tif") as image:
                keep = np.asarray(image) == 255
            for _ in range(5):
                x = int(rng.integers(mask.width - 83))
                y = int(rng.integers(mask.height - 37))
                tile = mask.tile(x, y, 83, 37)
                for dy, dx in ((0, 0), (12, 37), (36, 82)):
                    row, col = (y + dy) // 20, (x + dx) // 20
                    corners = keep[row : row + 2, col : col + 2]
                    expected = corners.size == 4 and corners.all()
                    self.assertEqual(tile[dy, dx], expected)

    def test_cache_isolation(self):
        self.assertIs(self.mask, TrainingMask.open(FIRST))
        tile = self.mask.tile(1280, 5760, 128, 128)
        tile[:] = False
        self.assertTrue(self.mask.tile(1280, 5760, 128, 128).all())

    def test_label_validity(self):
        valid = np.ones((128, 128), dtype=bool)
        valid[0, 0] = False
        self.assertEqual(int(self.mask.supervision(1280, 5760, valid).sum()), 16383)
        self.assertFalse(self.mask.supervision(1152, 5376, valid).any())
        for bad in (valid.astype(np.uint8), valid[None]):
            with self.assertRaises(ValueError):
                self.mask.supervision(0, 0, bad)

    def test_render_identity(self):
        self.mask.check_render((61, 10900, 7060), xyz_sha256=self.mask.xyz_sha256)
        with self.assertRaises(ValueError):
            self.mask.check_render((61, 7060, 10900))
        with self.assertRaises(ValueError):
            self.mask.check_render((61, 10900, 7060), xyz_sha256="wrong")
        for kwargs in (dict(volume="other"), dict(level=1), dict(mode="none")):
            with self.assertRaises(ValueError):
                TrainingMask.open(FIRST, **kwargs)
        with self.assertRaises(ValueError):
            TrainingMask.open("../unexpected")

    def test_bounds(self):
        for coords in (
            (-1, 0, 1, 1),
            (0, 0, 0, 2),
            (0, 0, 1, -4),
            (7059, 10899, 2, 1),
            (0, 10900, 1, 1),
        ):
            with self.assertRaises(ValueError):
                self.mask.tile(*coords)
        for value in (0.0, True, "0"):
            with self.assertRaises(TypeError):
                self.mask.tile(value, 0, 1, 1)

    def test_corruption_and_registration_rejected(self):
        record = _index()[FIRST]
        data = (DATA / FIRST / "normalized_keep.tif").read_bytes()
        with self.assertRaisesRegex(ValueError, "checksum"):
            _decode(FIRST, record, data[:-1])
        for changes in (
            dict(verified=False),
            dict(canvas=[1, 1]),
            dict(keep_quads=0),
            dict(vertices=[1, 1]),
        ):
            with self.assertRaises(ValueError):
                _decode(FIRST, record | changes, data)

    def test_faces(self):
        nodes = np.ones((4, 4), bool)
        nodes[1, 1] = False
        faces = four_corners(nodes)
        self.assertFalse(faces[:2, :2].any())
        self.assertEqual(int(faces.sum()), 5)
        with self.assertRaises(ValueError):
            four_corners(nodes.astype(np.uint8))

    def test_lossless_exports_and_existing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            for ext in (".png", ".tif"):
                path = Path(tmp) / ("test" + ext)
                self.assertEqual(save_tile(self.mask, path, (1280, 5760, 32, 32)), 1024)
                with Image.open(io.BytesIO(path.read_bytes())) as image:
                    self.assertTrue((np.asarray(image) == 255).all())
                with self.assertRaises(FileExistsError):
                    save_tile(self.mask, path, (0, 0, 1, 1))
            with self.assertRaises(ValueError):
                save_tile(self.mask, Path(tmp) / "bad.jpg", (0, 0, 10, 10))

    @unittest.skipUnless(
        importlib.util.find_spec("zarr"), "Install the zarr extra for round-trip tests"
    )
    def test_round_trip_zarr(self):
        import zarr

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.zarr"
            save_zarr(self.mask, path, 512)
            array = zarr.open_array(str(path), mode="r")
            self.assertEqual(array.shape, (10900, 7060))
            self.assertEqual(array.attrs["sha256_xyz"], self.mask.xyz_sha256)
            total = 0
            for y in range(0, self.mask.height, 768):
                chunk = array[y : y + 768, :]
                expected = self.mask.tile(0, y, self.mask.width, len(chunk))
                np.testing.assert_array_equal(chunk, expected.astype(np.uint8) * 255)
                total += int(np.count_nonzero(chunk))
            self.assertEqual(total, self.mask.eligible_pixels)
            with self.assertRaises(FileExistsError):
                save_zarr(self.mask, path)
