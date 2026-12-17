"""Regression tests for the inference rules and the two geometry-only selection plans."""

import csv
import unittest

import numpy as np

from study.geometry import Node, classify, register, source_classes
from study.paired import pair_plan
from study.plan import plan
from study.storage import RECORDS, load_json


def plane(height, width):
    y, x = np.mgrid[:height, :width]
    return np.stack((x + 3.0, y + 3.0, y * 0.0 + 8), axis=-1)


class StudyTests(unittest.TestCase):
    def test_fit_and_perturbation(self):
        xyz = plane(42, 42)
        xyz[:, :, 2] += 0.02 * xyz[:, :, 0] * xyz[:, :, 1]
        self.assertTrue(classify(xyz).matches.all())
        xyz[3, 3, 2] += 0.2
        self.assertFalse(classify(xyz).matches[0, 0])
        xyz[4, 5, 0] = np.nan
        self.assertFalse(classify(xyz).valid[0, 0])
        self.assertEqual(source_classes(xyz)[0][4, 5], Node.INVALID)

    def test_incomplete_cell(self):
        self.assertEqual(classify(plane(3, 3)).matches.size, 0)
        self.assertEqual(classify(plane(14, 15)).matches.shape, (2, 2))

    def test_registration_and_boundaries(self):
        xyz = plane(16, 20)
        classes = np.ones((16, 20), np.uint8)
        classes[:, 3:5] = Node.SIGNATURE
        mapped, dist = register(xyz, classes, xyz + 0.1)
        self.assertTrue((mapped[1:-1, 3:5] == Node.SIGNATURE).all())
        self.assertLess(np.nanmax(dist), 0.11)
        self.assertTrue((mapped[-1] == Node.UNCERTAIN).all())
        mapped, _ = register(xyz, classes, xyz + [0, 0, 0.51])
        self.assertTrue((mapped == Node.UNCERTAIN).all())

    def test_sparse_geometry(self):
        xyz = plane(2, 2)
        classes = np.ones((2, 2), np.uint8)
        point = xyz[:1, :1] + 0.25
        self.assertEqual(register(xyz, classes, point)[0].item(), Node.CLEAR)
        classes[:] = 0
        self.assertEqual(register(xyz, classes, point)[0].item(), Node.UNCERTAIN)
        self.assertEqual(register(xyz, classes, -point)[0].item(), Node.INVALID)

    def test_competing_surface(self):
        sheet = plane(4, 4)
        source = np.concatenate((sheet, sheet + [0, 0, 0.1]), axis=0)
        mapped, _ = register(source, np.ones(source.shape[:2], np.uint8), sheet)
        self.assertTrue((mapped == Node.UNCERTAIN).all())

    def test_fixed_plans_and_exclusions(self):
        self.assertEqual(pair_plan(), load_json(RECORDS / "pairs.json"))
        self.assertEqual(plan(), load_json(RECORDS / "uniform.json"))
        pinned = {row["file"] for row in load_json(RECORDS / "inputs.json")}
        self.assertEqual(len(pinned), 746)
        for planned, excluded in (("pairs", "excluded"), ("uniform", "uniform-missing")):
            names = {row["file"] for row in load_json(RECORDS / f"{planned}.json")}
            omitted = {row["file"] for row in load_json(RECORDS / f"{excluded}.json")}
            self.assertEqual(names - pinned, omitted)

    def test_score_tables(self):
        with (RECORDS / "uniform.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 23)
        self.assertEqual(sum(float(row["gain"]) > 0 for row in rows), 20)
        with (RECORDS / "offset-folds.csv").open() as stream:
            folds = list(csv.DictReader(stream))
        self.assertEqual(sum(int(row["test_tiles"]) for row in folds), 266)
        for fold in folds:
            self.assertEqual(
                len({fold[k] for k in ("random", "contrast", "coverage", "strict")}), 1
            )
