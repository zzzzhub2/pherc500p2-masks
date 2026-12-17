"""Check rebuilt study outputs against the published records."""

import argparse
import csv
import math
from pathlib import Path

from .storage import RECORDS, load_json


def read(path: Path):
    if path.suffix == ".json":
        return load_json(path)
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def compare(expected, actual, location):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"Different keys at {location}")
        for key, value in expected.items():
            compare(value, actual[key], f"{location}/{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise ValueError(f"Different row count at {location}")
        for i, (left, right) in enumerate(zip(expected, actual, strict=True)):
            compare(left, right, f"{location}/{i}")
    elif actual != expected:
        if isinstance(expected, float) or (
            isinstance(expected, str) and any(s in expected for s in (".", "e", "E"))
        ):
            try:
                if math.isclose(float(expected), float(actual), rel_tol=1e-7, abs_tol=1e-9):
                    return
            except (ValueError, TypeError):
                pass
        raise ValueError(f"Mismatch at {location} expected {expected}, got {actual}")


def check(out: Path):
    records = sorted(RECORDS.glob("*.csv")) + [
        RECORDS / name
        for name in (
            "summary.json",
            "injections.json",
            "uniform-summary.json",
            "excluded.json",
            "offset-coefficients.json",
        )
    ]
    for record in records:
        compare(read(record), read(out / record.name), record.name)
    print(f"Confirmed {len(records)} study outputs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    check(parser.parse_args().out)
