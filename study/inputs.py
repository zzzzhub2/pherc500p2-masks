"""Fetch public study objects, or verify the local cache without a network connection."""

import argparse
import hashlib
import time
import urllib.request
from pathlib import Path

from .storage import RECORDS, load_json

PREFIX = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0500P2/"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url: str, size: int, digest: str) -> bytes:
    """Retry network failures. Never silently update an input after upstream changes."""
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "pherc-masks/1.0"})
            with urllib.request.urlopen(request, timeout=45) as response:
                content = response.read(size + 1)
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    if len(content) != size or hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Changed public input at {url}")
    return content


def verify(raw: Path, *, fetch: bool = False) -> None:
    records = load_json(RECORDS / "inputs.json")
    if fetch:
        raw.mkdir(parents=True, exist_ok=True)
    for i, record in enumerate(records):
        name, url = record["file"], record["url"]
        if Path(name).name != name or not url.startswith(PREFIX):
            raise ValueError(f"Unexpected input path {name}")
        path = raw / name
        if not path.exists() and fetch:
            content = download(url, record["bytes"], record["sha256"])
            with path.open("xb") as target:
                target.write(content)
            if i % 50 == 0:
                print(i + 1, name, flush=True)
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise ValueError(f"Input checksum mismatch for {name}")
    print("Verified", len(records), "public inputs.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--fetch", action="store_true", help="Download missing input files")
    args = parser.parse_args()
    verify(args.raw, fetch=args.fetch)
