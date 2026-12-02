"""Verify the prepared benchmark files against their recorded SHA-256 digests."""

import argparse
import hashlib
import json
from pathlib import Path


def verify(root):
    entries = json.loads((root / "prepared_files.json").read_text())
    for map_manifest in sorted(root.glob("prepared*maps.json")):
        entries.extend(json.loads(map_manifest.read_text()))
    for row in entries:
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(
                "Manifest paths must be relative to the benchmark directory"
            )
        path = root / relative
        if path.stat().st_size != row["bytes"]:
            raise ValueError(f"Unexpected file size: {relative}")
        sha = hashlib.sha256()
        with path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                sha.update(block)
        if sha.hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected file digest: {relative}")
    return len(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    print(f"Verified {verify(args.data)} prepared files")


if __name__ == "__main__":
    main()
