#!/usr/bin/env python3
"""Score sparse or dense geometry against the benchmark height grid."""

import argparse
import json
from pathlib import Path

import numpy as np

from orthoslam.input import load_arrays
from orthoslam.reconstruction import height_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("descriptor", type=Path, help="reconstruction.json for this scene")
    parser.add_argument("reference", type=Path, help="Height reference NPZ for this scene")
    parser.add_argument("--offset", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    args = parser.parse_args()
    geometry = load_arrays(args.geometry)
    if "anchored" in geometry:
        key = "points" if "points" in geometry else "xyz"
        points = geometry[key][geometry["anchored"].astype(bool)]
    else:
        points = geometry["xyz"]
    points = points[np.isfinite(points).all(axis=1)] + args.offset
    print(
        json.dumps(
            height_metrics(
                points, json.loads(args.descriptor.read_text()), load_arrays(args.reference)
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
