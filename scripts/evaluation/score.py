#!/usr/bin/env python3
"""Score a georeferenced trajectory on one flight."""

import argparse
import json

from orthoslam.evaluation import interpolate, score
from orthoslam.input import load_arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory")
    parser.add_argument("reference")
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--offset", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    parser.add_argument("--stream", choices=("causal", "final"), default="causal")
    parser.add_argument(
        "--offline", action="store_true", help="Interpolate locally reconstructed poses"
    )
    parser.add_argument("--max-gap", type=int, help="Maximum interpolation gap in frame IDs")
    args = parser.parse_args()
    prediction = load_arrays(args.trajectory)
    reference = load_arrays(args.reference)
    if args.offline:
        prediction = interpolate(
            prediction, args.start, args.end, args.max_gap, reference.get("timestamps")
        )
    print(
        json.dumps(
            score(
                prediction,
                reference,
                args.start,
                args.end,
                args.stream,
                args.offset,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
