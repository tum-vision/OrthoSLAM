#!/usr/bin/env python3
"""Summarize throughput and component measurements from the timing runs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing one timing mode's runs")
    args = parser.parse_args()
    groups = defaultdict(list)
    for path in sorted(args.directory.glob("*/*/timing.json")):
        groups[path.parent.parent.name].append(json.loads(path.read_text()))
    if not groups:
        parser.error("No per-flight timing files found")
    results = {}
    for dataset, flights in groups.items():
        components = defaultdict(list)
        for flight in flights:
            for frame in flight["per_frame_ms"]:
                for key, value in frame.items():
                    if value > 0:
                        components[key].append(value)
        input_fps = [f["async_input_fps"] for f in flights if f.get("async_input_fps") is not None]
        results[dataset] = dict(
            async_input_fps=mean(input_fps) if input_fps else None,
            flights=len(flights),
            throughput_poses_per_s=mean(f["output_poses_per_s"] for f in flights),
            dropped_percent=mean(f["dropped_percent"] for f in flights),
            mean_initialization_s=mean(f["initialization_s"] for f in flights),
            mean_component_ms={key: mean(values) for key, values in components.items()},
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
