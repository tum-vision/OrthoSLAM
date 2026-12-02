"""Connect a benchmark input bundle to the downloaded scene media."""

import argparse
from pathlib import Path

from . import movingdrone, multifly, uavscenes


def assemble(dataset, source, output, names=None):
    target_root = output / dataset / "scenes"
    if not target_root.is_dir():
        raise FileNotFoundError(f"Extract the benchmark input bundle under {output}")
    for name in names or sorted(
        path.name for path in target_root.iterdir() if path.is_dir()
    ):
        scene = target_root / name
        if not (scene / "benchmark.json").is_file():
            raise FileNotFoundError(
                f"No prepared benchmark inputs for {dataset}/{name}"
            )
        if dataset == "MultiFly":
            multifly.assemble_flight(scene, source)
        elif dataset == "MovingDrone":
            movingdrone.assemble_flight(scene, source)
        else:
            uavscenes.assemble_flight(scene, source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("MovingDrone", "UAVScenes", "MultiFly"))
    parser.add_argument("source", type=Path, help="Downloaded dataset root")
    parser.add_argument(
        "output", type=Path, help="Directory containing the extracted benchmark bundle"
    )
    parser.add_argument(
        "--scene", action="append", help="Prepare only the named flight (repeatable)"
    )
    args = parser.parse_args()
    assemble(args.dataset, args.source, args.output, args.scene)


if __name__ == "__main__":
    main()
