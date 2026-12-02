"""Download or verify the checkpoint files used by the release."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def main():
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
    torch_root = Path(
        os.environ.get(
            "TORCH_HOME", Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "torch"
        )
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=manifest, nargs="+")
    parser.add_argument("--directory", type=Path, default=torch_root / "hub/checkpoints")
    parser.add_argument("--verify", action="store_true", help="Validate existing files only")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for name in args.model:
        spec = manifest[name]
        path = args.directory / spec["file"]
        if path.exists():
            if digest(path) != spec["sha256"]:
                raise RuntimeError(f"Checkpoint digest differs: {path}")
        else:
            if args.verify or "url" not in spec:
                raise FileNotFoundError(f"Get {spec['file']} from the model's official release")
            with tempfile.NamedTemporaryFile(dir=args.directory, delete=False) as tmp:
                staging = Path(tmp.name)
                try:
                    with urlopen(spec["url"], timeout=60) as source:
                        shutil.copyfileobj(source, tmp)
                    tmp.flush()
                    if digest(staging) != spec["sha256"]:
                        raise RuntimeError(f"Downloaded checkpoint digest differs: {name}")
                    staging.replace(path)
                finally:
                    staging.unlink(missing_ok=True)
        print(f"{name}: verified {path.name}")


if __name__ == "__main__":
    main()
