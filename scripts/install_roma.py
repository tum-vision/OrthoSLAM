"""Install the benchmark RoMa v2 revision with compatible package metadata."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


REPOSITORY = "https://github.com/Parskatt/RoMaV2.git"
REVISION = "7151f3846ad0c89c213afb6803966484a6dd76e0"


def main():
    with TemporaryDirectory(prefix="orthoslam-roma-") as directory:
        subprocess.run(["git", "init", "--quiet", directory], check=True)
        subprocess.run(
            ["git", "fetch", "--quiet", "--depth", "1", REPOSITORY, REVISION],
            cwd=directory,
            check=True,
        )
        subprocess.run(
            ["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"],
            cwd=directory,
            check=True,
        )
        metadata = Path(directory) / "pyproject.toml"
        requirements = metadata.read_text()
        backport = '    "dataclasses>=0.8",\n'
        torchvision = '"torchvision>=0.23.0"'
        if backport not in requirements or torchvision not in requirements:
            raise RuntimeError("Unexpected RoMa v2 dependency metadata")
        # Python provides dataclasses. The benchmark uses torchvision 0.21.
        metadata.write_text(
            requirements.replace(backport, "").replace(torchvision, '"torchvision>=0.21.0"')
        )
        subprocess.run([sys.executable, "-m", "pip", "install", directory], check=True)


if __name__ == "__main__":
    main()
