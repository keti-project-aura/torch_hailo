"""Fail if a built sdist or wheel contains files that must not be redistributed.

Usage::

    python scripts/check_dist.py dist

Hailo installers, Dataflow Compiler wheels, drivers, and compiled artifacts are
proprietary or large. They are excluded by ``MANIFEST.in`` and ``.gitignore``;
this check makes sure that stays true for every release.
"""

from __future__ import annotations

import sys
import tarfile
import zipfile
from pathlib import Path

FORBIDDEN_SUFFIXES = (".run", ".whl", ".deb", ".hef", ".har", ".log")
FORBIDDEN_PARTS = ("hailo_ai_sw_suite", "hailo_dataflow_compiler", "hailort-pcie-driver", ".venv")


def members(path: Path) -> list[str]:
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            return archive.namelist()
    with tarfile.open(path) as archive:
        return archive.getnames()


def main() -> int:
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
    archives = sorted([*directory.glob("*.whl"), *directory.glob("*.tar.gz")])
    if not archives:
        print(f"no distributions found in {directory}", file=sys.stderr)
        return 1
    bad: list[str] = []
    for archive in archives:
        for name in members(archive):
            # The wheel itself is a .whl; only files inside the archive matter.
            if name.endswith(FORBIDDEN_SUFFIXES) or any(part in name for part in FORBIDDEN_PARTS):
                bad.append(f"{archive.name}: {name}")
        print(f"checked {archive.name}")
    if bad:
        print("forbidden files in distribution:", *bad, sep="\n  ", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
