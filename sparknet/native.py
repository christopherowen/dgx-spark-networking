"""Native C/C++/CUDA library and header discovery for dgx-spark-networking.

CPU-only module (imports nothing from torch or TileLang) so Makefiles, CMake,
and downstream Python/C++/Rust build scripts can locate sparknet's public
headers and C sources from either a source checkout or an installed wheel.

Usage::

    python3 -m sparknet.native --include
    python3 -m sparknet.native --cflags
    python3 -m sparknet.native --sources
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_ROOT.parent

_HEADER_NAMES = (
    "sparknet.h",
    "sparknet.hpp",
    "sparknet_version.h",
    "sparknet_config.h",
    "sparknet_roce_proxy.h",
    "sparknet_roce_mesh.h",
    "sparknet_roce_device.cuh",
)

_C_SOURCE_NAMES = (
    "_roce_proxy.c",
    "_roce_config.c",
)


def include_dir() -> Path:
    """Return the directory containing sparknet's C/C++/CUDA public headers."""
    bundled = _PKG_ROOT / "_include"
    if (bundled / "sparknet.h").is_file():
        return bundled
    repo_inc = _REPO_ROOT / "include"
    if (repo_inc / "sparknet.h").is_file():
        return repo_inc
    raise FileNotFoundError(
        "sparknet C/C++ headers not found (checked package _include/ and repository include/)"
    )


def header_files() -> tuple[Path, ...]:
    """Return paths to all public C/C++/CUDA header files."""
    inc = include_dir()
    return tuple(inc / name for name in _HEADER_NAMES if (inc / name).is_file())


def c_sources() -> tuple[Path, ...]:
    """Return paths to the plain-C source files that build libsparknet_roce."""
    oneshot_dir = _PKG_ROOT / "oneshot"
    return tuple(oneshot_dir / name for name in _C_SOURCE_NAMES)


def cflags() -> list[str]:
    """Compiler flags required to include sparknet headers."""
    return [f"-I{include_dir()}"]


def ldflags() -> list[str]:
    """Linker flags required alongside libsparknet_roce."""
    return ["-libverbs", "-lpthread"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python3 -m sparknet.native",
        description="Print sparknet native C/C++/CUDA header and source paths.",
    )
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--include", action="store_true", help="print include directory")
    group.add_argument("--sources", action="store_true", help="print C source files")
    group.add_argument("--cflags", action="store_true", help="print -I include flag")
    group.add_argument("--ldflags", action="store_true", help="print linker flags")
    group.add_argument("--json", action="store_true", help="print all paths as JSON")
    args = ap.parse_args(argv)

    if args.include:
        print(include_dir())
    elif args.sources:
        print(" ".join(str(p) for p in c_sources()))
    elif args.cflags:
        print(" ".join(cflags()))
    elif args.ldflags:
        print(" ".join(ldflags()))
    elif args.json:
        print(
            json.dumps(
                {
                    "include_dir": str(include_dir()),
                    "headers": [str(p) for p in header_files()],
                    "c_sources": [str(p) for p in c_sources()],
                    "cflags": cflags(),
                    "ldflags": ldflags(),
                },
                indent=2,
            )
        )
    else:
        print(f"include_dir={include_dir()}")
        print("c_sources=" + " ".join(str(p) for p in c_sources()))
        print("cflags=" + " ".join(cflags()))
        print("ldflags=" + " ".join(ldflags()))
    return 0


__all__ = ["c_sources", "cflags", "header_files", "include_dir", "ldflags"]

if __name__ == "__main__":
    sys.exit(main())
