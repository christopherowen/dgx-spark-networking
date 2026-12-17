"""Bundle repository include/ headers into sparknet/_include/ during wheel builds.

All project metadata lives in pyproject.toml. This hook ensures that both
source checkouts (include/) and installed wheels (sparknet/_include/) expose
the exact same C/C++/CUDA headers via ``sparknet.include_dir()`` without
duplicating header files in version control.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

_ROOT = Path(__file__).resolve().parent


class build_py(_build_py):
    def run(self) -> None:
        super().run()
        src_inc = _ROOT / "include"
        if not src_inc.is_dir():
            return
        dst_inc = Path(self.build_lib) / "sparknet" / "_include"
        dst_inc.mkdir(parents=True, exist_ok=True)
        for item in sorted(src_inc.iterdir()):
            if item.is_file() and item.suffix in {".h", ".hpp", ".cuh"}:
                shutil.copy2(item, dst_inc / item.name)


setup(cmdclass={"build_py": build_py})
