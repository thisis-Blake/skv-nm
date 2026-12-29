"""Build hook: compiles the C engine (one shared library per CPU variant) into the wheel and ships
the C sources so other variants can be built on demand. Needs a C99 compiler with OpenMP (gcc).

Environment: SKV_ENGINE_BUILD_VARIANTS (default "vnni,avx2,scalar"), CC (default gcc).
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution

HERE = Path(__file__).resolve().parent
SOURCES = [HERE / "src" / "skv_engine.c", HERE / "src" / "skv_shard_format.h", HERE / "include" / "skv_engine.h"]


def _flags() -> tuple[dict[str, list[str]], list[str], list[str]]:
    """Compiler flags from skv_engine/_lib.py (single source of truth; stdlib-only module)."""
    spec = importlib.util.spec_from_file_location("_skv_lib_flags", HERE / "python" / "skv_engine" / "_lib.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.CFLAGS, mod.COMMON, mod.LINK


class BuildPy(build_py):
    def run(self) -> None:
        super().run()
        pkg = Path(self.build_lib) / "skv_engine"
        csrc = pkg / "_csrc"
        csrc.mkdir(parents=True, exist_ok=True)
        for f in SOURCES:
            shutil.copy2(f, csrc / f.name)
        libdir = pkg / "_lib"
        libdir.mkdir(parents=True, exist_ok=True)
        cflags, common, link = _flags()
        cc = os.environ.get("CC", "gcc")
        for v in [s.strip() for s in os.environ.get("SKV_ENGINE_BUILD_VARIANTS", "vnni,avx2,scalar").split(",") if s.strip()]:
            out = libdir / f"libskv_engine_{v}.so"
            cmd = [cc, *cflags[v], *common, f"-I{HERE / 'include'}", f"-I{HERE / 'src'}", str(SOURCES[0]), "-o", str(out), *link]
            print("skv-engine:", " ".join(cmd))
            subprocess.run(cmd, check=True)


class BinaryDistribution(Distribution):
    def has_ext_modules(self) -> bool:  # platform wheel: it carries shared libraries
        return True


setup(cmdclass={"build_py": BuildPy}, distclass=BinaryDistribution)
