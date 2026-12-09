#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
setup.py for fk-synthetics
==========================

Optional SurfQuake add-on: frequency-wavenumber synthetic seismograms with
CPS hprep96 / hspec96 / hpulse96 / fmech96 (R. B. Herrmann, SLU).

The Python modules always install.  The Fortran program hspec96 is
compiled with ``numpy.f2py`` into ``fk_synthetics._hspec96``.  If that
fails (no Fortran compiler, ...) a warning is printed and the package is
installed without it, the same way SurfQuake treats its Cython modules.

Why not numpy.distutils?  It was removed in NumPy 2.0 and does not exist
on Python >= 3.12 at all, so it cannot build in every environment that
SurfQuake supports.  Here f2py is called as a command, which picks the
meson back-end on modern NumPy (NumPy >= 1.26).

Environment variables
---------------------
FK_SYNTHETICS_NO_FORTRAN=1        skip the Fortran build
FK_SYNTHETICS_REQUIRE_FORTRAN=1   make a failed Fortran build an error
FC=/path/to/gfortran              Fortran compiler to use
FFLAGS="..."                      Fortran flags (default: -O2 -std=legacy)
"""

import glob
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import warnings

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext

HERE = os.path.dirname(os.path.abspath(__file__))
FORTRAN_DIR = os.path.join(HERE, "src", "fk_synthetics", "fortran")
F2PY_MODULE = "_hspec96"                 # name declared in hspec96.pyf
PYF = "hspec96.pyf"
FORTRAN_SOURCES = [
    "hspec96_mod.f",        # CPS hspec96.f with program -> subroutine hspec96_main
    "argv_env_compat.f",    # mnmarg/mgtarg read the CPS_ARGV environment variable
    "cmdline_compat.f",     # lgstr
    "igetmod.f",            # CPS getmod
    "mchdep.f",
]


def _truthy(name):
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _numpy_version():
    import numpy
    major, minor = numpy.__version__.split(".")[:2]
    return int(major), int(minor)


class BuildF2Py(build_ext):
    """build_ext that compiles the Fortran kernel through ``numpy.f2py``."""

    def build_extension(self, ext):
        if ext.name != "fk_synthetics." + F2PY_MODULE:
            return super().build_extension(ext)

        if _truthy("FK_SYNTHETICS_NO_FORTRAN"):
            self._remove_stale(ext)
            warnings.warn("FK_SYNTHETICS_NO_FORTRAN set: hspec96 Fortran kernel not built.")
            return
        try:
            self._build_f2py(ext)
        except Exception as exc:  # optional component
            self._remove_stale(ext)
            if _truthy("FK_SYNTHETICS_REQUIRE_FORTRAN"):
                raise
            warnings.warn(
                "\n*** fk-synthetics: could not compile the hspec96 Fortran "
                f"kernel with numpy.f2py ({exc}).\n*** The Python modules are "
                "installed, but HSpec96.run_hspec() will not work.\n*** Install "
                "a Fortran compiler (e.g. gfortran) and reinstall to enable it.\n"
            )

    def _remove_stale(self, ext):
        """pip builds in-tree: never ship an extension left in build/ by an
        earlier, successful build when this one failed or was skipped."""
        target = os.path.abspath(self.get_ext_fullpath(ext.name))
        if os.path.exists(target):
            os.remove(target)

    def _build_f2py(self, ext):
        target = os.path.abspath(self.get_ext_fullpath(ext.name))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        sources = [os.path.join(FORTRAN_DIR, s) for s in [PYF] + FORTRAN_SOURCES]

        env = dict(os.environ)
        env.setdefault("FFLAGS", "-O2 -std=legacy")

        with tempfile.TemporaryDirectory(prefix="fk_f2py_") as tmp:
            cmd = [sys.executable, "-m", "numpy.f2py", "-c"]
            if _numpy_version() >= (1, 26):
                cmd += ["--backend", "meson"]
            cmd += sources
            print("running:", " ".join(cmd))
            proc = subprocess.run(cmd, cwd=tmp, env=env,
                                  stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True)
            if proc.returncode != 0:
                print(proc.stdout[-6000:])
                raise RuntimeError(f"f2py exited with status {proc.returncode}")

            suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
            built = glob.glob(os.path.join(tmp, F2PY_MODULE + suffix))
            if not built:
                built = [p for p in glob.glob(os.path.join(tmp, F2PY_MODULE + ".*"))
                         if p.endswith((".so", ".pyd"))]
            if not built:
                print(proc.stdout[-6000:])
                raise RuntimeError("f2py did not produce an extension module")
            shutil.copyfile(built[0], target)
            # Windows/MinGW: f2py may leave runtime DLLs in .libs next to it
            libs = os.path.join(tmp, ".libs")
            if os.path.isdir(libs):
                dst = os.path.join(os.path.dirname(target), ".libs")
                shutil.copytree(libs, dst, dirs_exist_ok=True)
        print(f"fk-synthetics: built {target}")


with open(os.path.join(HERE, "requirements.txt")) as fh:
    install_requires = [l.strip() for l in fh
                        if l.strip() and not l.lstrip().startswith("#")]

readme = os.path.join(HERE, "README.md")
long_description = open(readme).read() if os.path.isfile(readme) else ""

setup(
    name="fk-synthetics",
    version="0.1.2",
    description="Generate Synthetic Seismograms Frequency Wavenumber Integration",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Roberto Cabieces Diaz",
    license="GPL-3.0-or-later",
    python_requires=">=3.9",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    package_data={"fk_synthetics": ["fortran/*.f", "fortran/*.pyf"]},
    include_package_data=True,
    install_requires=install_requires,
    extras_require={"test": ["pytest"]},
    # placeholder: BuildF2Py does the real work
    ext_modules=[Extension("fk_synthetics." + F2PY_MODULE, sources=[])],
    cmdclass={"build_ext": BuildF2Py},
    entry_points={"console_scripts": ["fk = fk_synthetics.cli.main:main"]},
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Fortran",
        "License :: OSI Approved :: GNU General Public License v3 or later (GPLv3+)",
        "Topic :: Scientific/Engineering :: Physics",
    ],
    zip_safe=False,
)
