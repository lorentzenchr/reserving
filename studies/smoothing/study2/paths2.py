"""Locations and the command line shared by the scripts of study 2.

- ``data/``: SPLICE portfolios and the private R library of ``splice_gen.R``
  (not in git). The real triangles are those of study 1 (``../study1/data``).
- ``output/``: everything the scripts generate (not in git). A smoke run reads
  and writes ``output/smoke/`` and never touches the files of a full run.
- ``results/``: the recorded report of the full run (in git), the baseline for
  a repeat.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"
STUDY1 = HERE.parent / "study1"


def output_dir(smoke: bool = False) -> Path:
    """Folder of the generated files; it is created if it does not exist."""
    out = HERE / "output" / "smoke" if smoke else HERE / "output"
    out.mkdir(parents=True, exist_ok=True)
    return out


def parser(doc: str | None, jobs: bool = False) -> argparse.ArgumentParser:
    """Command line with ``--smoke`` and, for parallel scripts, ``--jobs``."""
    p = argparse.ArgumentParser(
        description=doc, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="small run to try the pipeline; reads and writes output/smoke/",
    )
    if jobs:
        p.add_argument(
            "--jobs", type=int, default=7, help="number of processes (default: 7)"
        )
    return p


def study1(name: str) -> ModuleType:
    """A module of study 1, e.g. its simulator or its loader of the triangles."""
    if str(STUDY1) not in sys.path:
        sys.path.append(str(STUDY1))
    return importlib.import_module(name)


def single_thread() -> None:
    """One BLAS thread per process: the scripts run one process per core.

    Call it before numpy is imported.
    """
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[var] = "1"
