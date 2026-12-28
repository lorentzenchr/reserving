"""Locations and the command line shared by the scripts of study 1.

- ``data/``: triangles exported by ``export_data.R`` (not in git).
- ``output/``: everything the scripts generate (not in git). A smoke run reads
  and writes ``output/smoke/`` and never touches the files of a full run.
- ``results/``: the recorded reports of the full run (in git), the baseline
  for a repeat.
"""

from __future__ import annotations

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"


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
