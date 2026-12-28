"""Run study 1 from the data export to the reports.

Steps (each is a script that can also be run on its own):

1. export_data.R         data/<triangle>.csv, only if they are missing (needs R)
2. validate_engine.py    engine against the package
3. simulate.py           output/sim_<scenario>.npz
4. analyse_sim.py        output/sim_summary.parquet
5. backtest.py           output/backtest.parquet, output/full.parquet
6. analyse_real.py       output/backtest_summary.csv
7. report.py             output/report.txt
8. extension.py          output/ext_*.parquet
9. report_extension.py   output/report_extension.txt
10. balance.py           output/balance.txt

Runtime: about 40 minutes with 7 processes; --smoke: about 2 minutes, with
all files under output/smoke/. Compare the reports with those in results/.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time

import paths


def python(script: str, *flags: str) -> str:
    """Run a script of this folder with the current interpreter."""
    cmd = [sys.executable, str(paths.HERE / script), *flags]
    print(f"--- {script} {' '.join(flags)}", flush=True)
    t = time.perf_counter()
    res = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
    print(f"    done in {time.perf_counter() - t:.0f} s", flush=True)
    return res.stdout


def main() -> None:
    args = paths.parser(__doc__, jobs=True).parse_args()
    smoke = ["--smoke"] if args.smoke else []
    par = [*smoke, "--jobs", str(args.jobs)]
    out = paths.output_dir(args.smoke)
    if not (paths.DATA / "GenIns.csv").exists():
        rscript = shutil.which("Rscript")
        if rscript is None:
            sys.exit("Rscript not found: export_data.R needs R.")
        print("--- export_data.R", flush=True)
        subprocess.run([rscript, str(paths.HERE / "export_data.R")], check=True)
    print(python("validate_engine.py", *smoke).splitlines()[-1])
    python("simulate.py", *par)
    python("analyse_sim.py", *smoke)
    python("backtest.py", *par)
    python("analyse_real.py", *smoke)
    python("report.py", *smoke)
    python("extension.py", *par)
    python("report_extension.py", *smoke)
    (out / "balance.txt").write_text(python("balance.py", *smoke))
    print(f"Reports: {out / 'report.txt'}, {out / 'report_extension.txt'}")
    print(f"Recorded full run: {paths.RESULTS}")


if __name__ == "__main__":
    main()
