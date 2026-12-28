"""Run study 2 and assemble its report.

Steps (each is a script that can also be run on its own), with the part of
the report they produce:

A  verify_headline.py                 headline numbers again with the package
B  validate2.py                       engine against the package and scipy
C  timing.py                          runtime per fit
D  gridsearch_check.py                GridSearchCV with DiagonalSplit
E  simulate2.py -> report2.py         main simulation, full tables T0-T8
F  digest.py                          the same, narrow summaries
G  ext.py --part 1 -> digest_ext.py   penalty axes, precision weights, CV designs
H  ext.py --part 2 -> digest_ext.py   start of the smoothing
I  splice_gen.R -> splice_eval.py -> digest_splice.py   SPLICE portfolios
J  real2.py -> report_real.py         real triangles
K  real2.py --late -> report_real.py --late   real triangles, later start
L  yearly_study1.py -> report_yearly.py   yearly lags, one default for both units

Parts I, J and K need R: splice_gen.R generates the portfolios (and installs
SynthETIC and SPLICE into data/rlib if they are missing), and the real
triangles are those of ../study1/export_data.R. With --no-r, these parts are
left out unless their data exist already.

Output: output/report.txt, to compare with results/report.txt.
Runtime: about an hour with 7 processes; --smoke: about 5 minutes, with all
files under output/smoke/ and the portfolios in data/splice_smoke.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time

import paths2

HEADLINES = ("liab15_I15_k0.3", "incdip_I20_k0.6", "liab30_I20_k0.1")


def python(script: str, *flags: str) -> str:
    """Run a script of this folder with the current interpreter."""
    cmd = [sys.executable, str(paths2.HERE / script), *flags]
    print(f"--- {script} {' '.join(flags)}", flush=True)
    t = time.perf_counter()
    res = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
    print(f"    done in {time.perf_counter() - t:.0f} s", flush=True)
    return res.stdout


def rscript(path, *flags: str) -> bool:
    exe = shutil.which("Rscript")
    if exe is None:
        print(f"--- {path.name}: Rscript not found, skipped", flush=True)
        return False
    print(f"--- {path.name} {' '.join(flags)}", flush=True)
    subprocess.run([exe, str(path), *flags], check=True)
    return True


def main() -> None:
    p = paths2.parser(__doc__, jobs=True)
    p.add_argument("--no-r", action="store_true", help="do not call R")
    args = p.parse_args()
    smoke = ["--smoke"] if args.smoke else []
    par = [*smoke, "--jobs", str(args.jobs)]
    parts = {}

    python("simulate2.py", *par)
    parts["A headline check (verify_headline.py)"] = "".join(
        python("verify_headline.py", name, *smoke) for name in HEADLINES
    )
    parts["B validation (validate2.py)"] = python("validate2.py")
    parts["C timing (timing.py)"] = python("timing.py", *smoke)
    parts["D GridSearchCV + DiagonalSplit (gridsearch_check.py)"] = python(
        "gridsearch_check.py"
    )
    parts["E main simulation (simulate2.py, report2.py)"] = python("report2.py", *smoke)
    parts["F digest of the main simulation (digest.py)"] = python("digest.py", *smoke)
    python("ext.py", *par)
    parts["G extension 1 (ext.py, digest_ext.py --part 1)"] = python(
        "digest_ext.py", "--part", "1", *smoke
    )
    parts["H extension 2 (ext.py, digest_ext.py --part 2)"] = python(
        "digest_ext.py", "--part", "2", *smoke
    )

    splice = paths2.DATA / ("splice_smoke" if args.smoke else "splice")
    if not any(splice.glob("splice_*.csv")) and not args.no_r:
        rscript(paths2.HERE / "splice_gen.R", *smoke, str(min(args.jobs, 4)))
    title = "I SPLICE (splice_gen.R, splice_eval.py, digest_splice.py)"
    if any(splice.glob("splice_*.csv")):
        python("splice_eval.py", *par)
        parts[title] = python("digest_splice.py", *smoke)
    else:
        parts[title] = "left out: no portfolios\n"

    triangles = paths2.STUDY1 / "data"
    if not (triangles / "GenIns.csv").exists() and not args.no_r:
        rscript(paths2.STUDY1 / "export_data.R")
    j = "J real data (real2.py, report_real.py)"
    k = "K real data, later start (real2.py --late, report_real.py --late)"
    if (triangles / "GenIns.csv").exists():
        python("real2.py", *smoke)
        parts[j] = python("report_real.py", *smoke)
        python("real2.py", "--late", *smoke)
        parts[k] = python("report_real.py", "--late", *smoke)
    else:
        parts[j] = parts[k] = "left out: no triangles\n"

    python("yearly_study1.py", *par)
    parts["L yearly lags (yearly_study1.py, report_yearly.py)"] = python(
        "report_yearly.py", *smoke
    )

    out = paths2.output_dir(args.smoke) / "report.txt"
    with out.open("w") as fh:
        fh.write(HEADER)
        for title, text in parts.items():
            fh.write(f"\n{'#' * 80}\n# PART {title}\n{'#' * 80}\n{text}")
    print(f"Report: {out}\nRecorded full run: {paths2.RESULTS / 'report.txt'}")


HEADER = """SECOND SMOOTHING STUDY - full tables
Naming of variants: scale|weights|penalty|sK|tuning. K = number of leading factors left as estimated:
  s0 = smooth all lags, s3 = start_dev=5 with quarterly lags (in-year factors as estimated),
  s7 = start after two origin years (start_dev=9), s11 = after three (start_dev=13).
  scipy_reml|sK = scipy's whittaker_henderson with lamb='reml', as WhittakerHenderson(lamb="reml").
Ratios: mean loss of a variant / mean loss of raw chain ladder on the same triangles (< 1 = better).
"""

if __name__ == "__main__":
    main()
