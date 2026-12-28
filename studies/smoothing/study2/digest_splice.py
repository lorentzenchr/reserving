"""Table of the SPLICE portfolios (part I of the report).

Ratio of mean losses against raw chain ladder with its standard error; the
portfolios are the replicates. Groups: paid and incurred, 90 and 300 claims
per quarter. For paid, the first two lags are dropped (cells of zero).

Input: output/sim_splice<kind>_n<claims>.npz of splice_eval.py.
Output: stdout. Runtime: seconds.
"""

import warnings

import paths2
from report2 import Sc

NAMES = [
    "scipy_reml|s0",
    "scipy_reml|s3",
    "scipy_reml|s7",
    "f|vol|o2|s3|0.01",
    "f|vol|o2|s3|0.1",
    "f|vol|o2|s3|1",
    "f|vol|o2|s3|10",
    "f|vol|o2|s7|0.1",
    "f|vol|o2|s7|1",
    "f|vol|o2|s7|10",
    "f|vol|o2|s7|reml",
    "f|vol|o2|s3|reml",
    "f|vol|o2|s3|gcv",
    "f|vol|o2|s3|loo",
    "f|vol|o2|s3|cp_raw",
    "f|vol|o2|s3|cp_stab",
    "f|vol|o2|s3|linkcv",
    "f|vol|o2|s3|linkcv_n",
    "f|vol|o2|s3|diagcv",
    "f|vol|loglag|s3|reml",
    "f|vol|loglag|s3|1",
    "f|vol|loglag|s3|10",
    "f|vol|loglag|s3|100",
    "f|vol|loglag|s3|linkcv",
    "f|vol|loglag|s3|linkcv_n",
    "logf|vol|o2|s3|0.1",
    "f|vol|o3|s3|0.1",
    "f|none|o2|s3|0.1",
    "f|se_stab|o2|s3|0.1",
]
LABS = ("total", "origins", "young", "old", "cf_qtr", "factors")
FREE = ("iso", "uni", "conv", "pool", "loclin", "curve")  # no lamb to choose


def cell(ratio: float, se: float) -> str:
    if abs(ratio) < 1e4:
        return f"{ratio:9.3f} ({se:.3f})"
    return f"{ratio:16.3g}"


def main() -> None:
    args = paths2.parser(__doc__).parse_args()
    warnings.simplefilter("ignore")
    folder = paths2.output_dir(args.smoke)
    for name in (
        "splicepaid_n90",
        "splicepaid_n300",
        "spliceinc_n90",
        "spliceinc_n300",
    ):
        if not (folder / f"sim_{name}.npz").exists():
            print(f"\nSPLICE {name}: no results")
            continue
        s = Sc({"name": name}, folder)
        extra = sorted(n for n in s.names if n.startswith(FREE))
        print(
            f"\nSPLICE {name}: {s.reps} portfolios, {s.n} factors,"
            f" reserve share {s.share:.3f}; ratio (se)"
        )
        print(" " * 28 + "".join(f"{lab:>16s}" for lab in LABS))
        for n in NAMES + extra:
            if n in s.idx:
                print(f"{n:28s}" + "".join(cell(*s.ratio(lab, n)) for lab in LABS))


if __name__ == "__main__":
    main()
