"""Narrow summaries of the simulation of study 2 (part F of the report).

Tables, selected by the argument (default: all):

- oracle: best fixed lamb per scenario (split-half) by family and group;
- rules: selection rules, fixed degrees of freedom and fixed values of lamb,
  with the share of "no smoothing" and the median of the chosen lamb;
- cands: what the package did at the time of the study (``scipy_reml|s0``),
  later starts, shape constraints, pooling, curves and other families;
- lamb: the oracle lamb per scenario, the degrees of freedom there, and the
  same for yearly lags;
- std: coverage of Mack's standard error with smoothed factors.

Columns: ratio against raw for total, origins, young, old, cf_year, cf_qtr,
factors, tail_f, tail_cdf (see engine2.METRICS); "+a/-b": scenarios in which
the total is significantly better / worse (2 standard errors); the worst
scenario. Groups: paid, incurred, seasonal, xcpaid, xcinc, and "Mack w/o
seasonal" = paid + incurred (30 scenarios).

Input: output/sim_<scenario>.npz of simulate2.py. Output: stdout.
Runtime: about a minute.
"""

import warnings

import engine2 as E
import numpy as np
import paths2
from report2 import MAIN, gmean, group_of, load

LABS = (
    "total",
    "origins",
    "young",
    "old",
    "cf_year",
    "cf_qtr",
    "factors",
    "tail_f",
    "tail_cdf",
)


def line(name, gs, labs=LABS):
    r = [s.ratio("total", name) for s in gs]
    b = sum(1 for a, se in r if a < 1 - 2 * se)
    w = sum(1 for a, se in r if a > 1 + 2 * se)
    vals = " ".join(f"{gmean([s.ratio(l, name)[0] for s in gs]):7.3f}" for l in labs)
    worst = max(a for a, _ in r)
    worst_o = max(s.ratio("origins", name)[0] for s in gs)
    return f"{name:28s} {vals}  +{b:2d}/-{w:2d}  worst tot {worst:8.3f} orig {worst_o:8.3f}"


def table(names, gs, title):
    print(f"\n{title} ({len(gs)} scenarios)")
    print(" " * 28 + " " + " ".join(f"{l[:7]:>7s}" for l in LABS) + "  sig b/w")
    for n in names:
        if n in gs[0].idx:
            print(line(n, gs))


def main() -> None:
    p = paths2.parser(__doc__)
    tables = ("all", "oracle", "rules", "cands", "lamb", "std")
    p.add_argument("table", nargs="?", default="all", choices=tables)
    args = p.parse_args()
    warnings.simplefilter("ignore")
    S = load(paths2.output_dir(args.smoke))
    G = {}
    for s in S:
        G.setdefault(group_of(s.sc), []).append(s)
    mack = [s for s in S if s.sc["dgp"] == "mack"]
    nonseason = [s for s in mack if s.sc["line"] != "seasonal"]
    if args.table in ("all", "oracle"):
        fams = sorted(
            {
                n.rsplit("|", 1)[0]
                for n in S[0].names
                if n.endswith("|reml") and not n.startswith("yr")
            }
        )
        for gname, gs in list(G.items()) + [("Mack w/o seasonal", nonseason)]:
            print(f"\nORACLE (split-half) by family, group {gname} ({len(gs)})")
            print(" " * 20 + " ".join(f"{l[:7]:>7s}" for l in LABS) + "   worst tot")
            for fam in fams:
                v = [gmean([min(s.oracle(l, fam)[0], 1e3) for s in gs]) for l in LABS]
                print(
                    f"{fam:20s}"
                    + " ".join(f"{x:7.3f}" for x in v)
                    + f"   {max(s.oracle('total', fam)[0] for s in gs):8.3f}"
                )
        print(
            f"\nORACLE (split-half) for the total by noise level, {MAIN}, Mack w/o seasonal"
        )
        for kappa in sorted({s.sc["kappa"] for s in nonseason}):
            gs = [s for s in nonseason if s.sc["kappa"] == kappa]
            v = gmean([s.oracle("total", MAIN)[0] for s in gs])
            print(f"kappa {kappa:<4} {v:7.3f}   ({len(gs)} scenarios)")
    if args.table in ("all", "rules"):
        for fam in (MAIN, "f|vol|o2|s0", "f|vol|loglag|s3"):
            names = [
                f"{fam}|{r}"
                for r in (
                    "reml",
                    "gcv",
                    "loo",
                    "cp_raw",
                    "cp_stab",
                    "linkcv",
                    "linkcv_n",
                    "diagcv",
                )
            ]
            names += [f"{fam}|edf{e}" for e in E.EDFS] + [
                f"{fam}|{g:.3g}" for g in E.GRID[4:17:2]
            ]
            for gname, gs in (
                ("Mack w/o seasonal", nonseason),
                ("seasonal", G.get("seasonal", [])),
                ("xcpaid", G.get("xcpaid", [])),
                ("xcinc", G.get("xcinc", [])),
            ):
                if gs:
                    table(names, gs, f"RULES and fixed values, {fam}, {gname}")
            print(
                "   picks: % no smoothing / % at max / median lamb (Mack w/o seasonal)"
            )
            for r in (
                "reml",
                "gcv",
                "loo",
                "cp_raw",
                "cp_stab",
                "linkcv",
                "linkcv_n",
                "diagcv",
            ):
                lam = np.concatenate(
                    [s.lamb[:, s.idx[f"{fam}|{r}"]] for s in nonseason]
                )
                lo = 1e-6 if r == "reml" else 1.01e-4
                print(
                    f"   {r:9s} {100 * np.mean(lam <= lo):5.1f} {100 * np.mean(lam >= 0.99e6 if r != 'reml' else lam >= 0.99e8):5.1f} {np.nanmedian(lam):10.3g}   q10 {np.nanquantile(lam, 0.1):9.3g} q90 {np.nanquantile(lam, 0.9):9.3g}"
                )
    if args.table in ("all", "cands"):
        names = [
            "scipy_reml|s0",
            "scipy_reml|s3",
            "scipy_reml|s7",
            "iso|s0",
            "iso|s3",
            "unimodal|s3",
            "convex|s3",
            "pool4|s3",
            "pool8|s3",
            "pool16|s3",
            "pool32|s3",
            "loclin8|s3",
            "loclin16|s3",
            "loclin32|s3",
            "loclin64|s3",
            "curve_exp|s3",
            "curve_invpower|s3",
            "f|vol|exp|s3|reml",
            "f|vol|rel|s3|reml",
            "logf|vol|o2|s3|reml",
            "f|vol|o3|s3|reml",
            "f|none|o2|s3|reml",
            "f|se_stab|o2|s3|reml",
            "f|se_true|o2|s3|reml",
            "f|se_true|o2|s0|reml",
            "f|vol|o2|s7|reml",
            "f|vol|loglag|s0|reml",
        ]
        for gname, gs in list(G.items()) + [("Mack w/o seasonal", nonseason)]:
            table(names, gs, f"CANDIDATES, {gname}")
    if args.table in ("all", "lamb"):
        print(
            "\nOracle lamb (all reps) per scenario: total / origins / factors, edf at these, yearly s1 / s0 lamb"
        )
        for s in mack:
            o = [s.oracle(l, MAIN) for l in ("total", "origins", "factors")]
            e = [np.interp(np.log10(x[2]), np.log10(E.GRID), s.edf[MAIN]) for x in o]
            yr = []
            for skip in (1, 0):
                g = np.array(
                    [s.ratio("total", f"yr|s{skip}|{x:.3g}")[0] for x in E.GRID]
                )
                yr.append((E.GRID[int(np.nanargmin(g))], np.nanmin(g)))
            ll = np.array(
                [
                    s.oracle("total", "f|vol|loglag|s3")[2],
                    s.oracle("origins", "f|vol|loglag|s3")[2],
                ]
            )
            print(
                f"{s.name:18s} n={s.n:3d}  lamb {o[0][2]:8.3g} {o[1][2]:8.3g} {o[2][2]:8.3g}  ratio {o[0][3]:.3f} {o[1][3]:.3f} {o[2][3]:.3f}  edf {e[0]:5.1f} {e[1]:5.1f} {e[2]:5.1f}"
                f"  yearly s1 {yr[0][0]:8.3g} ({yr[0][1]:.3f}) s0 {yr[1][0]:8.3g} ({yr[1][1]:.3f})  loglag lamb {ll[0]:8.3g} {ll[1]:8.3g}"
            )
    if args.table in ("all", "std"):
        for name in (
            "raw",
            f"{MAIN}|0.1",
            f"{MAIN}|1",
            f"{MAIN}|10",
            f"{MAIN}|100",
            f"{MAIN}|cp_stab",
            "iso|s3",
            "pool16|s3",
            "loclin32|s3",
        ):
            z = np.concatenate(
                [s.raw_res[:, s.idx[name], E.MI["z_real"]] for s in mack]
            )
            print(
                f"{name:24s} mean z^2 {np.nanmean(z**2):6.3f}  |z|<2: {100 * np.nanmean(np.abs(z) < 2):5.1f} %  |z|<1: {100 * np.nanmean(np.abs(z) < 1):5.1f} %"
            )


if __name__ == "__main__":
    main()
