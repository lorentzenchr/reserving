"""Full tables of the simulation of study 2 (T0-T8), and the scenario loader.

T0 scenarios and raw chain ladder, T1 oracle bound per family, T2 best fixed
lamb and universal defaults, T3 selection rules, T4-T7 alternatives, standard
errors and artefacts, T8 per scenario. The tables are wide; digest.py prints
narrow summaries of the same results.

All numbers are ratios of mean losses of a variant against raw chain ladder
on the same triangles, with the standard error of the paired ratio. The
oracle is the best fixed lamb of a scenario, chosen on the even and judged on
the odd replicates.

Input: output/sim_<scenario>.npz of simulate2.py.
Output: stdout (part E of the report). Runtime: about a minute.

``Sc``, ``load``, ``gmean`` and ``group_of`` are used by the other reports.
"""

from __future__ import annotations

from pathlib import Path

import engine2 as E
import numpy as np
import paths2
import polars as pl
from simulate2 import scenarios

pl.Config.set_tbl_rows(200).set_tbl_cols(40).set_tbl_width_chars(
    260
).set_fmt_str_lengths(40).set_float_precision(3)
pl.Config.set_tbl_hide_dataframe_shape(True).set_tbl_hide_column_data_types(True)

SIGNED = {"e_tot", "e_real", "e_cf1", "e_logcdf_tail"}
LOSS = {  # label -> metric
    "total": "e_tot",
    "origins": "msre_origin",
    "young": "msre_young",
    "old": "msre_old",
    "cf_year": "e_cf1",
    "cf_qtr": "mse_cfq",
    "factors": "mse_logf",
    "tail_f": "mse_logf_tail",
    "tail_cdf": "e_logcdf_tail",
    "real": "e_real",
}
MAIN = "f|vol|o2|s3"


class Sc:
    """Losses of all variants of one scenario, by replicate."""

    def __init__(self, sc: dict, folder: Path):
        z = np.load(folder / f"sim_{sc['name']}.npz")
        self.sc, self.name = sc, sc["name"]
        self.names = list(z["names"])
        self.idx = {n: i for i, n in enumerate(self.names)}
        res = z["res"]
        self.raw_res = res
        self.lamb = z["lamb"]
        self.n = int(z["n_factors"])
        self.reps = res.shape[0]
        self.share = float(z["reserve_share"].mean())
        self.edf = dict(zip(z["edf_names"], z["edf"]))
        self.loss = {}
        for lab, m in LOSS.items():
            x = res[:, :, E.MI[m]]
            self.loss[lab] = x**2 if m in SIGNED else x

    def l(self, lab: str, name: str) -> np.ndarray:
        if name not in self.idx:
            return np.full(self.reps, np.nan)
        return self.loss[lab][:, self.idx[name]]

    def ratio(
        self, lab: str, name: str, base: str = "raw", rows=None
    ) -> tuple[float, float]:
        """Ratio of mean losses with the standard error of the paired ratio."""
        a, b = self.l(lab, name), self.l(lab, base)
        if rows is not None:
            a, b = a[rows], b[rows]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 10:
            return np.nan, np.nan
        a, b = a[ok], b[ok]
        r = a.mean() / b.mean()
        se = np.std(a - r * b, ddof=1) / np.sqrt(len(a)) / b.mean()
        return float(r), float(se)

    def grid(self, lab: str, fam: str, rows=None) -> np.ndarray:
        return np.array(
            [self.ratio(lab, f"{fam}|{g:.3g}", rows=rows)[0] for g in E.GRID]
        )

    def oracle(self, lab: str, fam: str) -> tuple[float, float, float, float]:
        """Best fixed lamb: chosen on the even replicates, judged on the odd ones.

        Returns the ratio (odd half), its se, the lamb and the in-sample ratio
        over all replicates at the lamb that is best over all replicates.
        """
        even = np.arange(self.reps) % 2 == 0
        g = self.grid(lab, fam, rows=even)
        if not np.isfinite(g).any():
            return np.nan, np.nan, np.nan, np.nan
        k = int(np.nanargmin(g))
        r, se = self.ratio(lab, f"{fam}|{E.GRID[k]:.3g}", rows=~even)
        g_all = self.grid(lab, fam)
        return r, se, float(E.GRID[int(np.nanargmin(g_all))]), float(np.nanmin(g_all))


def gmean(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.exp(np.log(x).mean())) if len(x) else np.nan


def group_of(sc: dict) -> str:
    line = sc["line"]
    if line in ("short", "liab15", "liab30"):
        return "paid"
    if line in ("incdip", "inclate"):
        return "incurred"
    return line


def summarise(
    S: list[Sc],
    name: str,
    labs=("total", "origins", "young", "cf_qtr", "factors", "tail_f"),
) -> dict:
    out = {}
    for lab in labs:
        out[lab] = gmean([s.ratio(lab, name)[0] for s in S])
    r = [s.ratio("total", name) for s in S]
    out["tot_better"] = sum(1 for a, b in r if a < 1 - 2 * b)
    out["tot_worse"] = sum(1 for a, b in r if a > 1 + 2 * b)
    out["worst_total"] = np.nanmax([a for a, _ in r])
    out["worst_origins"] = np.nanmax([s.ratio("origins", name)[0] for s in S])
    return out


def load(folder: Path) -> list[Sc]:
    """The scenarios of simulate2.py that have results in the folder."""
    scs = [s for s in scenarios() if (folder / f"sim_{s['name']}.npz").exists()]
    if not scs:
        raise FileNotFoundError(f"No sim_*.npz in {folder}: run simulate2.py first.")
    return [Sc(sc, folder) for sc in scs]


# The losses of unstable variants are huge or inf, see engine2.evaluate.
@np.errstate(over="ignore")
def main() -> None:
    args = paths2.parser(__doc__).parse_args()
    S = load(paths2.output_dir(args.smoke))
    mack = [s for s in S if s.sc["dgp"] == "mack"]
    groups = {}
    for s in S:
        groups.setdefault(group_of(s.sc), []).append(s)
    nonseason = [s for s in mack if s.sc["line"] != "seasonal"]
    print(
        "All ratios are mean losses of a variant divided by those of raw chain ladder on the same"
    )
    print(
        "simulated triangles (< 1 = better than raw). Losses: total = squared error of the total"
    )
    print(
        "ultimate against its true conditional expectation; origins = mean squared relative error"
    )
    print(
        "of the ultimate per origin; young = same for the 3 youngest origins; cf_year = squared"
    )
    print(
        "error of the cash flow of the next 4 quarters; cf_qtr = same per quarter; factors = mean"
    )
    print(
        "squared error of log f over all lags; tail_f = same for lags with at most 3 links;"
    )
    print(
        "tail_cdf = squared error of the product of these factors; real = total against realised."
    )
    print(
        "Naming: scale|weights|penalty|sK|tuning, K = number of leading factors left as estimated"
    )
    print("(s3 = the in-year factors to lags 2-4 are not smoothed).")

    # ------------------------------------------------------------------ T0
    rows = []
    for s in S:
        raw_i = s.idx["raw"]
        e = s.raw_res[:, raw_i, E.MI["e_tot"]]
        rows.append(
            {
                "scenario": s.name,
                "reps": s.reps,
                "n_factors": s.n,
                "reserve_%": 100 * s.share,
                "raw rmse total %": 100 * np.sqrt(np.mean(e**2)),
                "raw bias %": 100 * e.mean(),
                "bias se": 100 * e.std(ddof=1) / np.sqrt(s.reps),
                "raw rmse vs realised %": 100
                * np.sqrt(np.mean(s.raw_res[:, raw_i, E.MI["e_real"]] ** 2)),
                "yearly/quarterly raw: total": s.ratio("total", "yr|raw")[0],
                "se ": s.ratio("total", "yr|raw")[1],
                "origins": s.ratio("origins", "yr|raw")[0],
                "young": s.ratio("young", "yr|raw")[0],
            }
        )
    print(
        "\n[T0] Scenarios, raw chain ladder on quarterly lags, and raw chain ladder on the yearly triangle"
    )
    print(pl.DataFrame(rows))

    # ------------------------------------------------------------------ T1
    labs = (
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
    rows = []
    for s in S:
        row = {"scenario": s.name}
        for lab in labs:
            r, se, lam, _ = s.oracle(lab, MAIN)
            row[lab] = r
            if lab in ("total", "origins"):
                row[f"se_{lab}"] = se
        rows.append(row)
    print(
        f"\n[T1] ORACLE bound of {MAIN}: best fixed lamb per scenario and loss, chosen on the even"
    )
    print(
        "     replicates and judged on the odd ones (so the bound is not flattered by the selection)"
    )
    print(pl.DataFrame(rows))
    rows = []
    for gname, gs in list(groups.items()) + [("all Mack", mack)]:
        row = {"group": gname, "n_scen": len(gs)}
        for lab in labs:
            row[lab] = gmean([s.oracle(lab, MAIN)[0] for s in gs])
        rows.append(row)
    print("[T1a] Geometric means of T1 by group")
    print(pl.DataFrame(rows))

    fams = sorted(
        {
            n.rsplit("|", 1)[0]
            for n in S[0].names
            if n.endswith("|reml") and not n.startswith("yr")
        }
    )
    rows = []
    for fam in fams:
        for gname, gs in (
            ("paid", groups.get("paid", [])),
            ("incurred", groups.get("incurred", [])),
            ("seasonal", groups.get("seasonal", [])),
            ("xcpaid", groups.get("xcpaid", [])),
            ("xcinc", groups.get("xcinc", [])),
        ):
            if not gs:
                continue
            row = {"family": fam, "group": gname}
            for lab in ("total", "origins", "young", "cf_qtr", "factors", "tail_f"):
                row[lab] = gmean([s.oracle(lab, fam)[0] for s in gs])
            row["worst total"] = np.nanmax([s.oracle("total", fam)[0] for s in gs])
            rows.append(row)
    print(
        "\n[T1b] ORACLE bound per family (best fixed lamb per scenario and loss, split-half), geometric mean by group"
    )
    print(pl.DataFrame(rows).sort("group", "family"))

    # ------------------------------------------------------------------ T2
    rows = []
    for s in mack:
        row = {"scenario": s.name, "n_f": s.n}
        for lab in ("total", "origins", "factors"):
            _, _, lam, rin = s.oracle(lab, MAIN)
            row[f"lamb*_{lab}"] = lam
            row[f"edf*_{lab}"] = float(
                np.interp(np.log10(lam), np.log10(E.GRID), s.edf[MAIN])
            )
            row[f"ratio_{lab}"] = rin
        for skip in (0, 1):
            g = np.array([s.ratio("total", f"yr|s{skip}|{x:.3g}")[0] for x in E.GRID])
            row[f"yearly s{skip}: lamb*"] = float(E.GRID[int(np.nanargmin(g))])
            row[f"yearly s{skip}: ratio to yr raw"] = float(
                np.nanmin(g) / s.ratio("total", "yr|raw")[0]
            )
        rows.append(row)
    print(
        f"\n[T2] Oracle-optimal lamb of {MAIN} per scenario (all replicates; ratio in-sample) and the"
    )
    print(
        "     effective degrees of freedom of the smoothed part at that lamb; for comparison the"
    )
    print(
        "     optimal lamb of WH on the yearly triangle of the same data (total ultimate)"
    )
    print(pl.DataFrame(rows))

    def universal(fam: str, lab: str, S_: list[Sc]):
        """Best universal default in several parametrisations."""
        out = []
        logg = np.log10(E.GRID)
        curves = [np.log(s.grid(lab, fam)) for s in S_]  # log ratio over the grid
        orac = [np.nanmin(c) for c in curves]

        def score(log_lams):
            vals = np.array([np.interp(ll, logg, c) for ll, c in zip(log_lams, curves)])
            return vals

        nn = np.array([s.n for s in S_], dtype=float)
        for p in (0, 1, 2, 3, 4):
            best = None
            for c0 in np.arange(-4, 6.01, 0.125):
                ll = np.clip(c0 + p * np.log10(nn / 60.0), -4, 6)
                v = score(ll)
                if best is None or v.mean() < best[1].mean():
                    best = (c0, v)
            c0, v = best
            out.append(
                {
                    "family": fam,
                    "loss": lab,
                    "default": f"lamb = {10**c0:.3g} * (n/60)^{p}",
                    "gmean vs raw": np.exp(v.mean()),
                    "gmean vs oracle": np.exp((v - orac).mean()),
                    "worst vs raw": np.exp(v.max()),
                    "worst scenario": S_[int(v.argmax())].name,
                    "n worse than raw by >2%": int((v > np.log(1.02)).sum()),
                }
            )
        for e in E.EDFS:
            v = np.log([s.ratio(lab, f"{fam}|edf{e}")[0] for s in S_])
            if not np.isfinite(v).all():
                continue
            out.append(
                {
                    "family": fam,
                    "loss": lab,
                    "default": f"edf = {e}",
                    "gmean vs raw": np.exp(v.mean()),
                    "gmean vs oracle": np.exp((v - orac).mean()),
                    "worst vs raw": np.exp(v.max()),
                    "worst scenario": S_[int(v.argmax())].name,
                    "n worse than raw by >2%": int((v > np.log(1.02)).sum()),
                }
            )
        return out

    rows = []
    for fam in (MAIN, "f|vol|o2|s0", "f|vol|loglag|s3"):
        for lab in ("total", "origins", "factors"):
            rows += universal(fam, lab, nonseason)
    print(
        "\n[T2b] Universal defaults (Mack scenarios without the seasonal stress case): for each"
    )
    print(
        "      parametrisation the constant that minimises the geometric mean ratio; oracle = best"
    )
    print("      fixed lamb per scenario (in-sample, all replicates)")
    print(pl.DataFrame(rows))
    rows = []
    for fam in (MAIN,):
        for lab in ("total", "origins"):
            rows += universal(fam, lab, S)
    print(
        "[T2c] As T2b for all scenarios including the seasonal case and the non-Mack processes"
    )
    print(pl.DataFrame(rows))

    # ------------------------------------------------------------------ T3
    rules = ("reml", "gcv", "loo", "cp_raw", "cp_stab", "linkcv", "linkcv_n", "diagcv")
    rows = []
    for fam in (MAIN, "f|vol|o2|s0", "f|vol|loglag|s3"):
        for gname, gs in (
            ("Mack w/o seasonal", nonseason),
            ("seasonal", groups.get("seasonal", [])),
            ("non-Mack", [s for s in S if s.sc["dgp"] == "xc"]),
        ):
            if not gs:
                continue
            for rule in rules:
                name = f"{fam}|{rule}"
                row = {"family": fam, "group": gname, "rule": rule}
                row.update(summarise(gs, name))
                row["total vs oracle"] = gmean(
                    [s.ratio("total", name)[0] / s.oracle("total", fam)[3] for s in gs]
                )
                row["origins vs oracle"] = gmean(
                    [
                        s.ratio("origins", name)[0] / s.oracle("origins", fam)[3]
                        for s in gs
                    ]
                )
                lam = np.concatenate([s.lamb[:, s.idx[name]] for s in gs])
                lo = 1e-6 if rule == "reml" else 1.01e-4
                row["% no smoothing"] = 100 * np.mean(lam <= lo)
                row["% at maximum"] = 100 * np.mean(lam >= 0.99e6)
                row["median lamb"] = float(np.nanmedian(lam))
                rows.append(row)
    print(
        "\n[T3] Selection rules. reml = REML at factor level (own implementation on a grid, agrees with"
    )
    print(
        "     scipy), gcv / loo = at factor level, cp = unbiased risk estimate with Mack's se (raw or with"
    )
    print(
        "     sigma^2 smoothed log-linearly), linkcv = 5-fold over origins at link level (linkcv_n: loss"
    )
    print(
        "     divided by sigma^2 of the lag), diagcv = 3 splits of 4 diagonals, gamma deviance."
    )
    print("     'vs oracle' = against the best fixed lamb per scenario (in-sample).")
    print(pl.DataFrame(rows))
    rows = []
    for name in ("scipy_reml|s0", "scipy_reml|s3", "scipy_reml|s7"):
        for gname, gs in (
            ("Mack w/o seasonal", nonseason),
            ("seasonal", groups.get("seasonal", [])),
            ("non-Mack", [s for s in S if s.sc["dgp"] == "xc"]),
        ):
            if not gs:
                continue
            row = {"variant": name, "group": gname}
            row.update(summarise(gs, name))
            lam = np.concatenate([s.lamb[:, s.idx[name]] for s in gs])
            row["% lamb < 1e-3"] = 100 * np.mean(lam < 1e-3)
            row["% lamb nan"] = 100 * np.mean(np.isnan(lam))
            row["median lamb"] = float(np.nanmedian(lam))
            rows.append(row)
    print(
        "[T3b] What the package does today: WH on f, volume weights, REML of scipy (s0 = default)"
    )
    print(pl.DataFrame(rows))

    # ------------------------------------------------------------------ T4
    cands = [
        "scipy_reml|s0",
        f"{MAIN}|reml",
        f"{MAIN}|cp_stab",
        f"{MAIN}|linkcv",
        f"{MAIN}|diagcv",
        f"{MAIN}|0.1",
        f"{MAIN}|1",
        f"{MAIN}|10",
        f"{MAIN}|edf8",
        f"{MAIN}|edf16",
        "f|vol|loglag|s3|cp_stab",
        "f|vol|loglag|s3|linkcv",
        "f|vol|loglag|s3|reml",
        "f|vol|exp|s3|reml",
        "f|vol|rel|s3|reml",
        "logf|vol|o2|s3|reml",
        "f|vol|o3|s3|reml",
        "f|none|o2|s3|reml",
        "f|se_raw|o2|s3|reml",
        "f|se_stab|o2|s3|reml",
        "f|se_true|o2|s3|reml",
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
    ]
    for gname, gs in groups.items():
        rows = []
        for name in cands:
            row = {"variant": name}
            row.update(summarise(gs, name))
            raw_bias = np.mean(
                [s.raw_res[:, s.idx["raw"], E.MI["e_tot"]].mean() for s in gs]
            )
            row["bias-raw %"] = 100 * (
                np.mean([s.raw_res[:, s.idx[name], E.MI["e_tot"]].mean() for s in gs])
                - raw_bias
            )
            for lab, m in (("sign errors", "n_signerr"), ("turns", "n_turns")):
                row[lab] = float(
                    np.mean(
                        [np.nanmean(s.raw_res[:, s.idx[name], E.MI[m]]) for s in gs]
                    )
                )
            row["|imbalance| %"] = 100 * float(
                np.mean(
                    [
                        np.nanmean(np.abs(s.raw_res[:, s.idx[name], E.MI["balance"]]))
                        for s in gs
                    ]
                )
            )
            rows.append(row)
        rawrow = {"variant": "raw"}
        for lab, m in (("sign errors", "n_signerr"), ("turns", "n_turns")):
            rawrow[lab] = float(
                np.mean([np.nanmean(s.raw_res[:, s.idx["raw"], E.MI[m]]) for s in gs])
            )
        print(
            f"\n[T4] Candidates, group '{gname}' ({len(gs)} scenarios): geometric mean ratios, number of scenarios"
        )
        print(
            "     with the total significantly better / worse (2 se), worst scenario, bias of the total"
        )
        print(
            "     relative to raw, wrong sign of f - 1 and turning points of f (lags from 5 on),"
        )
        print(
            f"     imbalance of sum(volume * f). Raw: sign errors {rawrow['sign errors']:.1f}, turns {rawrow['turns']:.1f}"
        )
        print(pl.DataFrame(rows))

    # ------------------------------------------------------------------ T6
    rows = []
    for fam in (
        "f|vol|o2|s0",
        "f|vol|o2|s3",
        "f|se_raw|o2|s0",
        "f|se_raw|o2|s3",
        "f|se_stab|o2|s3",
        "f|se_true|o2|s0",
        "f|se_true|o2|s3",
        "f|none|o2|s3",
    ):
        row = {"family": fam}
        for lab in ("total", "origins", "factors"):
            row[f"oracle {lab}"] = gmean([s.oracle(lab, fam)[0] for s in nonseason])
            row[f"reml {lab}"] = gmean(
                [s.ratio(lab, f"{fam}|reml")[0] for s in nonseason]
            )
        row["reml worst total"] = np.nanmax(
            [s.ratio("total", f"{fam}|reml")[0] for s in nonseason]
        )
        row["reml median lamb"] = float(
            np.nanmedian(
                np.concatenate([s.lamb[:, s.idx[f"{fam}|reml"]] for s in nonseason])
            )
        )
        rows.append(row)
    print(
        "\n[T6] Why were 1/se^2 weights bad? Weights volume, 1/se^2 with Mack's sigma (se_raw), with sigma^2"
    )
    print(
        "     smoothed log-linearly (se_stab), with the true sigma (se_true); Mack scenarios w/o seasonal"
    )
    print(pl.DataFrame(rows))

    # ------------------------------------------------------------------ T7
    rows = []
    for name in (
        "raw",
        "yr|raw",
        f"{MAIN}|0.1",
        f"{MAIN}|1",
        f"{MAIN}|10",
        f"{MAIN}|100",
        f"{MAIN}|cp_stab",
        "iso|s3",
        "pool16|s3",
        "loclin32|s3",
    ):
        row = {"variant": name}
        for gname, gs in (
            ("Mack", mack),
            ("non-Mack", [s for s in S if s.sc["dgp"] == "xc"]),
        ):
            z = np.concatenate([s.raw_res[:, s.idx[name], E.MI["z_real"]] for s in gs])
            row[f"{gname}: mean z^2"] = float(np.nanmean(z**2))
            row[f"{gname}: cover |z|<2 %"] = 100 * float(np.nanmean(np.abs(z) < 2))
            row[f"{gname}: cover |z|<1 %"] = 100 * float(np.nanmean(np.abs(z) < 1))
        rows.append(row)
    print(
        "\n[T7] Standard error of the total if the factors are smoothed but sigma and se stay raw (as the"
    )
    print(
        "     package does): z = (realised total - prediction) / Mack std. Normal: 95.4 % and 68.3 %."
    )
    print(pl.DataFrame(rows))

    # ------------------------------------------------------------------ T8 per scenario for chosen variants
    sel = [
        "scipy_reml|s0",
        f"{MAIN}|reml",
        f"{MAIN}|cp_stab",
        f"{MAIN}|linkcv",
        f"{MAIN}|diagcv",
        "f|vol|loglag|s3|cp_stab",
        "pool16|s3",
        "loclin32|s3",
        "iso|s3",
        "unimodal|s3",
    ]
    for lab in ("total", "origins", "cf_qtr", "factors"):
        rows = []
        for s in S:
            row = {"scenario": s.name}
            for name in sel:
                r, se = s.ratio(lab, name)
                row[name] = f"{r:.3f} ({se:.3f})"
            rows.append(row)
        print(f"\n[T8] Per scenario, loss '{lab}': ratio against raw (standard error)")
        print(pl.DataFrame(rows))


if __name__ == "__main__":
    main()
