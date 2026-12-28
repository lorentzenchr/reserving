"""Simulation of study 2: yearly origin periods with quarterly lags.

41 scenarios with the valuation at the end of a year (see ``scenarios``):

- 30 from Mack's model with the patterns of ``patterns.py``: paid short tail,
  paid liability with 15 and with 30 years of development, incurred with a dip
  below 1 and with late factors below 1; 10 to 30 origin years (39 to 119
  factors); noise kappa = 0.1, 0.3, 0.6;
- 3 "seasonal" stress scenarios with a pattern within the year;
- 8 not from Mack's model: cross-classified with calendar effects, paid and
  incurred.

For every replicate, about 440 variants are evaluated (``replicate``):
Whittaker-Henderson families x 21 fixed values of lamb and REML, the selection
rules (GCV, leave-one-out, Cp, cross-validation over origins and on diagonals,
fixed degrees of freedom) for three families, what the package did at the time
of the study (``scipy_reml|s0``), shape constraints, pooling, curves, and the
same triangle with yearly lags. Names: scale|weights|penalty|sK|tuning with K
leading factors left as estimated.

Input: none. The seed of scenario number i is SeedSequence([20261229, i]).
Output: output/sim_<scenario>.npz with the metrics of ``engine2.METRICS`` per
replicate and variant, and the chosen lamb.
Runtime: 10 to 20 minutes with 7 processes (1000 replicates; 500 for 30
origin years, 600 for the scenarios not from Mack's model); --smoke: 20
replicates, about a minute. Names of scenarios as arguments restrict the run.
"""

from __future__ import annotations

import paths2

paths2.single_thread()

import time
from collections.abc import Iterator
from multiprocessing import Pool

import engine2 as E
import numpy as np
import patterns as Pt

SEED = 20261229
SMOKE_REPS = 20
PER = 4

FAMS = [
    {"skip": 0},
    {"skip": 3},
    {"skip": 7},
    {"skip": 3, "w": "none"},
    {"skip": 0, "w": "se_raw"},
    {"skip": 3, "w": "se_raw"},
    {"skip": 3, "w": "se_stab"},
    {"skip": 0, "w": "se_true"},
    {"skip": 3, "w": "se_true"},
    {"skip": 3, "scale": "logf"},
    {"skip": 3, "pen": "o3"},
    {"skip": 0, "pen": "loglag"},
    {"skip": 3, "pen": "loglag"},
    {"skip": 3, "pen": "exp"},
    {"skip": 3, "pen": "rel"},
]
RULE_FAMS = ("f|vol|o2|s3", "f|vol|o2|s0", "f|vol|loglag|s3")
STD_FAMS = ("f|vol|o2|s3",)
YEAR_SKIPS = (0, 1)


def replicate(tri, c, extra, per=PER, yearly=True):
    """All variants for one triangle: names, metrics, chosen lamb, edf."""
    raw = c["raw"]
    names, Fs, lambs, std_rows = ["raw"], [raw["f"]], [np.nan], [0]
    edf_info = {}

    def add(name, F, lamb=np.nan, std=False):
        if std:
            std_rows.append(len(names))
        names.append(name)
        Fs.append(F)
        lambs.append(lamb)

    stab = E.stabilised_sigma2(raw, 3)
    for spec in FAMS:
        nm = E.name_of(spec)
        fam = E.Family(raw, spec, extra)
        nanF = np.full_like(raw["f"], np.nan)
        if fam.ok:
            XS = fam.full(fam.lin.fit(E.SEL)) if nm in RULE_FAMS else None
            G = XS[::2] if XS is not None else fam.at(E.GRID)
        for g, lamb in enumerate(E.GRID):
            add(f"{nm}|{lamb:.3g}", G[g] if fam.ok else nanF, lamb, std=nm in STD_FAMS)
        lam = fam.lin.reml() if fam.ok else np.nan
        add(f"{nm}|reml", fam.at([lam])[0] if fam.ok else nanF, lam)
        if nm in RULE_FAMS:
            if not fam.ok:
                for r in (
                    "gcv",
                    "loo",
                    "cp_raw",
                    "cp_stab",
                    "linkcv",
                    "linkcv_n",
                    "diagcv",
                ):
                    add(f"{nm}|{r}", nanF)
                for e in E.EDFS:
                    add(f"{nm}|edf{e}", nanF)
                continue
            lin = fam.lin
            edf_info[nm] = lin.edf(E.GRID)
            v_raw = np.where(np.isfinite(raw["se2"]), raw["se2"], 0.0)[fam.part]
            v_stab = (stab / raw["volume"])[fam.part]
            lk, lkn = E.link_cv(tri, spec, extra, norm_sigma2=stab)
            chosen = {
                "gcv": lin.gcv(),
                "loo": lin.loo(),
                "cp_raw": lin.cp(v_raw),
                "cp_stab": lin.cp(v_stab),
                "linkcv": lk,
                "linkcv_n": lkn,
                "diagcv": E.diag_cv(tri, spec, extra, per),
            }
            for r, lam in chosen.items():
                add(
                    f"{nm}|{r}",
                    fam.at([lam])[0] if np.isfinite(lam) else nanF,
                    lam,
                    std=(r == "cp_stab"),
                )
            for e in E.EDFS:
                lam = lin.lamb_for_edf(float(e))
                add(
                    f"{nm}|edf{e}",
                    fam.at([lam])[0] if np.isfinite(lam) else raw["f"],
                    lam,
                )
    for skip in (0, 3, 7):
        F, lam = E.reml_scipy(raw, skip)
        add(f"scipy_reml|s{skip}", F, lam)
    add("iso|s0", E.smooth_isotonic(raw, 0))
    add("iso|s3", E.smooth_isotonic(raw, 3), std=True)
    add("unimodal|s3", E.smooth_unimodal(raw, 3), std=True)
    add("convex|s3", E.smooth_convex(raw, 3))
    for m in (4, 8, 16, 32):
        add(f"pool{m}|s3", E.smooth_pool(raw, 3, m), std=(m == 16))
    for m in (8, 16, 32, 64):
        add(f"loclin{m}|s3", E.smooth_pool(raw, 3, m, local_linear=True), std=(m == 32))
    add("curve_exp|s3", E.smooth_curve(raw, 3, "exp"))
    add("curve_invpower|s3", E.smooth_curve(raw, 3, "power"))
    F = np.array(Fs)
    met = E.evaluate(F, c)
    met[std_rows] = E.evaluate(F[std_rows], c, with_std=True)
    lambs = np.array(lambs)
    if yearly:
        tri_y = tri[:, per - 1 :: per]
        raw_y = E.raw_factors(tri_y)
        lt = c["logf_true"]
        logf_y = np.array(
            [
                lt[per * k + per - 1 : per * k + 2 * per - 1].sum()
                for k in range(tri_y.shape[1] - 1)
            ]
        )
        cy = E.context(
            tri_y,
            c["u_real"],
            c["u_true"],
            logf_y,
            np.array([c["cf_q_true"].sum()]),
            raw_y,
            1,
        )
        ny, Fy, ly = ["yr|raw"], [raw_y["f"]], [np.nan]
        for skip in YEAR_SKIPS:
            fam = E.Family(raw_y, {"skip": skip})
            for g, lamb in enumerate(E.GRID):
                ny.append(f"yr|s{skip}|{lamb:.3g}")
                Fy.append(
                    fam.at([lamb])[0] if fam.ok else np.full_like(raw_y["f"], np.nan)
                )
                ly.append(lamb)
            Fs_, lam = E.reml_scipy(raw_y, skip)
            ny.append(f"yr|s{skip}|scipy_reml")
            Fy.append(Fs_)
            ly.append(lam)
        my = E.evaluate(np.array(Fy), cy, with_std=True)
        my[:, 6:14] = np.nan
        names += ny
        met = np.vstack([met, my])
        lambs = np.concatenate([lambs, ly])
    return names, met, lambs, edf_info


def scenarios() -> list[dict]:
    out = []
    plan = [
        ("short", 10),
        ("short", 15),
        ("liab15", 15),
        ("liab15", 20),
        ("liab30", 20),
        ("liab30", 30),
        ("incdip", 15),
        ("incdip", 20),
        ("inclate", 15),
        ("inclate", 20),
        ("seasonal", 15),
    ]
    for line, n_years in plan:
        for kappa in (0.1, 0.3, 0.6):
            out.append(
                {
                    "dgp": "mack",
                    "line": line,
                    "I": n_years,
                    "kappa": kappa,
                    "reps": 500 if n_years == 30 else 1000,
                    "name": f"{line}_I{n_years}_k{kappa}",
                }
            )
    for kind in ("paid", "inc"):
        for n_years in (15, 20):
            for noise in (0.3, 1.0):
                out.append(
                    {
                        "dgp": "xc",
                        "line": f"xc{kind}",
                        "kind": kind,
                        "I": n_years,
                        "kappa": noise,
                        "reps": 600,
                        "name": f"xc{kind}_I{n_years}_k{noise}",
                    }
                )
    return out


def draws(idx: int, sc: dict) -> Iterator[tuple]:
    """Triangles of a scenario with what the evaluation needs.

    Yields (tri, context, extra, share): the triangle, ``engine2.context``,
    the true sigma^2 for the families that use it, and the reserve share of
    the ultimate. ext.py draws the same triangles from the same seed.
    """
    n_years = sc["I"]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, idx]))
    if sc["dgp"] == "mack":
        par = Pt.mack_params(sc["line"], n_years, sc["kappa"])
        f_true = par["f"]
        Lt = np.concatenate([[0.0], np.cumsum(np.log(f_true))])
        extra = {"sigma2_true": par["sigma2"]}
    else:
        par = Pt.xc_params(sc["kind"], n_years, sc["kappa"])
    for _ in range(sc["reps"]):
        if sc["dgp"] == "mack":
            full = Pt.simulate_mack(rng, par, n_years)
            tri = Pt.observed(full)
            li = E.latest_index(tri)
            latest = tri[np.arange(n_years), li]
            u_true = latest * np.exp(Lt[-1] - Lt[li])
            cf = np.zeros(PER)
            for h in range(1, PER + 1):
                a = np.minimum(li + h - 1, len(Lt) - 1)
                b = np.minimum(li + h, len(Lt) - 1)
                cf[h - 1] = np.sum(
                    latest * (np.exp(Lt[b] - Lt[li]) - np.exp(Lt[a] - Lt[li]))
                )
            logf_true, full_last = np.log(f_true), full[:, -1]
            raw = E.raw_factors(tri)
            ex = extra
        else:
            sim = Pt.simulate_xc(rng, par)
            tri, u_true, full_last = sim["tri"], sim["u_true"], sim["full_last"]
            cf = sim["cf_q_true"]
            if cf is None:
                cf = np.full(PER, np.nan)
            m_exp = sim["full_exp"].sum(axis=0)
            logf_true = np.log(m_exp[1:] / m_exp[:-1])
            raw = E.raw_factors(tri)
            ex = {"sigma2_true": E.stabilised_sigma2(raw, 3)}  # no true sigma here
            li = E.latest_index(tri)
            latest = tri[np.arange(n_years), li]
        c = E.context(tri, full_last, u_true, logf_true, cf, raw, PER)
        yield tri, c, ex, (u_true.sum() - latest.sum()) / u_true.sum()


def run(args) -> str:
    """One scenario: args = (number of the scenario, scenario, output folder)."""
    idx, sc, out = args
    t0 = time.perf_counter()
    names, res, lam_all, edfs = None, None, None, {}
    share = np.empty(sc["reps"])
    for r, (tri, c, ex, sh) in enumerate(draws(idx, sc)):
        share[r] = sh
        nm, met, lambs, edf_info = replicate(tri, c, ex)
        if names is None:
            names = nm
            res = np.full((sc["reps"], len(nm), len(E.METRICS)), np.nan)
            lam_all = np.full((sc["reps"], len(nm)), np.nan)
            edfs = {k: np.zeros(len(E.GRID)) for k in edf_info}
        res[r], lam_all[r] = met, lambs
        for k, v in edf_info.items():
            edfs[k] += v / sc["reps"]
    np.savez_compressed(
        out / f"sim_{sc['name']}.npz",
        res=res,
        lamb=lam_all,
        names=np.array(names),
        metrics=np.array(E.METRICS),
        reserve_share=share,
        edf_names=np.array(list(edfs)),
        edf=np.array([edfs[k] for k in edfs]),
        n_factors=tri.shape[1] - 1,
    )
    return f"{sc['name']} {time.perf_counter() - t0:.0f}s"


def jobs(scs: list[dict], out, only=()) -> list[tuple]:
    """Scenarios with their number, the slowest first (balanced pool)."""
    order = [(i, s) for i, s in enumerate(scs) if not only or s["name"] in only]
    order.sort(key=lambda a: -(a[1]["I"] ** 2.5) * a[1]["reps"])
    return [(i, s, out) for i, s in order]


def run_pool(fn, work: list[tuple], n_jobs: int) -> None:
    t = time.perf_counter()
    with Pool(n_jobs) as pool:
        for msg in pool.imap_unordered(fn, work):
            print(f"{time.perf_counter() - t:7.1f}s {msg}", flush=True)


def main() -> None:
    p = paths2.parser(__doc__, jobs=True)
    p.add_argument("scenario", nargs="*", help="names of scenarios (default: all)")
    args = p.parse_args()
    scs = scenarios()
    if args.smoke:
        scs = [dict(s, reps=SMOKE_REPS) for s in scs]
    work = jobs(scs, paths2.output_dir(args.smoke), only=args.scenario)
    run_pool(run, work, args.jobs)


if __name__ == "__main__":
    main()
