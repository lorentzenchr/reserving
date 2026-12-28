"""Yearly lags: the scenarios of study 1 with the variants of study 2.

Study 1's 29 scenarios with the same generator and seeds, so the first
replicates are those of study 1 (report_yearly.py checks this against the
results of study 1 if they exist). All variants are Whittaker-Henderson on f
with volume weights and K leading factors left as estimated (s0 = all lags,
s1 = start after two origin periods, s2): REML of scipy, fixed lamb 0.03, 0.1,
0.3 and 1, REML capped at a value, cross-validation over origins (5 folds and
leave-one-out), leave-one-out and GCV at the level of the factors, Cp; the
log-lag penalty; pooling by links.

Input: none (generator of ../study1/simulate.py, seed SeedSequence([20261228, i])).
Output: output/yr1_<scenario>.npz with, per replicate and variant, the
relative error of the total, the mean squared relative error per origin, the
mean squared error of log f, and the chosen lamb. Read by report_yearly.py.
Runtime: about 3 minutes with 7 processes (500 replicates, 300 for J = 40);
--smoke: 20 replicates (8 for J = 40), seconds.
"""

from __future__ import annotations

import paths2

paths2.single_thread()

import time
import warnings
from multiprocessing import Pool

import engine2 as E
import numpy as np

FIXED = (0.03, 0.1, 0.3, 1.0)
CAPS = (0.1, 0.3, 1.0)


def variants(tri, raw):
    out = [("raw", raw["f"], np.nan)]

    def add(name, F, lamb=np.nan):
        out.append((name, F, lamb))

    for skip in (0, 1, 2):
        F, lam = E.reml_scipy(raw, skip)
        add(f"o2|s{skip}|reml", F, lam)
        fam = E.Family(raw, {"skip": skip})
        for g in FIXED:
            add(f"o2|s{skip}|{g:g}", fam.at([g])[0], g)
        for cap in CAPS:  # REML, but never more than cap
            lam_c = min(lam, cap) if np.isfinite(lam) else cap
            add(f"o2|s{skip}|reml<={cap:g}", fam.at([lam_c])[0], lam_c)
        lam = fam.lin.reml()
        add(f"o2|s{skip}|reml_own", fam.at([lam])[0], lam)
        stab = E.stabilised_sigma2(raw, skip)
        lk, lkn = E.link_cv(tri, {"skip": skip}, None, norm_sigma2=stab)
        lko, _ = E.link_cv(tri, {"skip": skip}, None, n_folds=tri.shape[0])
        chosen = {
            "linkcv": lk,
            "linkcv_n": lkn,
            "linkcv_loo": lko,
            "loo": fam.lin.loo(),
            "gcv": fam.lin.gcv(),
            "cp_stab": fam.lin.cp((stab / raw["volume"])[fam.part]),
        }
        for r, lam in chosen.items():
            add(
                f"o2|s{skip}|{r}",
                fam.at([lam])[0] if np.isfinite(lam) else raw["f"],
                lam,
            )
    for skip in (1, 2):
        spec = {"skip": skip, "pen": "loglag"}
        fam = E.Family(raw, spec)
        lam = fam.lin.reml()
        add(f"loglag|s{skip}|reml", fam.at([lam])[0], lam)
        lk, _ = E.link_cv(tri, spec, None)
        add(
            f"loglag|s{skip}|linkcv",
            fam.at([lk])[0] if np.isfinite(lk) else raw["f"],
            lk,
        )
    for m in (4, 8):
        add(f"pool{m}|s1", E.smooth_pool(raw, 1, m))
    return out


def run(args) -> str:
    """One scenario: args = (number, scenario, replicates, output folder)."""
    idx, sc, reps, out = args
    warnings.simplefilter("ignore")
    m = paths2.study1("simulate")
    J, f_true = sc["J"], m.true_factors(sc["pattern"], sc["J"])
    rng = np.random.default_rng(np.random.SeedSequence([20261228, idx]))
    mask = np.add.outer(np.arange(J), np.arange(J)) <= J - 1
    li = J - 1 - np.arange(J)
    cdf_true = np.concatenate([np.cumprod(f_true[::-1])[::-1], [1.0]])
    res, lambs, names = [], [], None
    for _ in range(reps):
        full, _n = m.simulate_valid(rng, f_true, sc["kappa"], J)
        tri = np.where(mask, full, np.nan)
        latest = full[np.arange(J), li]
        u_true = latest * cdf_true[li]
        vs = variants(tri, E.raw_factors(tri))
        names = [v[0] for v in vs]
        rows = []
        for _name, F, _lam in vs:
            cdf = np.concatenate([np.cumprod(F[::-1])[::-1], [1.0]])
            u = latest * cdf[li]
            rows.append(
                [
                    (u.sum() - u_true.sum()) / u_true.sum(),
                    np.mean((u / u_true - 1) ** 2),
                    np.mean((np.log(F) - np.log(f_true)) ** 2),
                ]
            )
        res.append(rows)
        lambs.append([v[2] for v in vs])
    np.savez_compressed(
        out / f"yr1_{sc['name']}.npz",
        res=np.array(res),
        lamb=np.array(lambs),
        names=np.array(names),
    )
    return sc["name"]


def main() -> None:
    args = paths2.parser(__doc__, jobs=True).parse_args()
    out = paths2.output_dir(args.smoke)
    reps = (20, 8) if args.smoke else (500, 300)
    scs = paths2.study1("simulate").scenarios()
    work = [(i, s, reps[s["J"] == 40], out) for i, s in enumerate(scs)]
    work.sort(key=lambda a: -(a[1]["J"] ** 1.5) * a[2])
    t = time.perf_counter()
    with Pool(args.jobs) as pool:
        for name in pool.imap_unordered(run, work):
            print(f"{time.perf_counter() - t:7.1f}s {name}", flush=True)


if __name__ == "__main__":
    main()
