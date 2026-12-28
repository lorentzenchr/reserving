"""Headline numbers of study 2 again, with the package instead of the engine.

For one scenario of simulate2.py, the first N triangles are drawn again from
the seed of the study and fitted with ``reserving.ChainLadder``. Printed are
the ratios of the mean squared error against raw chain ladder for the total
and per origin, and the same from the stored results of the engine. They
should agree to all printed digits. Also checked: with the valuation at the
end of a year, raw chain ladder on the yearly lags of the same triangle gives
the same ultimates.

All smoothers state lamb and start_dev, because the defaults of the package
have changed since the study. "all lags, REML" was the default then.

Recorded (300 triangles each, part A of the report): liab15_I15_k0.3,
incdip_I20_k0.6 and liab30_I20_k0.1, e.g. for the last one "all lags, REML"
1.56 for the total and 4.23 per origin, "start_dev=9, REML" 1.00 and 0.99.

Input: output/sim_<scenario>.npz of simulate2.py for the comparison (skipped
if it is missing). Output: stdout.
Runtime: about a minute per scenario; --smoke: 20 triangles.
"""

import warnings

import numpy as np
import paths2
import patterns as Pt
import polars as pl
from simulate2 import SEED, SMOKE_REPS, scenarios

import reserving as rs


def models() -> dict:
    def wh(**kwargs):
        return rs.ChainLadder(origin_length=4, smoother=rs.WhittakerHenderson(**kwargs))

    return {
        "raw": rs.ChainLadder(origin_length=4),
        "start_dev=5, lamb=1": wh(lamb=1.0, start_dev=5),
        "all lags, REML": wh(lamb="reml", start_dev=None),
        "start_dev=5, REML": wh(lamb="reml", start_dev=5),
        "start_dev=9, lamb=1": wh(lamb=1.0, start_dev=9),
        "start_dev=9, REML": wh(lamb="reml", start_dev=9),
        "start_dev=9, lamb=0.03": wh(lamb=0.03, start_dev=9),
        "yearly raw": rs.ChainLadder(),
    }


# The same variants in the results of simulate2.py.
ENGINE = {
    "start_dev=5, lamb=1": "f|vol|o2|s3|1",
    "all lags, REML": "scipy_reml|s0",
    "start_dev=5, REML": "scipy_reml|s3",
    "start_dev=9, lamb=1": "f|vol|o2|s7|1",
    "start_dev=9, REML": "scipy_reml|s7",
    "start_dev=9, lamb=0.03": "f|vol|o2|s7|0.0316",
    "yearly raw": "yr|raw",
}


def main() -> None:
    p = paths2.parser(__doc__)
    p.add_argument("scenario", nargs="?", default="liab15_I15_k0.3")
    p.add_argument("-n", type=int, default=300, help="number of triangles")
    args = p.parse_args()
    n = SMOKE_REPS if args.smoke else args.n
    idx, sc = next(
        (i, s) for i, s in enumerate(scenarios()) if s["name"] == args.scenario
    )
    if sc["dgp"] != "mack":
        raise SystemExit("Only for the scenarios from Mack's model.")
    n_years = sc["I"]
    par = Pt.mack_params(sc["line"], n_years, sc["kappa"])
    rng = np.random.default_rng(np.random.SeedSequence([SEED, idx]))
    cdf = np.concatenate([np.cumprod(par["f"][::-1])[::-1], [1.0]])
    li = 4 * (n_years - np.arange(n_years)) - 1
    fits = models()
    err = {k: [] for k in fits}
    err_o = {k: [] for k in fits}
    max_diff_yearly = 0.0
    for _ in range(n):
        tri = Pt.observed(Pt.simulate_mack(rng, par, n_years))
        i, j = np.nonzero(np.isfinite(tri))
        X = pl.DataFrame(
            {"origin": i.astype(np.int64), "dev": (j + 1).astype(np.int64)}
        )
        y = pl.Series(tri[i, j])
        u_o = tri[np.arange(n_years), li] * cdf[li]
        ult = {}
        for k, m in fits.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if k == "yearly raw":
                    keep = X["dev"] % 4 == 0
                    Xy = X.filter(keep).with_columns(dev=pl.col("dev") // 4)
                    m.fit(Xy, y.filter(keep))
                else:
                    m.fit(X, y)
            u = m.predict_ultimate()["ultimate"].to_numpy()
            ult[k] = u
            err[k].append((u.sum() - u_o.sum()) / u_o.sum())
            err_o[k].append(np.mean((u / u_o - 1) ** 2))
        diff = np.abs(ult["yearly raw"] / ult["raw"] - 1).max()
        max_diff_yearly = max(max_diff_yearly, diff)

    path = paths2.output_dir(args.smoke) / f"sim_{args.scenario}.npz"
    engine = None
    if path.exists() and np.load(path)["res"].shape[0] >= n:
        z = np.load(path)
        names, metrics = list(z["names"]), list(z["metrics"])
        tot = z["res"][:n, :, metrics.index("e_tot")] ** 2
        org = z["res"][:n, :, metrics.index("msre_origin")]
        engine = {
            k: (
                tot[:, names.index(v)].mean() / tot[:, 0].mean(),
                org[:, names.index(v)].mean() / org[:, 0].mean(),
            )
            for k, v in ENGINE.items()
        }
    e = {k: np.array(v) for k, v in err.items()}
    b = e["raw"] ** 2
    print(f"{args.scenario}, first {n} triangles, reserving {rs.__version__}")
    print(f"  raw rmse of the total ultimate: {100 * np.sqrt(b.mean()):.3f} %")
    print(
        "  MSE ratios against raw: total (se), per origin [engine: total, per origin]"
    )
    for k in fits:
        if k == "raw":
            continue
        a = e[k] ** 2
        ratio = a.mean() / b.mean()
        se = np.std(a - ratio * b, ddof=1) / np.sqrt(n) / b.mean()
        o = np.mean(err_o[k]) / np.mean(err_o["raw"])
        line = f"  {k:24s} {ratio:.4f} ({se:.4f}), {o:.4f}"
        if engine is not None:
            line += f"   [{engine[k][0]:.4f}, {engine[k][1]:.4f}]"
        print(line)
    if engine is None:
        print(f"  (no engine results with {n} replicates in {path.parent})")
    print(
        "  max relative difference of the ultimates per origin, yearly raw vs"
        f" quarterly raw: {max_diff_yearly:.1e}"
    )


if __name__ == "__main__":
    main()
