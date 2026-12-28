"""Independent check of study 2: own data generator, the package of the repo.

This script shares no code with the engine or the simulators of the study.
Yearly origin periods, quarterly lags, valuation at the end of a year, Mack's
model with alpha = 1. Paid: a Weibull pattern. Incurred: paid plus case
reserves that overshoot and are released later, so some factors are below 1.

All smoothers state lamb and start_dev, because the defaults of the package
have changed since the study. "all lags, REML" was the default then.

Usage:  independent_check.py ORIGIN_YEARS {paid,incurred} KAPPA N
        e.g. independent_check.py 15 paid 0.3 300
Input: none (seed 12345). Output: ratios of mean squared errors against raw
chain ladder on stdout. Runtime: about a minute for 300 triangles of 15
origin years; --smoke: 15 paid 0.3 with 20 triangles if no arguments are given.
"""

import warnings

import numpy as np
import paths2
import polars as pl

import reserving as rs


def cumulative_curve(lag, n_years: int, kind: str):
    """Expected cumulative claims of an origin year at the end of quarter `lag`."""
    # Claims occur uniformly over the 4 quarters of the year. A claim of age t
    # quarters is paid to the share G(t) = 1 - exp(-(t / scale) ** shape).
    scale, shape = n_years * 4 / 5, 0.9
    u = (np.arange(400) + 0.5) / 100  # occurrence time in quarters, 0..4
    age = np.clip(lag[:, None] - u[None, :], 0, None)
    paid = (1 - np.exp(-((age / scale) ** shape))).mean(axis=1)
    if kind == "paid":
        return paid
    # Incurred: paid plus case reserves that overshoot and are released later.
    reported = (1 - np.exp(-((age / (scale / 4)) ** 1.2))).mean(axis=1)
    return paid + 1.15 * (reported - paid)


def models() -> dict:
    def wh(**kwargs):
        return rs.ChainLadder(origin_length=4, smoother=rs.WhittakerHenderson(**kwargs))

    return {
        "raw": rs.ChainLadder(origin_length=4),
        "all lags, REML": wh(lamb="reml", start_dev=None),
        "start_dev=5, REML": wh(lamb="reml", start_dev=5),
        "start_dev=9, REML": wh(lamb="reml", start_dev=9),
        "start_dev=9, lamb=1": wh(lamb=1.0, start_dev=9),
        "start_dev=9, lamb=0.03": wh(lamb=0.03, start_dev=9),
        "yearly raw": rs.ChainLadder(),
    }


def main() -> None:
    p = paths2.parser(__doc__)
    p.add_argument("origin_years", type=int, nargs="?", default=15)
    p.add_argument("kind", choices=("paid", "incurred"), nargs="?", default="paid")
    p.add_argument("kappa", type=float, nargs="?", default=0.3)
    p.add_argument("n", type=int, nargs="?", default=None)
    args = p.parse_args()
    n_years, kind, kappa = args.origin_years, args.kind, args.kappa
    n = args.n if args.n is not None else (20 if args.smoke else 300)
    J = 4 * n_years
    rng = np.random.default_rng(12345)
    curve = cumulative_curve(np.arange(1, J + 1, dtype=float), n_years, kind)
    f_true = curve[1:] / curve[:-1]  # f_true[j-1] develops lag j to j + 1
    cdf = np.concatenate([np.cumprod(f_true[::-1])[::-1], [1.0]])
    # Relative noise of one link, decaying with the size of the development.
    sd = np.minimum(kappa * (0.25 * np.abs(f_true - 1) + 0.002), 0.15 * f_true)
    print(
        f"{kind}, {n_years} origin years, kappa {kappa}: {np.sum(f_true < 1)} of"
        f" {J - 1} true factors < 1, f = {np.round(f_true[[0, 1, 2, 3, 4, 7, 20]], 4)}"
    )
    fits = models()
    total = {k: [] for k in fits}
    origin = {k: [] for k in fits}
    factor = {k: [] for k in fits}
    max_diff = 0.0
    for _ in range(n):
        C = np.empty((n_years, J))
        # The product of the factors is written as in the first run of this
        # check, to keep its random numbers.
        C[:, 0] = 1000 * curve[0] * rng.lognormal(0, 0.1, n_years) / curve[0] * curve[0]
        for j in range(J - 1):
            sigma = sd[j] * np.sqrt(1000 * curve[j])
            # Gamma with mean C f and variance sigma^2 C: Mack's model, alpha = 1.
            C[:, j + 1] = rng.gamma(
                C[:, j] * f_true[j] ** 2 / sigma**2, sigma**2 / f_true[j]
            )
        last = 4 * (n_years - np.arange(n_years))  # latest lag, a year end
        o, d = np.nonzero(np.arange(1, J + 1)[None, :] <= last[:, None])
        X = pl.DataFrame(
            {"origin": o.astype(np.int64), "dev": (d + 1).astype(np.int64)}
        )
        y = pl.Series(C[o, d])
        truth = C[np.arange(n_years), last - 1] * cdf[last - 1]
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
                    fac = m.factors_.sort("dev")["f"].to_numpy()
                    factor[k].append(np.mean((fac / f_true - 1) ** 2))
            u = m.predict_ultimate()["ultimate"].to_numpy()
            ult[k] = u
            total[k].append((u.sum() / truth.sum() - 1) ** 2)
            origin[k].append(np.mean((u / truth - 1) ** 2))
        max_diff = max(max_diff, np.abs(ult["yearly raw"] / ult["raw"] - 1).max())

    b = np.array(total["raw"])
    print(f"  raw: rmse of the total ultimate {100 * np.sqrt(b.mean()):.2f} %")
    for k in fits:
        if k == "raw":
            continue
        a = np.array(total[k])
        ratio = a.mean() / b.mean()
        se = np.std(a - ratio * b, ddof=1) / np.sqrt(n) / b.mean()
        o_ratio = np.mean(origin[k]) / np.mean(origin["raw"])
        line = f"  {k:24s} total {ratio:.3f} (se {se:.3f}), per origin {o_ratio:.3f}"
        if factor.get(k):
            line += f", factors {np.mean(factor[k]) / np.mean(factor['raw']):.3f}"
        print(line)
    print(
        "  max relative difference yearly raw vs quarterly raw ultimates:"
        f" {max_diff:.1e}"
    )


if __name__ == "__main__":
    main()
