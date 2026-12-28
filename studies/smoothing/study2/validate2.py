"""Sanity checks of the engine of study 2.

1. Raw factors, sigma, se, ultimates and the standard error of the total
   against the package, with quarterly lags (origin_length=4) and with the
   yearly lags of the same triangle.
2. The linear smoother against scipy's whittaker_henderson, the limit lamb to
   0, the own REML against scipy's, the diagonal of the hat matrix.
3. Known answers of the other smoothers (isotonic, unimodal, convex, pooling,
   penalties with a null space), and the balance sum of volume x f.
4. ``set_params`` on the smoother of the package.

Input: none (seed 1). Output: stdout (part B of the report); the deviations
should be at the level of rounding errors unless a line says otherwise.
Runtime: seconds.
"""

import warnings

import engine2 as E
import numpy as np
import paths2
import patterns as Pt
import polars as pl
from scipy.signal import whittaker_henderson

import reserving as rs


def to_long(tri):
    i, j = np.nonzero(np.isfinite(tri))
    return pl.DataFrame(
        {"origin": i.astype(np.int64), "dev": (j + 1).astype(np.int64), "y": tri[i, j]}
    )


def main() -> None:
    paths2.parser(__doc__).parse_args()
    rng = np.random.default_rng(1)
    print(f"reserving {rs.__version__}")
    # 1. raw engine against the package, origin_length = 4 and 1
    for line, n_years in (("liab15", 15), ("incdip", 12), ("short", 10)):
        par = Pt.mack_params(line, n_years, 0.3)
        full = Pt.simulate_mack(rng, par, n_years)
        tri = Pt.observed(full)
        raw = E.raw_factors(tri)
        df = to_long(tri)
        cl = rs.ChainLadder(origin_length=4).fit(df.select("origin", "dev"), df["y"])
        fac = cl.factors_.sort("dev")
        d_f = np.abs(fac["f"].to_numpy() - raw["f"]).max()
        d_s = np.nanmax(
            np.abs(fac["sigma"].to_numpy() ** 2 - raw["sigma2"]) / raw["sigma2"]
        )
        d_se = np.nanmax(np.abs(fac["se"].to_numpy() ** 2 - raw["se2"]) / raw["se2"])
        ult = cl.predict_ultimate(return_std=True).sort("origin")
        tot = cl.predict_ultimate(total=True, return_std=True)
        c = E.context(
            tri, full[:, -1], np.ones(n_years), np.log(par["f"]), np.zeros(4), raw, 4
        )
        F = raw["f"][None, :]
        L = np.concatenate([[0.0], np.cumsum(np.log(raw["f"]))])
        U = c["latest"] * np.exp(L[-1] - L[c["li"]])
        d_u = np.abs(ult["ultimate"].to_numpy() / U - 1).max()
        m = E.evaluate(F, c, with_std=True)[0]
        std_mine = (full[:, -1].sum() - U.sum()) / m[E.MI["z_real"]]
        print(
            f"{line:8s} I={n_years}: max|df|={d_f:.1e} rel d sigma2={d_s:.1e} rel d se2={d_se:.1e} "
            f"rel d ultimate={d_u:.1e} std total package={tot['std'][0]:.4f} mine={abs(std_mine):.4f} "
            f"ratio={abs(std_mine) / tot['std'][0]:.5f}"
        )
        # yearly aggregation = package on the yearly triangle
        tri_y = tri[:, 3::4]
        raw_y = E.raw_factors(tri_y)
        dfy = to_long(tri_y)
        cly = rs.ChainLadder().fit(dfy.select("origin", "dev"), dfy["y"])
        print(
            "   yearly: max|df| =",
            np.abs(cly.factors_.sort("dev")["f"].to_numpy() - raw_y["f"]).max(),
        )

    # 2. linear smoother against scipy, lamb -> 0, REML
    par = Pt.mack_params("liab15", 15, 0.3)
    tri = Pt.observed(Pt.simulate_mack(rng, par, 15))
    raw = E.raw_factors(tri)
    fam = E.Family(raw, {"skip": 3})
    for lamb in (1e-4, 0.1, 10.0, 1e4):
        x = fam.at([lamb])[0]
        w = raw["volume"][3:] * (len(raw["f"]) - 3) / raw["volume"][3:].sum()
        ref = whittaker_henderson(raw["f"][3:], lamb=lamb, order=2, weights=w).x
        print(
            f"lamb={lamb:g}: max|mine - scipy|={np.abs(x[3:] - ref).max():.1e}  max|mine - raw|={np.abs(x - raw['f']).max():.1e}"
        )
    print("lamb=1e-12: max|mine - raw| =", np.abs(fam.at([1e-12])[0] - raw["f"]).max())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = []
        for seed in range(40):
            r2 = np.random.default_rng(seed)
            line = ("liab15", "short", "incdip", "liab30")[seed % 4]
            p2 = Pt.mack_params(line, 15, (0.1, 0.3, 0.6)[seed % 3])
            raw2 = E.raw_factors(Pt.observed(Pt.simulate_mack(r2, p2, 15)))
            for skip in (0, 3):
                fam2 = E.Family(raw2, {"skip": skip})
                _, lam_sp = E.reml_scipy(raw2, skip)
                d.append((np.log10(fam2.lin.reml()), np.log10(lam_sp)))
    d = np.array(d)
    print(
        "REML mine vs scipy, log10 lamb: max abs difference where scipy > 1e-7:",
        np.nanmax(np.abs(d[:, 0] - d[:, 1])[d[:, 1] > -7]),
        " n scipy <= 1e-7:",
        (d[:, 1] <= -7).sum(),
        " of which mine <= -7.5:",
        (d[d[:, 1] <= -7, 0] <= -7.5).sum(),
        " scipy nan:",
        np.isnan(d[:, 1]).sum(),
    )
    # hat matrix
    lin = fam.lin
    lam = 3.0
    A = np.linalg.solve(np.diag(lin.w) + lam * E.pen_diff(lin.n, 2), np.diag(lin.w))
    print(
        "hat diag: max diff",
        np.abs(np.diag(A) - lin.hat_diag([lam])[0]).max(),
        " edf diff",
        abs(np.trace(A) - lin.edf([lam])[0]),
    )
    print("lamb_for_edf(8) -> edf", lin.edf([lin.lamb_for_edf(8.0)])[0])

    # 3. known answers of the new smoothers
    t = np.arange(40.0)
    w = rng.uniform(0.5, 2, 40)
    dec = 1 + 0.5 * np.exp(-0.2 * t)
    rawk = {
        "f": dec,
        "volume": w,
        "n": np.full(40, 5),
        "sigma2": np.ones(40),
        "se2": np.ones(40),
    }
    print(
        "isotonic keeps a decreasing sequence:",
        np.abs(E.smooth_isotonic(rawk, 0) - dec).max(),
    )
    v = 1 + 0.5 * np.exp(-0.3 * t) - 0.1 * np.exp(-0.05 * t)
    print(
        "unimodal keeps decrease-then-increase:",
        np.abs(E.unimodal(v, w) - v).max(),
        " argmin",
        v.argmin(),
    )
    print("convex keeps a convex sequence:", np.abs(E.convex_fit(dec, w) - dec).max())
    noisy = dec + rng.normal(0, 0.02, 40)
    cx = E.convex_fit(noisy, w)
    print(
        "convex fit: min second difference",
        np.diff(cx, 2).min(),
        " sse fit <= sse of truth:",
        (w * (noisy - cx) ** 2).sum() <= (w * (noisy - dec) ** 2).sum(),
    )
    rawn = dict(rawk, f=noisy, n=np.r_[np.full(20, 10), np.full(20, 2)])
    p1 = E.smooth_pool(rawn, 0, 1)
    print("pool m=1 changes nothing:", np.abs(p1 - noisy).max())
    p8 = E.smooth_pool(rawn, 0, 8)
    brute = noisy.copy()
    for j in range(40):
        h = 0
        while True:
            lo, hi = max(j - h, 0), min(j + h, 39)
            if rawn["n"][lo : hi + 1].sum() >= 8 or (lo == 0 and hi == 39):
                break
            h += 1
        brute[j] = (w[lo : hi + 1] * noisy[lo : hi + 1]).sum() / w[lo : hi + 1].sum()
    print(
        "pool m=8 against brute force:",
        np.abs(p8 - brute).max(),
        " lags unchanged:",
        (p8 == noisy).sum(),
    )
    lin_f = 1.5 - 0.01 * t
    print(
        "local linear keeps a line:",
        np.abs(
            E.smooth_pool(dict(rawn, f=lin_f), 0, 16, local_linear=True) - lin_f
        ).max(),
    )
    print(
        "pooled mean does not keep a line (expected):",
        np.abs(E.smooth_pool(dict(rawn, f=lin_f), 0, 16) - lin_f).max(),
    )
    ex = 1.002 + 0.4 * 0.85**t
    P = E.pen_exp(40, 0.85)
    u = np.log(t + 2)
    line_u = 2 + 3 * u
    print(
        "exp penalty null space:",
        ex @ P @ ex,
        " loglag penalty of a line in log lag:",
        line_u @ E.pen_axis(u) @ line_u,
    )
    famx = E.Family(dict(rawk, f=ex), {"skip": 0, "pen": "exp"})
    print(
        "exp family, huge lamb keeps c + a rho^t:", np.abs(famx.at([1e8])[0] - ex).max()
    )
    # balance of the families with a constant in the null space
    for spec in (
        {"skip": 3},
        {"skip": 3, "pen": "loglag"},
        {"skip": 3, "pen": "exp"},
        {"skip": 3, "pen": "o3"},
        {"skip": 3, "pen": "rel"},
        {"skip": 3, "scale": "logf"},
        {"skip": 3, "w": "se_raw"},
    ):
        fm = E.Family(raw, spec)
        X = fm.at([10.0])[0]
        print(
            f"balance {E.name_of(spec):22s}: {((X - raw['f']) * raw['volume']).sum() / (raw['f'] * raw['volume']).sum():+.2e}"
        )
    for nm, x in (
        ("isotonic", E.smooth_isotonic(raw, 3)),
        ("unimodal", E.smooth_unimodal(raw, 3)),
        ("pool16", E.smooth_pool(raw, 3, 16)),
        ("loclin16", E.smooth_pool(raw, 3, 16, True)),
        ("convex", E.smooth_convex(raw, 3)),
    ):
        print(
            f"balance {nm:22s}: {((x - raw['f']) * raw['volume']).sum() / (raw['f'] * raw['volume']).sum():+.2e}"
        )
    # nested parameters of the smoother
    est = rs.ChainLadder(smoother=rs.WhittakerHenderson(lamb=1.0, start_dev=None))
    est.set_params(smoother__lamb=10.0, smoother__start_dev=5)
    print(
        "set_params on the smoother works:", est.smoother.lamb, est.smoother.start_dev
    )


if __name__ == "__main__":
    main()
