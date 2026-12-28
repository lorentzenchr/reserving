"""Check the array engine of study 1 against the package on the real triangles.

Compared: raw factors, sigma, se and volume of ``ChainLadder``; the factors of
``WhittakerHenderson`` (lamb by REML and lamb=10, with start_dev = first lag
+ 0..3) and of ``ExponentialDecay``. Where the package refuses to smooth, the
engine must leave the factors as estimated.

Input: data/<triangle>.csv of export_data.R. Output: the largest relative
deviations (stdout); they should be of the order 1e-10 or smaller.
Runtime: seconds; --smoke: 4 triangles.
"""

import warnings

import numpy as np
import paths
from engine import raw_factors, smooth_exp, smooth_wh
from realdata import TRIANGLES, load, to_array

import reserving as rs


def package_factors(X, y, ol: int, smoother) -> np.ndarray | None:
    """Smoothed factors of the package, None if it refuses to smooth."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cl = rs.ChainLadder(origin_length=ol, smoother=smoother).fit(X, y)
    except ValueError:
        return None
    return cl.factors_.sort("dev")["f"].to_numpy()


def main() -> None:
    args = paths.parser(__doc__).parse_args()
    names = list(TRIANGLES)
    if args.smoke:
        names = ["GenIns", "RAA", "MW2014", "qpaid"]
    print(f"reserving {rs.__version__}")
    worst = {"f": 0.0, "sigma": 0.0, "se": 0.0, "volume": 0.0, "wh": 0.0, "exp": 0.0}
    for name in names:
        df, kind, ol = load(name)
        X, y = df.select("origin", "dev"), df["claims"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cl = rs.ChainLadder(origin_length=ol).fit(X, y)
        fac = cl.factors_.sort("dev")
        raw = raw_factors(to_array(df))
        assert fac.height == len(raw["f"]), (name, fac.height, len(raw["f"]))
        for col, key in (
            ("f_raw", "f"),
            ("sigma", "sigma"),
            ("se", "se"),
            ("volume", "volume"),
        ):
            a = fac[col].to_numpy().astype(float)
            b = raw[key]
            ok = np.isfinite(a) | np.isfinite(b)
            if np.all(b[ok] != 0):
                d = np.max(np.abs(a[ok] / b[ok] - 1))
            else:
                d = np.max(np.abs(a[ok] - b[ok]))
            worst[key] = max(worst[key], d)
        first_dev = int(fac["dev"][0])
        for skip in (0, 1, 2, 3):
            for lamb in ("reml", 10.0):
                a = package_factors(
                    X,
                    y,
                    ol,
                    rs.WhittakerHenderson(lamb=lamb, start_dev=first_dev + skip),
                )
                b, _, done = smooth_wh(
                    raw["f"],
                    raw["volume"],
                    raw["se"],
                    scale="f",
                    weights="volume",
                    lamb=lamb,
                    skip=skip,
                )
                if a is None:
                    assert not done, (name, skip, lamb)
                else:
                    worst["wh"] = max(worst["wh"], np.max(np.abs(a / b - 1)))
            a = package_factors(
                X, y, ol, rs.ExponentialDecay(start_dev=first_dev + skip)
            )
            b, done = smooth_exp(raw["f"], skip=skip)
            if a is None:
                assert not done, (name, skip)
            else:
                worst["exp"] = max(worst["exp"], np.max(np.abs(a / b - 1)))
        print(
            f"{name:28s} {kind:8s} J={len(raw['f']) + 1:2d} first f={raw['f'][0]:.3f}"
            f" last f={raw['f'][-1]:.4f} factors <= 1: {int((raw['f'] <= 1).sum())}"
        )
    print(
        "largest relative deviations engine vs package:",
        {k: float(f"{v:.2e}") for k, v in worst.items()},
    )


if __name__ == "__main__":
    main()
