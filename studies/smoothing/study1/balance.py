"""In-sample balance of smoothed factors, checked with the package itself.

Claim to test: Whittaker-Henderson smoothing of f with the volumes as weights
preserves the in-sample predictions.

What the normal equations (W + lamb D'D) x = W f give: v'W x = v'W f for every v
in the null space of the difference matrix D, i.e. for polynomials in the lag of
degree < order. With order 2: sum_j w_j x_j = sum_j w_j f_j and
sum_j j w_j x_j = sum_j j w_j f_j. For alpha = 1 and weights 0/1, w_j = volume_j
is the sum of the previous values of the links of lag j, so sum_j w_j f_j is the
total of the one-step in-sample predictions, which equals the total of the
observed next values.

Every case states lamb and start_dev, because the defaults of the package
have changed since the study: at that time they were lamb="reml" and all lags.
Cases in which the smoothed factors are not positive are refused by the package
today and give an empty row.

Input: data/<triangle>.csv of export_data.R (5 triangles).
Output: output/balance.csv and the table on stdout (recorded in
results/balance.txt). Runtime: seconds; --smoke: 2 triangles.
"""

import warnings

import numpy as np
import paths
import polars as pl
from realdata import load

import reserving as rs

pl.Config.set_tbl_rows(100)
pl.Config.set_tbl_width_chars(200)
pl.Config.set_tbl_cols(20)


def check(
    name, label, *, alpha=1.0, weight=None, last_n=None, start_dev=None, **smoother
):
    """Relative changes of the weighted sums and of the in-sample predictions."""
    df, _, ol = load(name)
    X, y = df.select("origin", "dev"), df["claims"]
    w = None if weight is None else weight(df)
    cl = rs.ChainLadder(
        origin_length=ol,
        alpha=alpha,
        last_n=last_n,
        smoother=rs.WhittakerHenderson(start_dev=start_dev, **smoother),
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cl.fit(X, y, sample_weight=w)
    except ValueError as e:
        # Since version 0.1, the package refuses smoothed factors <= 0. At the
        # time of the study it did not, so the recorded table has these rows.
        print(f"{name}, {label}: refused by the package ({str(e)[:60]}...)")
        return {"triangle": name, "case": label}
    fac = cl.factors_.filter(pl.col("f_raw").is_not_null()).sort("dev")
    vol, fr, fs, dev = (
        fac[c].to_numpy().astype(float) for c in ("volume", "f_raw", "f", "dev")
    )
    links = cl.links_.join(fac.select("dev", "f_raw", "f"), on="dev", how="inner")
    used = links.filter(pl.col("weight") > 0)

    def total(frame, col, weighted=False):
        w = frame["weight"] if weighted else 1.0
        return float((w * frame["previous"] * frame[col]).sum())

    return {
        "triangle": name,
        "case": label,
        # preserved by construction for order >= 1 / order >= 2
        "sum vol*f": float(np.sum(vol * fs) / np.sum(vol * fr) - 1),
        "sum j*vol*f": float(np.sum(dev * vol * fs) / np.sum(dev * vol * fr) - 1),
        # one-step in-sample predictions f_j * previous, smoothed against raw
        "pred weighted": total(used, "f", True) / total(used, "f_raw", True) - 1,
        "pred used links": total(used, "f") / total(used, "f_raw") - 1,
        "pred all links": total(links, "f") / total(links, "f_raw") - 1,
        # raw predictions against the observed next values
        "raw vs observed": total(used, "f_raw") / total(used, "link_ratio") - 1,
        "max factor move": float(np.max(np.abs(fs / fr - 1))),
    }


def half(d: pl.DataFrame) -> pl.Series:
    """Sample weights of 0.5 and 2 in a chequered pattern."""
    even = (d["origin"] + d["dev"]) % 2 == 0
    return d.select(pl.when(even).then(0.5).otherwise(2.0).alias("w"))["w"]


def no_lag5(d: pl.DataFrame) -> pl.Series:
    """Sample weights that leave lag 5 without a factor."""
    return d.select(pl.when(d["dev"] == 5).then(0.0).otherwise(1.0).alias("w"))["w"]


def main() -> None:
    args = paths.parser(__doc__).parse_args()
    names = ("GenIns", "Mortgage", "RAA", "MW2014", "qpaid")
    rows = []
    for name in names[:2] if args.smoke else names:
        rows += [
            check(name, "lamb=reml, order 2, all lags", lamb="reml"),
            check(name, "lamb=100", lamb=100),
            check(name, "order=1, lamb=100", order=1, lamb=100),
            check(name, "order=3, lamb=100", order=3, lamb=100),
            check(name, "start_dev=4, reml", start_dev=4, lamb="reml"),
            check(name, "start_dev=4, lamb=100", start_dev=4, lamb=100),
            check(name, "weights=None, lamb=100", weights=None, lamb=100),
            check(name, "no factor at lag 5, lamb=100", weight=no_lag5, lamb=100),
            check(name, "weights 0.5 or 2, lamb=100", weight=half, lamb=100),
            check(name, "last_n=4, lamb=100", last_n=4, lamb=100),
            check(name, "alpha=0, lamb=100", alpha=0.0, lamb=100),
            check(name, "alpha=2, lamb=100", alpha=2.0, lamb=100),
        ]
    out = pl.DataFrame(rows, infer_schema_length=None)
    print(
        out.with_columns(
            pl.selectors.float().map_elements(
                lambda v: float(f"{v:.2e}"), return_dtype=pl.Float64
            )
        )
    )
    out.write_csv(paths.output_dir(args.smoke) / "balance.csv")


if __name__ == "__main__":
    main()
