"""Tables of the backtests of study 2 on real triangles (parts J and K).

R1: qpaid and qincurred (quarterly lags), ratios against raw chain ladder for
the cells of the next year, the latest known cell per origin ("far") and the
total of the latest known cells. R2: the yearly triangles, geometric mean of
the ratio per triangle, t value of the mean log ratio, wins and losses, worst
triangle. With --late for the later start of the smoothing.

Variants: wh = Whittaker-Henderson on f with volume weights from the start of
the run on (wh|<lamb> or wh|<rule>), wh_s0 = the same on all lags, wh_loglag =
penalty in the logarithm of the lag, scipy_reml|sK = REML of scipy with K
leading factors left as estimated, and the alternatives without lamb.

Input: output/real_backtest.parquet or output/real_backtest_late.parquet of
real2.py. Output: stdout. Runtime: seconds.
"""

import numpy as np
import paths2
import polars as pl

ORDER = [
    "raw",
    "scipy_reml|s0",
    "scipy_reml|s3",
    "scipy_reml|s1",
    "scipy_reml|s7",
    "scipy_reml|s2",
    "wh|0.01",
    "wh|0.1",
    "wh|1",
    "wh|10",
    "wh|100",
    "wh|1000",
    "wh|reml",
    "wh|gcv",
    "wh|cp_stab",
    "wh|linkcv",
    "wh|diagcv",
    "wh|edf4",
    "wh|edf8",
    "wh_loglag|1",
    "wh_loglag|10",
    "wh_loglag|100",
    "wh_loglag|cp_stab",
    "wh_loglag|linkcv",
    "wh_s0|0.1",
    "wh_s0|1",
    "wh_s0|10",
    "wh_s0|linkcv",
    "wh_s0|diagcv",
    "iso",
    "unimodal",
    "convex",
    "pool4",
    "pool8",
    "pool16",
    "pool32",
    "loclin8",
    "loclin16",
    "loclin32",
]


def losses(df: pl.DataFrame) -> pl.DataFrame:
    """Per triangle and variant: mean squared relative error of test cells."""
    nxt = (
        df.filter(pl.col("h") <= pl.col("per"))
        .group_by("triangle", "variant")
        .agg(next=pl.col("rel2").mean(), n_next=pl.len())
    )
    far = (
        df.filter(pl.col("far"))
        .group_by("triangle", "variant")
        .agg(far=pl.col("rel2").mean(), n_far=pl.len())
    )
    tot = (
        df.filter(pl.col("far"))
        .group_by("triangle", "variant", "cut")
        .agg(e=(pl.col("pred").sum() / pl.col("act").sum() - 1) ** 2)
        .group_by("triangle", "variant")
        .agg(total=pl.col("e").mean())
    )
    return nxt.join(far, on=["triangle", "variant"]).join(
        tot, on=["triangle", "variant"]
    )


def ratios(df: pl.DataFrame) -> pl.DataFrame:
    l = losses(df)
    raw = l.filter(pl.col("variant") == "raw").select(
        "triangle", r_next="next", r_far="far", r_total="total"
    )
    return l.join(raw, on="triangle").with_columns(
        next=pl.col("next") / pl.col("r_next"),
        far=pl.col("far") / pl.col("r_far"),
        total=pl.col("total") / pl.col("r_total"),
    )


def order(df: pl.DataFrame) -> pl.DataFrame:
    rank = {v: i for i, v in enumerate(ORDER)}
    return (
        df.filter(pl.col("variant").is_in(ORDER))
        .with_columns(o=pl.col("variant").replace_strict(rank, return_dtype=pl.Int32))
        .sort("o")
        .drop("o")
    )


def quarterly(d: pl.DataFrame, k: int) -> None:
    q = d.filter(pl.col("per") == 4)
    if q.height == 0:
        return
    print(
        f"\n[R1] qpaid and qincurred (12 origin years x 45 quarterly lags; up to 6"
        f" cuts each; s{k}). Two triangles\n     and overlapping cuts: thin"
        " evidence. 'ex in-year' leaves out origins with less than 4 lags at\n"
        "     the cut."
    )
    for label, df in (
        ("all origins", q),
        ("ex in-year origins", q.filter(pl.col("li_train") >= 3)),
    ):
        r = ratios(df)
        t = r.pivot(on="triangle", index="variant", values=["next", "far", "total"])
        raw = losses(df).filter(pl.col("variant") == "raw")
        print(
            f"  {label}; raw rmse of the relative error: ",
            raw.select(
                "triangle",
                pl.col("next").sqrt(),
                pl.col("far").sqrt(),
                pl.col("total").sqrt(),
                "n_next",
                "n_far",
            ).to_dicts(),
        )
        print(order(t))


def yearly(d: pl.DataFrame, k: int) -> None:
    r = ratios(d.filter(pl.col("per") == 1))
    rows = []
    for v in ORDER:
        x = r.filter(pl.col("variant") == v)
        if x.height == 0:
            continue
        row = {"variant": v, "n_triangles": x.height}
        for m in ("next", "far", "total"):
            lr = np.log(x[m].to_numpy())
            lr = lr[np.isfinite(lr)]
            row[f"{m} gmean"] = float(np.exp(lr.mean()))
            sd = lr.std(ddof=1) if len(lr) > 1 else 0.0
            row[f"{m} t"] = (
                float(lr.mean() / (sd / np.sqrt(len(lr)))) if sd > 0 else 0.0
            )
            row[f"{m} w-l"] = f"{int((lr < -1e-9).sum())}-{int((lr > 1e-9).sum())}"
            row[f"{m} worst"] = float(np.exp(lr.max()))
        rows.append(row)
    print(
        f"\n[R2] The {r['triangle'].n_unique()} yearly triangles (up to 3 cuts;"
        f" the first {k} factor(s) are not smoothed;\n     wh_s0 smooths all"
        " factors). Geometric mean of the ratio per triangle, t of the mean log\n"
        "     ratio, wins-losses, worst triangle."
    )
    print(pl.DataFrame(rows))


def main() -> None:
    p = paths2.parser(__doc__)
    p.add_argument("--late", action="store_true", help="tables of real2.py --late")
    args = p.parse_args()
    pl.Config.set_tbl_rows(200).set_tbl_cols(40).set_tbl_width_chars(260)
    pl.Config.set_fmt_str_lengths(40).set_float_precision(3)
    pl.Config.set_tbl_hide_dataframe_shape(True).set_tbl_hide_column_data_types(True)
    name = "real_backtest_late.parquet" if args.late else "real_backtest.parquet"
    d = pl.read_parquet(paths2.output_dir(args.smoke) / name)
    d = d.with_columns(rel2=(pl.col("pred") / pl.col("act") - 1) ** 2)
    kq, ky = (7, 2) if args.late else (3, 1)
    start = ", LATER START" if args.late else ""
    print(
        f"\n===== REAL DATA{start}: {kq} leading factors (quarterly) and {ky}"
        " (yearly) are left as estimated ====="
    )
    print(
        "Backtests: the triangle is cut back by 1, 2, ... whole calendar years;"
        " all cells observed later are\npredicted. Loss = squared relative error"
        " of the cumulative value; next = cells of the next year,\nfar = the"
        " latest known cell per origin, total = sum over origins of the latest"
        " known cells.\nRatios against raw chain ladder."
    )
    quarterly(d, kq)
    yearly(d, ky)


if __name__ == "__main__":
    main()
