"""Summarise the real-data backtest of study 1: loss ratios against raw.

Per triangle, horizon and variant, four losses are averaged over the splits
and divided by the loss of raw chain ladder: rel_sq (squared relative error
per cell), sq (squared error), gamma (gamma deviance) and total (squared
relative error of the total per split). The summary over the triangles gives
the geometric mean, the t value of the mean log ratio, wins and losses, and
the worst triangle.

Input: output/backtest.parquet of backtest.py.
Output: output/backtest_by_triangle.parquet and output/backtest_summary.csv,
read by report.py. Runtime: seconds.
"""

from __future__ import annotations

import numpy as np
import paths
import polars as pl

LOSSES = ("rel_sq", "sq", "gamma", "total")


def by_triangle(bt: pl.DataFrame) -> pl.DataFrame:
    bt = bt.filter(~pl.col("failed")).with_columns(
        tot_sq=((pl.col("sum_pred") - pl.col("sum_act")) / pl.col("sum_act")) ** 2
    )
    agg = bt.group_by("triangle", "kind", "horizon", "variant").agg(
        rel_sq=pl.col("sum_rel_sq").sum() / pl.col("n").sum(),
        sq=pl.col("sum_sq").sum() / pl.col("sum_act_sq").sum(),
        gamma=pl.col("sum_gamma").sum() / pl.col("n").sum(),
        total=pl.col("tot_sq").mean(),
        n_splits=pl.len(),
        n_cells=pl.col("n").sum(),
        smoothed=pl.col("done").mean(),
    )
    raw = agg.filter(pl.col("variant") == "raw").select(
        "triangle",
        "horizon",
        *[pl.col(c).alias(f"{c}_raw") for c in LOSSES],
        pl.col("n_splits").alias("n_splits_raw"),
    )
    return (
        agg.join(raw, on=["triangle", "horizon"])
        .filter(pl.col("n_splits") == pl.col("n_splits_raw"))
        .with_columns(
            [(pl.col(c) / pl.col(f"{c}_raw")).alias(f"ratio_{c}") for c in LOSSES]
        )
    )


def summary(tri: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for (horizon, variant), g in tri.group_by(
        "horizon", "variant", maintain_order=True
    ):
        row = {"horizon": horizon, "variant": variant, "n_triangles": g.height}
        for c in LOSSES:
            r = g[f"ratio_{c}"].to_numpy()
            r = r[np.isfinite(r) & (r > 0)]
            lr = np.log(r)
            row[f"{c}_gmean"] = float(np.exp(lr.mean()))
            row[f"{c}_t"] = (
                float(lr.mean() / (lr.std(ddof=1) / np.sqrt(len(lr))))
                if lr.std() > 0
                else 0.0
            )
            row[f"{c}_wins"] = int(np.sum(r < 1 - 1e-6))
            row[f"{c}_losses"] = int(np.sum(r > 1 + 1e-6))
            row[f"{c}_worst"] = float(r.max())
            row[f"{c}_median"] = float(np.median(r))
        rows.append(row)
    return pl.DataFrame(rows)


def main() -> None:
    args = paths.parser(__doc__).parse_args()
    out = paths.output_dir(args.smoke)
    bt = pl.read_parquet(out / "backtest.parquet")
    print("failed predictions:", bt.filter(pl.col("failed")).height, "of", bt.height)
    tri = by_triangle(bt)
    tri.write_parquet(out / "backtest_by_triangle.parquet")
    s = summary(tri)
    s.write_csv(out / "backtest_summary.csv")
    print(f"{s.height} rows")


if __name__ == "__main__":
    main()
