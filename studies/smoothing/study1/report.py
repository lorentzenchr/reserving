"""Result tables of study 1: simulation (S0-S8) and real data (R0-R5).

Input: output/sim_summary.parquet (analyse_sim.py), output/full.parquet and
output/backtest.parquet (backtest.py), output/backtest_by_triangle.parquet and
output/backtest_summary.csv (analyse_real.py).
Output: output/report.txt, also printed. The recorded full run is
results/report.txt. Runtime: seconds.

In the tables, "skip" is the number of leading factors left as estimated, and
variants are named wh|scale|weights|skip|lamb. wh|f|volume|skip0|reml is
``WhittakerHenderson(lamb="reml", start_dev=None)``, the default of the package
at the time of the study.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import paths
import polars as pl
from scipy.stats import spearmanr

pl.Config.set_tbl_rows(200)
pl.Config.set_tbl_cols(40)
pl.Config.set_tbl_width_chars(260)
pl.Config.set_float_precision(3)
pl.Config.set_tbl_hide_dataframe_shape(True)
pl.Config.set_tbl_hide_column_data_types(True)
pl.Config.set_fmt_str_lengths(40)


def gmean(col: str) -> pl.Expr:
    return pl.col(col).log().mean().exp()


def sig(col: str) -> list[pl.Expr]:
    better = (pl.col(col) + 2 * pl.col(f"{col}_se") < 1).sum().alias("sig_better")
    worse = (pl.col(col) - 2 * pl.col(f"{col}_se") > 1).sum().alias("sig_worse")
    return [better, worse]


def sim_tables(out: Path) -> None:
    s = pl.read_parquet(out / "sim_summary.parquet")
    n_sc = s["scenario"].n_unique()
    print(f"\n===== SIMULATION: {n_sc} scenarios =====")
    raw = s.filter(pl.col("variant") == "raw")
    print(
        "\n[S0] Raw chain ladder per scenario: error of the total ultimate against its true conditional\n"
        "     expectation, in % of the ultimate; reserve share of the ultimate; bias; redraws"
    )
    print(
        raw.select(
            "scenario",
            "reps",
            "redraws",
            reserve_share=pl.col("reserve_share") * 100,
            rmse_pct=pl.col("rmse_tot_true") * 100,
            bias_pct=pl.col("bias_tot_true") * 100,
            bias_se=pl.col("bias_tot_true_se") * 100,
            rmse_real_pct=pl.col("rmse_tot_real") * 100,
            rmse_youngest_pct=pl.col("rmse_young") * 100,
        )
    )

    wh = s.filter(pl.col("kind") == "wh")
    reml = wh.filter(pl.col("lamb") == "reml")
    agg = [
        gmean("mse_ratio_tot_true").alias("MSE total"),
        *sig("mse_ratio_tot_true"),
        pl.col("mse_ratio_tot_true").max().alias("worst"),
        pl.col("mse_ratio_tot_true").min().alias("best"),
        gmean("ratio_msre_origin").alias("MSE origins"),
        gmean("mse_ratio_young").alias("MSE youngest"),
        gmean("ratio_mse_logf").alias("MSE factors"),
        gmean("mse_ratio_tot_real").alias("MSE vs realised"),
        (pl.col("bias_tot_true").mean() * 100).alias("bias %"),
        (pl.col("balance_abs_mean").mean() * 100).alias("|imbalance| %"),
        (pl.col("res_change_abs_mean").mean() * 100).alias("|d reserve| %"),
        (pl.col("first_move_abs_p95").mean() * 100).alias("p95 |move f1-1| %"),
        (pl.col("share_new_below1").mean() * 100).alias("new f<1 %"),
    ]
    reml_agg = [
        *agg,
        (pl.col("lamb_lt_1e-3").mean() * 100).alias("lamb<1e-3 %"),
        (pl.col("lamb_gt_1e4").mean() * 100).alias("lamb>1e4 %"),
    ]
    print(
        "\n[S1] WH with lamb='reml'. Ratios of mean squared errors against raw (<1 = better than raw),\n"
        "     geometric mean over all scenarios. sig_better / sig_worse: number of scenarios where the\n"
        "     paired difference of the total is beyond 2 standard errors."
    )
    print(
        reml.group_by("scale", "weights", "skip")
        .agg(reml_agg)
        .sort("scale", "weights", "skip")
    )

    print(
        "\n[S2] As S1, MSE ratio of the total ultimate by true pattern (geometric mean over sizes and noise)"
    )
    t = reml.group_by("scale", "weights", "skip", "pattern").agg(
        gmean("mse_ratio_tot_true").alias("r")
    )
    print(
        t.pivot(on="pattern", index=["scale", "weights", "skip"], values="r").sort(
            "scale", "weights", "skip"
        )
    )

    print("\n[S3] As S1, by size J and by noise level kappa (skip 0 and 2 only)")
    t = (
        reml.filter(pl.col("skip").is_in([0, 2]))
        .group_by("scale", "weights", "skip", "J")
        .agg(gmean("mse_ratio_tot_true").alias("r"))
    )
    a = t.with_columns(pl.format("J={}", "J").alias("c")).pivot(
        on="c", index=["scale", "weights", "skip"], values="r"
    )
    t = (
        reml.filter(pl.col("skip").is_in([0, 2]))
        .group_by("scale", "weights", "skip", "kappa")
        .agg(gmean("mse_ratio_tot_true").alias("r"))
    )
    b = t.with_columns(pl.format("k={}", "kappa").alias("c")).pivot(
        on="c", index=["scale", "weights", "skip"], values="r"
    )
    print(
        a.join(b, on=["scale", "weights", "skip"])
        .sort("scale", "weights", "skip")
        .select(
            "scale",
            "weights",
            "skip",
            "J=10",
            "J=20",
            "J=40",
            "k=0.1",
            "k=0.3",
            "k=0.6",
        )
    )

    print(
        "\n[S4] Fixed lamb against REML: MSE ratio of the total ultimate (geometric mean over scenarios)"
    )
    t = wh.group_by("scale", "weights", "skip", "lamb").agg(
        gmean("mse_ratio_tot_true").alias("r")
    )
    print(
        t.pivot(on="lamb", index=["scale", "weights", "skip"], values="r")
        .sort("scale", "weights", "skip")
        .select(
            "scale", "weights", "skip", "reml", "0.1", "1.0", "10.0", "100.0", "1000.0"
        )
    )

    print(
        "\n[S4b] Worst scenario for each fixed lamb (max MSE ratio of the total ultimate)"
    )
    t = wh.group_by("scale", "weights", "skip", "lamb").agg(
        pl.col("mse_ratio_tot_true").max().alias("r")
    )
    print(
        t.pivot(on="lamb", index=["scale", "weights", "skip"], values="r")
        .sort("scale", "weights", "skip")
        .select(
            "scale", "weights", "skip", "reml", "0.1", "1.0", "10.0", "100.0", "1000.0"
        )
    )

    print("\n[S5] ExponentialDecay as smoother")
    ex = s.filter(pl.col("kind") == "expdecay")
    print(ex.group_by("skip").agg(agg).sort("skip"))
    t = ex.group_by("skip", "pattern").agg(gmean("mse_ratio_tot_true").alias("r"))
    print(t.pivot(on="pattern", index="skip", values="r").sort("skip"))

    print(
        "\n[S6] Does preserving the in-sample balance go along with better prediction?\n"
        "     Rank correlation over the WH variants with lamb='reml' within a scenario, between the mean\n"
        "     absolute imbalance and the MSE ratio; then summarised over scenarios."
    )
    rows = []
    for (sc,), g in reml.group_by("scenario"):
        rho = spearmanr(
            g["balance_abs_mean"].to_numpy(), g["mse_ratio_tot_true"].to_numpy()
        ).statistic
        rows.append({"scenario": sc, "spearman": rho})
    r = pl.DataFrame(rows)
    print(
        r.select(
            pl.col("spearman").mean().alias("mean"),
            pl.col("spearman").min().alias("min"),
            pl.col("spearman").max().alias("max"),
            (pl.col("spearman") > 0).sum().alias("n positive"),
            pl.len().alias("n"),
        )
    )

    print(
        "\n[S7] Selected variants per scenario: MSE ratio of the total ultimate against raw (standard error)"
    )
    keep = [
        "wh|f|volume|skip0|reml",
        "wh|f|volume|skip1|reml",
        "wh|f|volume|skip2|reml",
        "wh|f|none|skip2|reml",
        "wh|log1|inv_se2|skip0|reml",
        "wh|log1|inv_se2|skip1|reml",
        "wh|log1|none|skip1|reml",
        "wh|log1|volume|skip1|reml",
        "expdecay|skip2",
    ]
    t = s.filter(pl.col("variant").is_in(keep)).with_columns(
        cell=pl.format(
            "{} ({})",
            pl.col("mse_ratio_tot_true").round(2),
            pl.col("mse_ratio_tot_true_se").round(2),
        )
    )
    print(
        t.pivot(on="variant", index="scenario", values="cell")
        .select("scenario", *keep)
        .sort("scenario")
    )

    print(
        "\n[S8] Bias of the total ultimate in % of the ultimate (mean over scenarios; raw first)"
    )
    t = (
        s.filter(pl.col("variant").is_in(["raw", *keep]))
        .group_by("variant")
        .agg(
            (pl.col("bias_tot_true").mean() * 100).alias("mean bias %"),
            (pl.col("bias_tot_true").min() * 100).alias("min"),
            (pl.col("bias_tot_true").max() * 100).alias("max"),
            (pl.col("bias_tot_true").abs() > 2 * pl.col("bias_tot_true_se"))
            .sum()
            .alias("scenarios |bias|>2se"),
        )
    )
    print(t.sort("variant"))


def real_tables(out: Path) -> None:
    print("\n===== REAL DATA: 24 triangles of R ChainLadder =====")
    f = (
        pl.read_parquet(out / "full.parquet")
        .with_columns(
            parts=pl.col("variant").str.split("|"),
        )
        .with_columns(
            kind_v=pl.col("parts").list.get(0),
            scale=pl.col("parts").list.get(1, null_on_oob=True),
            weights=pl.col("parts").list.get(2, null_on_oob=True),
            skip=pl.col("parts").list.get(3, null_on_oob=True),
            lamb_arg=pl.col("parts").list.get(4, null_on_oob=True),
        )
    )
    d = f.filter(pl.col("variant") == "wh|f|volume|skip0|reml")
    print(
        "\n[R0] WhittakerHenderson(lamb='reml', start_dev=None) on the full triangles"
        " (the default at the time of the study)"
    )
    print(
        d.select(
            "triangle",
            "kind",
            "n_factors",
            "lamb",
            "f_first_raw",
            "f_first",
            first_move_pct=pl.col("first_move") * 100,
            reserve_change_pct=pl.col("reserve_change") * 100,
            youngest_ult_pct=pl.col("youngest_ult_change") * 100,
            new_below1="n_below_new",
        )
    )

    wh = f.filter((pl.col("kind_v") == "wh") & (pl.col("lamb_arg") == "reml"))
    print(
        "\n[R1] WH with lamb='reml' on the full triangles, summary over the 24 triangles"
    )
    print(
        wh.group_by("scale", "weights", "skip")
        .agg(
            (pl.col("first_move").abs().median() * 100).alias("median |move f1| %"),
            (pl.col("first_move").abs().max() * 100).alias("max |move f1| %"),
            (pl.col("max_move_first3").max() * 100).alias("max |move| first 3 %"),
            (pl.col("reserve_change").abs().median() * 100).alias(
                "median |d reserve| %"
            ),
            (pl.col("reserve_change").abs().max() * 100).alias("max |d reserve| %"),
            (pl.col("youngest_ult_change").abs().max() * 100).alias(
                "max |d ult youngest| %"
            ),
            (pl.col("n_below_new") > 0).sum().alias("triangles new f<1"),
            pl.col("balance_pct_insample")
            .abs()
            .max()
            .alias("max |imbalance| % in-sample"),
            pl.col("balance_pct_reserve")
            .abs()
            .median()
            .alias("median |imbalance| % reserve"),
            pl.col("balance_pct_reserve")
            .abs()
            .max()
            .alias("max |imbalance| % reserve"),
            (pl.col("lamb") < 1e-3).sum().alias("lamb<1e-3"),
            (pl.col("lamb") > 1e4).sum().alias("lamb>1e4"),
            (~pl.col("done")).sum().alias("not smoothed"),
        )
        .sort("scale", "weights", "skip")
    )

    ex = f.filter(pl.col("kind_v") == "expdecay")
    print("\n[R1b] ExponentialDecay on the full triangles")
    print(
        ex.group_by("variant")
        .agg(
            (pl.col("first_move").abs().max() * 100).alias("max |move f1| %"),
            (pl.col("reserve_change").abs().median() * 100).alias(
                "median |d reserve| %"
            ),
            (pl.col("reserve_change").abs().max() * 100).alias("max |d reserve| %"),
            (~pl.col("done")).sum().alias("not smoothed"),
        )
        .sort("variant")
    )

    print(
        "\n[R5] Fixed lamb on the full triangles (lamb is relative to a mean weight of 1)"
    )
    order = {"reml": 0, "0.1": 1, "1.0": 2, "10.0": 3, "100.0": 4, "1000.0": 5}
    whf = f.filter(
        (pl.col("kind_v") == "wh")
        & pl.col("skip").is_in(["skip0", "skip2"])
        & pl.col("weights").is_in(["volume", "none"])
        & pl.col("scale").is_in(["f", "log1"])
    )
    t = whf.group_by("scale", "weights", "skip", "lamb_arg").agg(
        (pl.col("reserve_change").abs().median() * 100).alias("median |d reserve| %"),
        (pl.col("reserve_change").abs().max() * 100).alias("max |d reserve| %"),
        (pl.col("n_below_new") > 0).sum().alias("triangles new f<1"),
        (pl.col("first_move").abs().max() * 100).alias("max |move f1| %"),
    )
    print(
        t.with_columns(o=pl.col("lamb_arg").replace_strict(order))
        .sort("scale", "weights", "skip", "o")
        .drop("o")
    )

    s = (
        pl.read_csv(out / "backtest_summary.csv")
        .with_columns(parts=pl.col("variant").str.split("|"))
        .with_columns(
            kind_v=pl.col("parts").list.get(0),
            scale=pl.col("parts").list.get(1, null_on_oob=True),
            weights=pl.col("parts").list.get(2, null_on_oob=True),
            skip=pl.col("parts").list.get(3, null_on_oob=True),
            lamb_arg=pl.col("parts").list.get(4, null_on_oob=True),
        )
    )
    for horizon in ("1 period", "3 periods"):
        t = s.filter(
            (pl.col("horizon") == horizon)
            & (pl.col("kind_v") == "wh")
            & (pl.col("lamb_arg") == "reml")
        )
        print(
            f"\n[R2] Backtest, horizon {horizon}, latest test cell per origin, WH with lamb='reml'.\n"
            "     Loss ratio against raw per triangle: geometric mean, t of the mean log ratio, wins-losses, worst triangle.\n"
            "     rel_sq = squared relative error per cell, sq = squared error, gamma = gamma deviance, total = squared relative error of the total per split"
        )
        print(
            t.select(
                "scale",
                "weights",
                "skip",
                "n_triangles",
                "rel_sq_gmean",
                "rel_sq_t",
                pl.format("{}-{}", "rel_sq_wins", "rel_sq_losses").alias("rel_sq w-l"),
                "rel_sq_worst",
                "sq_gmean",
                "sq_t",
                pl.format("{}-{}", "sq_wins", "sq_losses").alias("sq w-l"),
                "gamma_gmean",
                "gamma_t",
                pl.format("{}-{}", "gamma_wins", "gamma_losses").alias("gamma w-l"),
                "total_gmean",
                "total_t",
                pl.format("{}-{}", "total_wins", "total_losses").alias("total w-l"),
            ).sort("scale", "weights", "skip")
        )
    t = s.filter(pl.col("kind_v") == "expdecay")
    print("\n[R2b] Backtest, ExponentialDecay")
    print(
        t.select(
            "horizon",
            "variant",
            "n_triangles",
            "rel_sq_gmean",
            "rel_sq_t",
            pl.format("{}-{}", "rel_sq_wins", "rel_sq_losses").alias("rel_sq w-l"),
            "rel_sq_worst",
            "total_gmean",
            "total_t",
        ).sort("horizon", "variant")
    )

    print(
        "\n[R3] Backtest, fixed lamb, geometric mean of the loss ratio rel_sq against raw (3 periods)"
    )
    t = s.filter((pl.col("horizon") == "3 periods") & (pl.col("kind_v") == "wh"))
    print(
        t.pivot(
            on="lamb_arg", index=["scale", "weights", "skip"], values="rel_sq_gmean"
        )
        .sort("scale", "weights", "skip")
        .select(
            "scale", "weights", "skip", "reml", "0.1", "1.0", "10.0", "100.0", "1000.0"
        )
    )

    tri = pl.read_parquet(out / "backtest_by_triangle.parquet")
    print(
        "\n[R4] How noisy is the backtest? wh|f|volume|skip0|reml against raw per triangle (ratio of rel_sq)"
    )
    d = tri.filter(pl.col("variant") == "wh|f|volume|skip0|reml")
    print(
        d.pivot(on="horizon", index=["triangle", "kind"], values="ratio_rel_sq").sort(
            "kind", "triangle"
        )
    )
    bt = pl.read_parquet(out / "backtest.parquet").filter(~pl.col("failed"))
    r = bt.filter(pl.col("variant") == "raw").select(
        "triangle", "horizon", "split", raw="sum_rel_sq"
    )
    d = (
        bt.filter(pl.col("variant") == "wh|f|volume|skip0|reml")
        .join(r, on=["triangle", "horizon", "split"])
        .with_columns(lr=(pl.col("sum_rel_sq") / pl.col("raw")).log())
    )
    within = d.group_by("triangle", "horizon").agg(
        pl.col("lr").std().alias("sd"), pl.col("lr").mean().alias("m")
    )
    print(
        "     sd of the log loss ratio between splits of the same triangle (median over triangles), and\n"
        "     sd between triangles of the mean log ratio:"
    )
    print(
        within.group_by("horizon").agg(
            pl.col("sd").median().alias("sd within triangle"),
            pl.col("m").std().alias("sd between triangles"),
            pl.col("m").mean().alias("mean log ratio"),
        )
    )


def main() -> None:
    args = paths.parser(__doc__).parse_args()
    out = paths.output_dir(args.smoke)
    with (out / "report.txt").open("w") as fh, contextlib.redirect_stdout(fh):
        sim_tables(out)
        real_tables(out)
    print((out / "report.txt").read_text())


if __name__ == "__main__":
    main()
