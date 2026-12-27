"""Steps that turn estimated factors into the final development pattern.

The factors of an estimator pass through a fixed sequence:
estimate -> smooth -> override -> tail. The functions of this module implement
the last three steps. Each takes and returns the frame of factors with the
columns of `ChainLadder.factors_`.
"""

from __future__ import annotations

import warnings
from numbers import Real

import numpy as np
import polars as pl

from reserving._keys import Keys
from reserving._tail import Tail
from reserving._utils import aggregate, describe_rows, group_slices, join
from reserving._validation import cast_keys


def apply_smoother(factors: pl.DataFrame, smoother, keys: Keys) -> pl.DataFrame:
    """Smooth the estimated factors of every group separately."""
    factors = factors.sort(keys.lag)
    dev = factors[keys.dev].to_numpy()
    f_raw = factors["f_raw"].to_numpy()
    volume = factors["volume"].to_numpy()
    smoothed = np.full(factors.height, np.nan)
    # Warnings of the smoother are collected and reported once, with the group.
    noted: list[tuple[dict, str]] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for group, rows in group_slices(factors, keys.groups):
            n_before = len(caught)
            try:
                smoothed[rows] = smoother.smooth(dev[rows], f_raw[rows], volume[rows])
            except ValueError as exc:
                where = f" for group {group}" if group else ""
                msg = f"Smoothing the development factors failed{where}: {exc}"
                raise ValueError(msg) from exc
            noted.extend((group, str(w.message)) for w in caught[n_before:])
    if noted:
        group, message = noted[0]
        where = f" For group {group}." if group else ""
        more = (
            f" There are {len(noted) - 1} more warnings of this kind for other "
            "groups or lags."
            if len(noted) > 1
            else ""
        )
        warnings.warn(f"{message}{where}{more}", UserWarning, stacklevel=3)
    return factors.with_columns(
        f_smooth=pl.Series(smoothed, dtype=pl.Float64).fill_nan(None)
    ).with_columns(
        f=pl.coalesce("f_smooth", "f_raw"),
        source=pl.when(pl.col("f_smooth").is_not_null())
        .then(pl.lit("smoothed"))
        .otherwise("source"),
    )


def apply_overrides(
    factors: pl.DataFrame, overrides: pl.DataFrame, keys: Keys, cells: pl.DataFrame
) -> pl.DataFrame:
    """Replace or add factors by the user-given ones.

    Parameters
    ----------
    factors : polars.DataFrame
        Factors after estimation and smoothing.
    overrides : polars.DataFrame
        Frame with the lag column and `f`, optionally `sigma`, `se` and group
        columns. Other columns are ignored, so that the `factors_` of another
        estimator can be passed. Overrides without group columns apply to all
        groups.
    keys : Keys
        Names of the key columns.
    cells : polars.DataFrame
        The training cells. They define the groups.
    """
    missing = [c for c in (keys.dev, "f") if c not in overrides.columns]
    if missing:
        msg = (
            f"factors is missing the columns {missing}. It needs the development "
            f"lag {keys.dev!r} and the factor 'f', optionally 'sigma', 'se' and "
            f"the group columns {keys.groups}. It has {overrides.columns}."
        )
        raise ValueError(msg)
    on_groups = [g for g in keys.groups if g in overrides.columns]
    on = [*on_groups, keys.dev]
    # Key columns are only converted if no value can change: a lag of 2.5 must
    # not become the lag 2.
    converted_keys = cast_keys(
        overrides,
        {c: factors.schema[c] for c in on},
        name="factors",
        reference="the training data",
    )
    try:
        values = overrides.select(
            pl.col(c).cast(pl.Float64).alias(f"_{c}")
            if c in overrides.columns
            else pl.lit(None, dtype=pl.Float64).alias(f"_{c}")
            for c in ("f", "sigma", "se")
        )
    except pl.exceptions.PolarsError as exc:
        msg = "The columns 'f', 'sigma' and 'se' of factors must be numeric."
        raise TypeError(msg) from exc
    overrides = pl.concat([converted_keys, values], how="horizontal").filter(
        pl.col("_f").is_not_null()
    )

    invalid = overrides.filter(
        ~(pl.col("_f").is_finite() & (pl.col("_f") > 0))
        | (pl.col("_sigma") < 0)
        | pl.col("_sigma").is_nan()
        | (pl.col("_se") < 0)
        | pl.col("_se").is_nan()
        | pl.any_horizontal(pl.col(on).is_null())
    )
    if invalid.height > 0:
        msg = (
            "factors must have positive finite values in 'f', non-negative values "
            "in 'sigma' and 'se', and no null in the key columns. Invalid rows:"
            f"{describe_rows(invalid)}"
        )
        raise ValueError(msg)
    duplicates = overrides.filter(pl.struct(on).is_duplicated())
    if duplicates.height > 0:
        msg = (
            f"factors has several rows for the same {on}:"
            f"{describe_rows(duplicates.sort(on))}"
        )
        raise ValueError(msg)

    if keys.groups:
        # Overrides without (some) group columns apply to all groups.
        groups = cells.select(keys.groups).unique()
        overrides = join(groups, overrides, on=on_groups, how="inner")
    return (
        factors.join(overrides, on=keys.lag, how="full", coalesce=True)
        .with_columns(
            n_links=pl.col("n_links").fill_null(0),
            f=pl.coalesce("_f", "f"),
            sigma=pl.coalesce("_sigma", "sigma"),
            se=pl.coalesce("_se", "se"),
            source=pl.when(pl.col("_f").is_not_null())
            .then(pl.lit("override"))
            .otherwise("source"),
        )
        .select(factors.columns)
        .sort(keys.lag)
    )


def append_tail(
    factors: pl.DataFrame, tail: Tail, keys: Keys, cells: pl.DataFrame
) -> pl.DataFrame:
    """Append the tail factor as one more development lag per group.

    The tail follows the last lag of a group, which is the later of its last
    observed lag and its last lag with a factor.
    """
    ends = aggregate(cells, keys.groups, pl.col(keys.dev).max().alias("_end"))
    with_factor = factors.filter(pl.col("f").is_not_null())
    if with_factor.height > 0:
        factor_ends = aggregate(
            with_factor, keys.groups, pl.col(keys.dev).max().alias("_factor_end")
        )
        ends = join(ends, factor_ends, on=keys.groups).with_columns(
            _end=pl.max_horizontal("_end", "_factor_end")
        )

    if isinstance(tail.factor, Real):
        ends = ends.with_columns(f=pl.lit(float(tail.factor)))
    else:
        ends = _estimate_tail(ends, with_factor, tail, keys)

    def float_or_null(value) -> pl.Expr:
        return pl.lit(None if value is None else float(value), dtype=pl.Float64)

    rows = ends.select(
        *keys.groups,
        (pl.col("_end").cast(pl.Int64) + 1)
        .cast(factors.schema[keys.dev])
        .alias(keys.dev),
        n_links=pl.lit(0, dtype=pl.Int64),
        volume=float_or_null(None),
        f_raw=float_or_null(None),
        f_smooth=float_or_null(None),
        f=pl.col("f"),
        sigma=float_or_null(tail.sigma),
        se=float_or_null(tail.se),
        source=pl.lit("tail"),
    )
    return pl.concat([factors, rows.select(factors.columns)]).sort(keys.lag)


def _estimate_tail(
    ends: pl.DataFrame, factors: pl.DataFrame, tail: Tail, keys: Keys
) -> pl.DataFrame:
    """Add the column `f` with the tail factor estimated by a curve per group."""
    factors = factors.sort(keys.lag)
    dev = factors[keys.dev].to_numpy()
    f = factors["f"].to_numpy()
    estimates = []
    for group, rows in group_slices(factors, keys.groups):
        try:
            value = tail.factor.tail_factor(dev[rows], f[rows])
        except ValueError as exc:
            where = f" for group {group}" if group else ""
            msg = f"Estimating the tail factor failed{where}: {exc}"
            raise ValueError(msg) from exc
        estimates.append({**group, "f": float(value)})
    schema = {g: factors.schema[g] for g in keys.groups}
    estimated = pl.DataFrame(estimates, schema={**schema, "f": pl.Float64()})
    ends = join(ends, estimated, on=keys.groups)
    without = ends.filter(pl.col("f").is_null())
    if without.height > 0:
        msg = (
            "A tail factor cannot be estimated for groups without any development "
            f"factor:{describe_rows(without.select(keys.groups))}"
        )
        raise ValueError(msg)
    return ends
