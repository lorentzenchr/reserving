"""Steps that turn estimated factors into the final development pattern.

The factors of an estimator pass through a fixed sequence:
estimate -> smooth -> override -> tail. The functions of this module implement
the last three steps. Each takes and returns the frame of factors with the
columns of `ChainLadder.factors_`.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl

from reserving._keys import Keys
from reserving._smoothing import Smoother
from reserving._tail import Curve, Tail
from reserving._utils import (
    aggregate,
    describe_rows,
    group_slices,
    is_real,
    join,
    over,
    to_int,
)
from reserving._validation import cast_keys


def _first_dev(cells: pl.DataFrame, keys: Keys) -> dict[tuple, int]:
    """First development lag of every group, by the values of the group columns."""
    first = aggregate(cells, keys.groups, pl.col(keys.dev).min().alias("_first"))
    return {tuple(row[:-1]): int(row[-1]) for row in first.iter_rows()}


def apply_smoother(
    factors: pl.DataFrame,
    smoother: Smoother,
    keys: Keys,
    *,
    cells: pl.DataFrame,
    origin_length: int,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Smooth the estimated factors of every group separately.

    A smoother with the method `smooth_with_details` is told the first
    development lag of the group and `origin_length`, e.g. to decide where
    smoothing starts. A smoother that only has `smooth` gets the factors alone.

    Returns
    -------
    factors : polars.DataFrame
        The factors with the columns `f_smooth`, `f` and `source` updated.
    details : polars.DataFrame
        One row per group with the group columns and what the smoother
        estimated, e.g. the penalty chosen by REML. A smoother that only has
        the method `smooth` gives no further columns.
    """
    factors = factors.sort(keys.lag)
    first_dev = _first_dev(cells, keys)
    dev = factors[keys.dev].to_numpy()
    f_raw = factors["f_raw"].to_numpy()
    volume = factors["volume"].to_numpy()
    smoothed = np.full(factors.height, np.nan)
    with_details = getattr(smoother, "smooth_with_details", None)
    details = []
    # Warnings of the smoother are collected and reported once, with the group.
    noted: list[tuple[dict, str]] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for group, rows in group_slices(factors, keys.groups):
            n_before = len(caught)
            estimated: dict[str, float] = {}
            try:
                if callable(with_details):
                    smoothed[rows], estimated = with_details(
                        dev[rows],
                        f_raw[rows],
                        volume[rows],
                        first_dev=first_dev[tuple(group.values())],
                        origin_length=origin_length,
                    )
                else:
                    smoothed[rows] = smoother.smooth(
                        dev[rows], f_raw[rows], volume[rows]
                    )
            except ValueError as exc:
                where = f" for group {group}" if group else ""
                msg = f"Smoothing the development factors failed{where}: {exc}"
                raise ValueError(msg) from exc
            # NaN marks a factor that is not smoothed.
            result = smoothed[rows]
            if not (np.isnan(result) | ((result > 0) & np.isfinite(result))).all():
                where = f" for group {group}" if group else ""
                msg = (
                    "The smoother returned development factors that are not "
                    f"positive and finite{where}. Such a factor cannot develop "
                    "claims. Smooth less, e.g. with a smaller lamb."
                )
                raise ValueError(msg)
            details.append({**group, **estimated})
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
        # Called by the method that fits the pattern, which fit calls.
        warnings.warn(f"{message}{where}{more}", UserWarning, stacklevel=4)
    factors = factors.with_columns(
        f_smooth=pl.Series(smoothed, dtype=pl.Float64).fill_nan(None)
    ).with_columns(
        f=pl.coalesce("f_smooth", "f_raw"),
        source=pl.when(pl.col("f_smooth").is_not_null())
        .then(pl.lit("smoothed"))
        .otherwise("source"),
    )
    group_schema = {g: factors.schema[g] for g in keys.groups}
    names = dict.fromkeys(name for row in details for name in row)
    estimated_schema = dict.fromkeys(
        [name for name in names if name not in group_schema], pl.Float64()
    )
    return factors, pl.DataFrame(
        details, schema={**group_schema, **estimated_schema}
    ).fill_nan(None)


def check_overrides(
    overrides: pl.DataFrame, keys: Keys, cells: pl.DataFrame
) -> pl.DataFrame:
    """Validate the user-given factors and bring them into normal form.

    Parameters
    ----------
    overrides : polars.DataFrame
        Frame with the lag column and `f`, optionally `sigma`, `se` and group
        columns. Other columns are ignored, so that the `factors_` of another
        estimator can be passed. Overrides without group columns apply to all
        groups.
    keys : Keys
        Names of the key columns.
    cells : polars.DataFrame
        The training cells. They define the groups and the types of the key
        columns.

    Returns
    -------
    polars.DataFrame
        One row per group of the training data and development lag with a given
        factor, with the group columns, the lag column and the columns `_f`,
        `_sigma` and `_se`.

    Notes
    -----
    Lags beyond the last observed lag extend the development. They have to
    continue it without a gap: a lag far away, e.g. by a typing error, would
    otherwise define a huge and mostly empty development.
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
        {c: cells.schema[c] for c in on},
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
    overrides = overrides.select(*keys.lag, "_f", "_sigma", "_se")
    _check_extension(overrides, keys, cells)
    return overrides


def apply_overrides(
    factors: pl.DataFrame, overrides: pl.DataFrame, keys: Keys
) -> pl.DataFrame:
    """Replace or add factors by the user-given ones.

    Parameters
    ----------
    factors : polars.DataFrame
        Factors after estimation and smoothing.
    overrides : polars.DataFrame
        The given factors as returned by `check_overrides`.
    keys : Keys
        Names of the key columns.

    Notes
    -----
    An overridden factor takes `sigma` and `se` from the overrides as well, and
    has none if they are not given. The estimated values describe the estimated
    factor, not the one that replaces it.
    """
    is_override = pl.col("_f").is_not_null()
    return (
        factors.join(overrides, on=keys.lag, how="full", coalesce=True)
        .with_columns(
            n_links=pl.col("n_links").fill_null(0),
            f=pl.coalesce("_f", "f"),
            sigma=pl.when(is_override).then("_sigma").otherwise("sigma"),
            se=pl.when(is_override).then("_se").otherwise("se"),
            source=pl.when(is_override).then(pl.lit("override")).otherwise("source"),
        )
        .select(factors.columns)
        .sort(keys.lag)
    )


def _check_extension(overrides: pl.DataFrame, keys: Keys, cells: pl.DataFrame) -> None:
    """Raise if given factors beyond the last observed lag leave a gap.

    Estimated factors never go beyond the last observed lag, so the given
    ones alone decide.
    """
    ends = aggregate(cells, keys.groups, pl.col(keys.dev).max().alias("_end"))
    beyond = (
        join(overrides, ends, on=keys.groups)
        .with_columns(pl.col(keys.dev).cast(pl.Int64), pl.col("_end").cast(pl.Int64))
        .filter(pl.col(keys.dev) > pl.col("_end"))
        .sort(keys.lag)
        # The n-th lag beyond the end must be the lag end + n.
        .with_columns(
            _expected=pl.col("_end") + 1 + over(pl.int_range(pl.len()), keys.groups)
        )
        .filter(pl.col(keys.dev) != pl.col("_expected"))
    )
    if beyond.height == 0:
        return
    first = aggregate(
        beyond,
        keys.groups,
        pl.col("_end").first().alias("last_dev"),
        pl.col("_expected").first().alias("expected_dev"),
        pl.col(keys.dev).first(),
    )
    msg = (
        "factors extends the development beyond the last observed lag "
        "('last_dev'), but not without a gap: there is no factor for the lag "
        f"'expected_dev' before the lag {keys.dev!r}:{describe_rows(first)}"
    )
    raise ValueError(msg)


def check_no_second_tail(overrides: pl.DataFrame) -> None:
    """Raise if `overrides` already holds a tail factor and a tail is given too.

    The `factors_` of an estimator with a tail contains the tail as one more
    lag. Passed on as `factors` together with `tail`, both would be applied.
    """
    if "source" not in overrides.columns or "f" not in overrides.columns:
        return
    try:
        tails = overrides.filter(
            (pl.col("source") == "tail") & pl.col("f").is_not_null()
        )
    except pl.exceptions.PolarsError:  # a column `source` of another kind
        return
    if tails.height > 0:
        msg = (
            "factors already contains a tail factor, i.e. rows with source = "
            "'tail', and the parameter tail is set as well. Both would be "
            "applied. Either remove these rows, e.g. with "
            "factors.filter(pl.col('source') != 'tail'), or set tail=None."
        )
        raise ValueError(msg)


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

    if is_real(tail.factor):
        ends = ends.with_columns(f=pl.lit(float(tail.factor)))  # type: ignore[arg-type]
    else:
        curve: Curve = tail.factor  # type: ignore[assignment]
        ends = _estimate_tail(ends, with_factor, curve, keys)

    def float_or_null(value: float | None) -> pl.Expr:
        return pl.lit(None if value is None else float(value), dtype=pl.Float64)

    dev_dtype = factors.schema[keys.dev]
    tail_dev = pl.col("_end").cast(pl.Int64) + 1
    if ends.select(tail_dev.cast(dev_dtype, strict=False).is_null().any()).item():
        msg = (
            f"The tail factor needs the development lag {to_int(ends['_end'].max()) + 1}, "
            f"which does not fit into the type {dev_dtype} of column {keys.dev!r}. "
            "Please convert the column to a larger integer type."
        )
        raise ValueError(msg)
    rows = ends.select(
        *keys.groups,
        tail_dev.cast(dev_dtype).alias(keys.dev),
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
    ends: pl.DataFrame, factors: pl.DataFrame, curve: Curve, keys: Keys
) -> pl.DataFrame:
    """Add the column `f` with the tail factor estimated by a curve per group."""
    factors = factors.sort(keys.lag)
    dev = factors[keys.dev].to_numpy()
    f = factors["f"].to_numpy()
    estimates = []
    for group, rows in group_slices(factors, keys.groups):
        try:
            value = curve.tail_factor(dev[rows], f[rows])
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
