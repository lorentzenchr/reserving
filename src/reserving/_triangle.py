"""Helper functions for triangles in long format."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

from reserving._keys import Keys, make_keys
from reserving._utils import describe_rows
from reserving._validation import check_cells, check_key_columns


def _checked_keys(
    df: pl.DataFrame,
    origin: str,
    dev: str,
    group_by: str | Sequence[str] | None,
    value: str,
) -> Keys:
    keys = make_keys(origin, dev, group_by)
    check_key_columns(df, keys, name="df")
    check_cells(df, keys, name="df")
    if value not in df.columns:
        msg = f"df is missing the column {value!r}. It has {df.columns}."
        raise ValueError(msg)
    if not df.schema[value].is_numeric():
        msg = f"Column {value!r} must be numeric, got dtype {df.schema[value]}."
        raise TypeError(msg)
    return keys


def to_wide(
    df: pl.DataFrame,
    value: str,
    *,
    origin: str = "origin",
    dev: str = "dev",
    group_by: str | Sequence[str] | None = None,
) -> pl.DataFrame:
    """Pivot a long triangle to the familiar wide form.

    Parameters
    ----------
    df : polars.DataFrame
        Triangle in long format with one row per cell.
    value : str
        Column with the values to show.
    origin : str, default="origin"
        Column with the origin period.
    dev : str, default="dev"
        Column with the development lag.
    group_by : str, list of str or None, default=None
        Columns that identify independent triangles.

    Returns
    -------
    polars.DataFrame
        One row per origin period and one column per development lag, sorted by
        group and origin. The lag columns are named by the lag.

    See Also
    --------
    to_long : The inverse operation.

    Examples
    --------
    >>> import polars as pl
    >>> import reserving as rs
    >>> df = pl.DataFrame(
    ...     {"origin": [1, 1, 2], "dev": [1, 2, 1], "paid": [10.0, 15.0, 12.0]}
    ... )
    >>> rs.to_wide(df, "paid")
    shape: (2, 3)
    ┌────────┬──────┬──────┐
    │ origin ┆ 1    ┆ 2    │
    │ ---    ┆ ---  ┆ ---  │
    │ i64    ┆ f64  ┆ f64  │
    ╞════════╪══════╪══════╡
    │ 1      ┆ 10.0 ┆ 15.0 │
    │ 2      ┆ 12.0 ┆ null │
    └────────┴──────┴──────┘
    """
    keys = _checked_keys(df, origin, dev, group_by, value)
    lags = df[keys.dev].unique().sort().to_list()
    return (
        df.sort(keys.cell)
        .pivot(on=keys.dev, index=keys.series, values=value)
        .select(*keys.series, *[str(lag) for lag in lags])
    )


def to_long(
    df: pl.DataFrame,
    *,
    origin: str = "origin",
    dev: str = "dev",
    value: str = "value",
    group_by: str | Sequence[str] | None = None,
) -> pl.DataFrame:
    """Unpivot a wide triangle to long format.

    Every column that is not `origin` or in `group_by` is taken as a development
    lag. Its name must be an integer, e.g. ``"1"``. Empty cells (null) before
    the first and after the last value of an origin period are dropped: they
    are no cells of the triangle. A null in between is kept. It is a cell
    whose value is unknown, see [`ChainLadder`][reserving.ChainLadder]. A
    value on the latest diagonal that is unknown cannot be told from a future
    cell and is dropped as well.

    Parameters
    ----------
    df : polars.DataFrame
        Triangle in wide format: one row per origin period and one column per
        development lag.
    origin : str, default="origin"
        Column with the origin period.
    dev : str, default="dev"
        Name of the new column with the development lag.
    value : str, default="value"
        Name of the new column with the values.
    group_by : str, list of str or None, default=None
        Columns that identify independent triangles.

    Returns
    -------
    polars.DataFrame
        One row per cell, sorted by group, origin and lag.

    See Also
    --------
    to_wide : The inverse operation.

    Examples
    --------
    >>> import polars as pl
    >>> import reserving as rs
    >>> wide = pl.DataFrame({"origin": [1, 2], "1": [10.0, 12.0], "2": [15.0, None]})
    >>> rs.to_long(wide, value="paid")
    shape: (3, 3)
    ┌────────┬─────┬──────┐
    │ origin ┆ dev ┆ paid │
    │ ---    ┆ --- ┆ ---  │
    │ i64    ┆ i64 ┆ f64  │
    ╞════════╪═════╪══════╡
    │ 1      ┆ 1   ┆ 10.0 │
    │ 1      ┆ 2   ┆ 15.0 │
    │ 2      ┆ 1   ┆ 12.0 │
    └────────┴─────┴──────┘
    """
    keys = make_keys(origin, dev, group_by)
    if not isinstance(df, pl.DataFrame):
        msg = f"df must be a polars.DataFrame, got {type(df).__name__}."
        raise TypeError(msg)
    missing = [c for c in keys.series if c not in df.columns]
    if missing:
        msg = f"df is missing the columns {missing}. It has {df.columns}."
        raise ValueError(msg)
    lag_columns = [c for c in df.columns if c not in keys.series]
    try:
        [int(c) for c in lag_columns]
    except ValueError as exc:
        msg = (
            "All columns except origin and group_by must be development lags with "
            f"integer names, got {lag_columns}."
        )
        raise ValueError(msg) from exc
    known = pl.col(value).is_not_null()
    long = (
        df.unpivot(
            on=lag_columns, index=keys.series, variable_name=keys.dev, value_name=value
        )
        .with_columns(pl.col(keys.dev).cast(pl.Int64))
        .filter(
            pl.col(keys.dev).is_between(
                pl.when(known).then(keys.dev).min().over(keys.series),
                pl.when(known).then(keys.dev).max().over(keys.series),
            )
        )
        .sort(keys.cell)
    )
    check_key_columns(long, keys, name="df")
    check_cells(long, keys, name="df")
    return long


def link_ratios(
    df: pl.DataFrame,
    value: str,
    *,
    origin: str = "origin",
    dev: str = "dev",
    group_by: str | Sequence[str] | None = None,
) -> pl.DataFrame:
    """Add the previous value and the link ratio of every cell.

    The link ratio of a cell is its cumulative value divided by the cumulative
    value of the same origin period at the previous development lag. It is also
    called age-to-age factor or individual development factor.

    Parameters
    ----------
    df : polars.DataFrame
        Triangle in long format with one row per cell.
    value : str
        Column with the cumulative claims.
    origin : str, default="origin"
        Column with the origin period.
    dev : str, default="dev"
        Column with the development lag.
    group_by : str, list of str or None, default=None
        Columns that identify independent triangles.

    Returns
    -------
    polars.DataFrame
        `df` in unchanged row order with the two additional columns `previous`
        and `link_ratio`. Both are null for the first lag of an origin period.

    Examples
    --------
    >>> import polars as pl
    >>> import reserving as rs
    >>> df = pl.DataFrame(
    ...     {"origin": [1, 1, 2], "dev": [1, 2, 1], "paid": [10.0, 15.0, 12.0]}
    ... )
    >>> rs.link_ratios(df, "paid")
    shape: (3, 5)
    ┌────────┬─────┬──────┬──────────┬────────────┐
    │ origin ┆ dev ┆ paid ┆ previous ┆ link_ratio │
    │ ---    ┆ --- ┆ ---  ┆ ---      ┆ ---        │
    │ i64    ┆ i64 ┆ f64  ┆ f64      ┆ f64        │
    ╞════════╪═════╪══════╪══════════╪════════════╡
    │ 1      ┆ 1   ┆ 10.0 ┆ null     ┆ null       │
    │ 1      ┆ 2   ┆ 15.0 ┆ 10.0     ┆ 1.5        │
    │ 2      ┆ 1   ┆ 12.0 ┆ null     ┆ null       │
    └────────┴─────┴──────┴──────────┴────────────┘
    """
    keys = _checked_keys(df, origin, dev, group_by, value)
    previous = pl.col(value).shift(1).over(keys.series, order_by=keys.dev)
    return df.with_columns(previous=previous).with_columns(
        link_ratio=pl.col(value) / pl.col("previous")
    )


def to_cumulative(
    df: pl.DataFrame,
    value: str,
    *,
    origin: str = "origin",
    dev: str = "dev",
    group_by: str | Sequence[str] | None = None,
) -> pl.DataFrame:
    """Convert incremental claims to cumulative claims.

    An increment of null is refused: one increment that is unknown leaves all
    later cumulative values of its origin period unknown, and null often
    stands for a period without claims instead, i.e. for zero.

    Parameters
    ----------
    df : polars.DataFrame
        Triangle in long format with one row per cell.
    value : str
        Column with the incremental claims. It is replaced by the cumulative
        claims.
    origin : str, default="origin"
        Column with the origin period.
    dev : str, default="dev"
        Column with the development lag.
    group_by : str, list of str or None, default=None
        Columns that identify independent triangles.

    Returns
    -------
    polars.DataFrame
        `df` in unchanged row order with cumulative claims in column `value`.

    See Also
    --------
    to_incremental : The inverse operation.

    Examples
    --------
    >>> import polars as pl
    >>> import reserving as rs
    >>> df = pl.DataFrame(
    ...     {"origin": [1, 1, 2], "dev": [1, 2, 1], "paid": [10.0, 5.0, 12.0]}
    ... )
    >>> rs.to_cumulative(df, "paid")["paid"].to_list()
    [10.0, 15.0, 12.0]
    """
    keys = _checked_keys(df, origin, dev, group_by, value)
    unknown = df.filter(pl.col(value).is_null()).select(keys.cell).sort(keys.cell)
    if unknown.height > 0:
        msg = (
            f"Column {value!r} contains null. An increment that is unknown leaves "
            "all later cumulative values of its origin period unknown. If null "
            "stands for a period without claims, replace it by zero first, e.g. "
            f"with fill_null(0):{describe_rows(unknown)}"
        )
        raise ValueError(msg)
    return df.with_columns(pl.col(value).cum_sum().over(keys.series, order_by=keys.dev))


def to_incremental(
    df: pl.DataFrame,
    value: str,
    *,
    origin: str = "origin",
    dev: str = "dev",
    group_by: str | Sequence[str] | None = None,
) -> pl.DataFrame:
    """Convert cumulative claims to incremental claims.

    The increment of the first development lag of an origin period is its
    cumulative value. A cumulative value of null, i.e. one that is unknown,
    leaves the increment of its cell and of the next one unknown.

    Parameters
    ----------
    df : polars.DataFrame
        Triangle in long format with one row per cell.
    value : str
        Column with the cumulative claims. It is replaced by the incremental
        claims.
    origin : str, default="origin"
        Column with the origin period.
    dev : str, default="dev"
        Column with the development lag.
    group_by : str, list of str or None, default=None
        Columns that identify independent triangles.

    Returns
    -------
    polars.DataFrame
        `df` in unchanged row order with incremental claims in column `value`.
        A column of unsigned integers, e.g. claim counts, becomes Int64, because
        increments can be negative.

    See Also
    --------
    to_cumulative : The inverse operation.

    Examples
    --------
    >>> import polars as pl
    >>> import reserving as rs
    >>> df = pl.DataFrame(
    ...     {"origin": [1, 1, 2], "dev": [1, 2, 1], "paid": [10.0, 15.0, 12.0]}
    ... )
    >>> rs.to_incremental(df, "paid")["paid"].to_list()
    [10.0, 5.0, 12.0]
    """
    keys = _checked_keys(df, origin, dev, group_by, value)
    cumulative = pl.col(value)
    if df.schema[value].is_unsigned_integer():
        # Increments can be negative, which unsigned integers cannot hold.
        cumulative = cumulative.cast(pl.Int64)
    previous = cumulative.shift(1).over(keys.series, order_by=keys.dev)
    is_first = pl.col(keys.dev).shift(1).over(keys.series, order_by=keys.dev).is_null()
    return df.with_columns(
        pl.when(is_first).then(cumulative).otherwise(cumulative - previous).alias(value)
    )
