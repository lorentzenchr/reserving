"""Input validation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl

from reserving._keys import Keys, make_keys
from reserving._utils import describe_rows


def check_key_columns(df: pl.DataFrame, keys: Keys, *, name: str = "X") -> None:
    """Check type, presence, dtype and completeness of the key columns."""
    if not isinstance(df, pl.DataFrame):
        msg = f"{name} must be a polars.DataFrame, got {type(df).__name__}."
        raise TypeError(msg)
    missing = [c for c in keys.cell if c not in df.columns]
    if missing:
        msg = f"{name} is missing the columns {missing}. It has {df.columns}."
        raise ValueError(msg)
    for column in (keys.origin, keys.dev):
        if not df.schema[column].is_integer():
            msg = (
                f"Column {column!r} of {name} must have an integer dtype, got "
                f"{df.schema[column]}. Dates and other types have to be converted "
                "to integer indices first."
            )
            raise TypeError(msg)
    nulls = df.select(keys.cell).null_count().row(0)
    with_nulls = [c for c, n in zip(keys.cell, nulls) if n > 0]
    if with_nulls:
        msg = f"The key columns {with_nulls} of {name} contain null values."
        raise ValueError(msg)


def check_cells(df: pl.DataFrame, keys: Keys, *, name: str = "X") -> None:
    """Check that the rows of `df` form valid triangles.

    Every cell may appear only once and the development lags of an origin
    period must be consecutive integers.
    """
    duplicates = df.select(keys.cell).filter(pl.struct(keys.cell).is_duplicated())
    if duplicates.height > 0:
        msg = (
            f"{name} contains duplicate cells, i.e. several rows with the same "
            f"{keys.cell}:{describe_rows(duplicates.unique().sort(keys.cell))}"
        )
        raise ValueError(msg)
    gaps = (
        df.select(keys.cell)
        .sort(keys.cell)
        .with_columns(
            previous=pl.col(keys.dev).shift(1).over(keys.series),
        )
        # Int64, because unsigned or small integer types could overflow.
        .filter(
            pl.col(keys.dev).cast(pl.Int64) != pl.col("previous").cast(pl.Int64) + 1
        )
    )
    if gaps.height > 0:
        msg = (
            f"The development lags in column {keys.dev!r} of {name} must be "
            "consecutive integers within each origin period. Gaps before the "
            f"following cells ('previous' is the lag before):{describe_rows(gaps)}"
        )
        raise ValueError(msg)


def as_float_series(values, *, name: str, length: int) -> pl.Series:
    """Convert a 1d array-like to a finite Float64 polars Series."""
    try:
        if isinstance(values, pl.Series):
            series = values.rename(name)
        else:
            series = pl.Series(name, np.asarray(values))
    except Exception as exc:
        msg = f"{name} could not be converted to a one-dimensional array."
        raise TypeError(msg) from exc
    if not (series.dtype.is_numeric() or series.dtype == pl.Boolean):
        msg = f"{name} must be numeric, got dtype {series.dtype}."
        raise TypeError(msg)
    if series.len() != length:
        msg = f"{name} has {series.len()} elements, but X has {length} rows."
        raise ValueError(msg)
    series = series.cast(pl.Float64)
    if series.null_count() > 0 or not series.is_finite().all():
        msg = f"{name} must not contain null, NaN or infinite values."
        raise ValueError(msg)
    return series


def validate_triangle(
    df: pl.DataFrame,
    *,
    origin: str = "origin",
    dev: str = "dev",
    group_by: str | Sequence[str] | None = None,
    value: str | None = None,
) -> None:
    """Check that a long frame is a valid triangle, and raise otherwise.

    This is the validation that estimators run in `fit`. Calling it directly
    gives early errors, e.g. right after loading data.

    The following rules are checked:

    - The key columns exist, have no null values, and `origin` and `dev` have an
      integer dtype.
    - Every cell (group, origin, dev) appears only once.
    - Within each origin period, the development lags are consecutive integers.
    - If `value` is given: the column is numeric and has no null, NaN or infinite
      values.

    Parameters
    ----------
    df : polars.DataFrame
        Triangle in long format with one row per cell.
    origin : str, default="origin"
        Column with the origin period, e.g. the accident year, as integer.
    dev : str, default="dev"
        Column with the development lag as integer.
    group_by : str, list of str or None, default=None
        Columns that identify independent triangles, e.g. the line of business.
    value : str or None, default=None
        Column with the claims to validate as well.

    Raises
    ------
    TypeError
        If a column has the wrong type.
    ValueError
        If a rule is violated. The message names the offending cells.

    Examples
    --------
    >>> import polars as pl
    >>> import reserving as rs
    >>> df = pl.DataFrame({"origin": [2020, 2020], "dev": [1, 3], "paid": [10.0, 30.0]})
    >>> rs.validate_triangle(df, value="paid")
    Traceback (most recent call last):
    ...
    ValueError: The development lags in column 'dev' of df must be consecutive ...
    """
    keys = make_keys(origin, dev, group_by)
    check_key_columns(df, keys, name="df")
    check_cells(df, keys, name="df")
    if value is not None:
        if value not in df.columns:
            msg = f"df is missing the column {value!r}. It has {df.columns}."
            raise ValueError(msg)
        as_float_series(df[value], name=value, length=df.height)
