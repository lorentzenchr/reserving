"""Input validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral

import numpy as np
import polars as pl

from reserving._keys import Keys, calendar_position, make_keys
from reserving._utils import describe_rows, over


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


def check_cells(
    df: pl.DataFrame, keys: Keys, *, name: str = "X", duplicate_hint: str = ""
) -> None:
    """Check that the rows of `df` form valid triangles.

    Every cell may appear only once and the development lags of an origin
    period must be consecutive integers. `duplicate_hint` is appended to the
    error message for duplicate cells.
    """
    duplicates = df.select(keys.cell).filter(pl.struct(keys.cell).is_duplicated())
    if duplicates.height > 0:
        msg = (
            f"{name} contains duplicate cells, i.e. several rows with the same "
            f"{keys.cell}:{describe_rows(duplicates.unique().sort(keys.cell))}"
            f"{duplicate_hint}"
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


def check_origin_length(origin_length: object) -> None:
    """Raise if `origin_length` is not a positive integer."""
    if (
        isinstance(origin_length, bool)
        or not isinstance(origin_length, Integral)
        or origin_length < 1
    ):
        msg = f"origin_length must be a positive integer, got {origin_length!r}."
        raise ValueError(msg)


def check_diagonals(
    df: pl.DataFrame, keys: Keys, *, origin_length: int, name: str = "X"
) -> None:
    """Check that the origin periods of every group end on the same diagonal.

    A triangle is the state of the claims at one valuation date. The latest
    cell of every origin period therefore lies on the latest diagonal of its
    group. The only exception are origin periods that have reached the last
    development lag of their group and are not followed any longer.

    An origin period that ends earlier would be projected as if it were
    younger than it is. The check cannot see a missing latest cell of an origin
    period that is at the last development lag: such an origin period looks the
    same as one that is not followed any longer. Typical causes are rows that are missing for periods
    without claims, and origin periods that are not coded as a consecutive
    index, e.g. the quarter 20244 followed by 20251.
    """
    position = calendar_position(keys, origin_length)
    ends = (
        df.select(*keys.cell, _position=position)
        .group_by(keys.series)
        .agg(
            pl.col(keys.dev).cast(pl.Int64).max(),
            pl.col("_position").max(),
        )
        .with_columns(
            _last_dev=over(pl.col(keys.dev).max(), keys.groups),
            _latest=over(pl.col("_position").max(), keys.groups),
        )
        .filter(
            (pl.col("_position") < pl.col("_latest"))
            & (pl.col(keys.dev) < pl.col("_last_dev"))
        )
        .select(
            *keys.series,
            pl.col(keys.dev).alias("last_dev"),
            (pl.col(keys.dev) + pl.col("_latest") - pl.col("_position")).alias(
                "expected_dev"
            ),
        )
        .sort(keys.series)
    )
    if ends.height == 0:
        return
    msg = (
        f"The origin periods of {name} must all be observed up to the latest "
        "diagonal, i.e. up to the same valuation date, unless they have reached "
        "the last development lag. The following origin periods end earlier, at "
        "'last_dev' instead of 'expected_dev':"
        f"{describe_rows(ends)}\n"
        "Possible causes:\n"
        "  - Rows are missing, e.g. for periods without claims. Cumulative claims "
        "need a row for every lag up to the valuation date, with the previous "
        "value repeated.\n"
        f"  - Column {keys.origin!r} is not a consecutive index of origin "
        "periods. For example, the quarters 20244 and 20251 are 7 apart instead "
        "of 1.\n"
        f"  - origin_length={origin_length} is not the number of development "
        "periods per origin period."
    )
    raise ValueError(msg)


def cast_keys(
    df: pl.DataFrame, schema: Mapping[str, pl.DataType], *, name: str, reference: str
) -> pl.DataFrame:
    """Select the columns of `schema` from `df` and convert them to its types.

    Only conversions that cannot change a value are allowed: between integer
    types and between string types (String, Categorical, Enum). A value out of
    the range of the target type is an error. Everything else is refused,
    e.g. a float 1.7 does not silently become the integer 1.

    Parameters
    ----------
    df : polars.DataFrame
        Frame with at least the columns of `schema`.
    schema : mapping of str to polars data type
        Required columns and types.
    name : str
        Name of `df` in error messages.
    reference : str
        What defines the required types, for error messages.
    """
    string_like = (pl.String, pl.Categorical, pl.Enum)
    expressions = []
    for column, dtype in schema.items():
        given = df.schema[column]
        if given == dtype:
            expressions.append(pl.col(column))
            continue
        compatible = (given.is_integer() and dtype.is_integer()) or (
            isinstance(given, string_like) and isinstance(dtype, string_like)
        )
        if not compatible:
            msg = (
                f"Column {column!r} of {name} has dtype {given}, but {reference} "
                f"has {dtype}. Please convert it."
            )
            raise TypeError(msg)
        expressions.append(pl.col(column).cast(dtype, strict=True))
    try:
        return df.select(expressions)
    except pl.exceptions.PolarsError as exc:
        msg = (
            f"The key columns of {name} contain values that cannot be converted "
            f"to the types of {reference}, {dict(schema)}."
        )
        raise ValueError(msg) from exc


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
    origin_length: int = 1,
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
    - Within each group, all origin periods are observed up to the latest
      diagonal, i.e. up to the same valuation date, unless they have reached the
      last development lag. This also fails if `origin` is not a consecutive
      index of periods, e.g. for quarters coded as 20244 and 20251.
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
    origin_length : int, default=1
        Number of development periods per origin period, e.g. 4 for annual
        origin periods with quarterly development. It defines which cells are
        on the same diagonal.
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
    check_origin_length(origin_length)
    check_key_columns(df, keys, name="df")
    check_cells(df, keys, name="df")
    check_diagonals(df, keys, origin_length=origin_length, name="df")
    if value is not None:
        if value not in df.columns:
            msg = f"df is missing the column {value!r}. It has {df.columns}."
            raise ValueError(msg)
        as_float_series(df[value], name=value, length=df.height)
