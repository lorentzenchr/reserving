"""Input validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import polars as pl
from numpy.typing import ArrayLike

from reserving._keys import Keys, calendar_position, make_keys
from reserving._utils import aggregate, describe_rows, is_integer, join, over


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
        dtype = df.schema[column]
        if not dtype.is_integer():
            msg = (
                f"Column {column!r} of {name} must have an integer dtype, got "
                f"{dtype}. Dates and other types have to be converted to integer "
                "indices first."
            )
            raise TypeError(msg)
        if dtype in (pl.Int128, pl.UInt128):
            msg = (
                f"Column {column!r} of {name} must have an integer dtype of at "
                f"most 64 bits, got {dtype}."
            )
            raise TypeError(msg)
    nulls = df.select(keys.cell).null_count().row(0)
    with_nulls = [c for c, n in zip(keys.cell, nulls) if n > 0]
    if with_nulls:
        msg = f"The key columns {with_nulls} of {name} contain null values."
        raise ValueError(msg)
    check_key_range(df, keys, origin_length=1, name=name)


def check_cells(
    df: pl.DataFrame, keys: Keys, *, name: str = "X", duplicate_hint: str = ""
) -> None:
    """Check that the rows of `df` form valid triangles.

    Every cell may appear only once and the development lags of an origin
    period must be consecutive integers. `duplicate_hint` is appended to the
    error message for duplicate cells.
    """
    duplicates = _duplicates(df, keys)
    if duplicates.height > 0:
        msg = (
            f"{name} contains duplicate cells, i.e. several rows with the same "
            f"{keys.cell}:{describe_rows(duplicates.unique().sort(keys.cell))}"
            f"{duplicate_hint}"
        )
        raise ValueError(msg)
    gaps = _gaps(df, keys)
    if gaps.height > 0:
        msg = (
            f"The development lags in column {keys.dev!r} of {name} must be "
            "consecutive integers within each origin period. Gaps before the "
            f"following cells ('previous' is the lag before):{describe_rows(gaps)}"
        )
        raise ValueError(msg)


def _duplicates(df: pl.DataFrame, keys: Keys) -> pl.DataFrame:
    """Key columns of the rows whose cell appears in several rows."""
    return df.select(keys.cell).filter(pl.struct(keys.cell).is_duplicated())


def _gaps(df: pl.DataFrame, keys: Keys) -> pl.DataFrame:
    """Cells that do not follow the previous lag of their origin period.

    The column `previous` holds the lag before.
    """
    return (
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


def _short_origins(df: pl.DataFrame, keys: Keys, *, origin_length: int) -> pl.DataFrame:
    """Origin periods that end before the latest diagonal of their group.

    Origin periods at the last development lag of their group do not count.
    The columns `last_dev` and `expected_dev` hold the lag where the origin
    period ends and where it should end.
    """
    position = calendar_position(keys, origin_length)
    return (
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


def check_origin_length(origin_length: object) -> None:
    """Raise if `origin_length` is not a positive integer."""
    if not is_integer(origin_length) or origin_length < 1:  # type: ignore[operator]
        msg = f"origin_length must be a positive integer, got {origin_length!r}."
        raise ValueError(msg)


def check_key_range(
    df: pl.DataFrame, keys: Keys, *, origin_length: int, name: str = "X"
) -> None:
    """Raise if origin periods or lags are too large for the calendar position.

    The calendar position origin * origin_length + dev is computed with 64-bit
    integers. Beyond that range it would wrap around silently.
    """
    if df.height == 0:
        return
    largest = {
        column: max(abs(int(df[column].min())), abs(int(df[column].max())))  # type: ignore[arg-type]
        for column in (keys.origin, keys.dev)
    }
    if largest[keys.origin] * origin_length + largest[keys.dev] >= 2**62:
        msg = (
            f"The values in the columns {keys.origin!r} and {keys.dev!r} of "
            f"{name} are too large. Origin periods and development lags are "
            "indices such as 2024 or 12, and the origin period times "
            "origin_length plus the lag has to stay below 2^62."
        )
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
    same as one that is not followed any longer. Typical causes are rows that
    are missing for periods without claims, and origin periods that are not
    coded as a consecutive index, e.g. the quarter 20244 followed by 20251.
    """
    check_key_range(df, keys, origin_length=origin_length, name=name)
    ends = _short_origins(df, keys, origin_length=origin_length)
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


def as_float_series(
    values: ArrayLike, *, name: str, length: int, allow_null: bool = False
) -> pl.Series:
    """Convert a 1d array-like to a Float64 polars Series of finite values.

    With `allow_null`, a null is kept. It stands for a value that is unknown,
    which only a polars Series can express: NaN is the result of an invalid
    computation and is refused, as is a masked array, whose mask would be
    ignored.
    """
    hint = (
        " A value that is unknown has to be null in a polars Series."
        if allow_null
        else ""
    )
    if isinstance(values, np.ma.MaskedArray):
        msg = f"{name} must not be a masked array, its mask would be ignored.{hint}"
        raise TypeError(msg)
    try:
        array = values if isinstance(values, pl.Series) else np.asarray(values)
        series = pl.Series(name, array)
    except Exception as exc:
        msg = f"{name} could not be converted to a one-dimensional array."
        raise TypeError(msg) from exc
    if isinstance(array, np.ndarray) and array.ndim != 1:
        msg = f"{name} must be one-dimensional, got an array of shape {array.shape}."
        raise ValueError(msg)
    if not (series.dtype.is_numeric() or series.dtype == pl.Boolean):
        msg = f"{name} must be numeric, got dtype {series.dtype}."
        if series.dtype == pl.Object:
            msg += hint
        raise TypeError(msg)
    if series.len() != length:
        msg = f"{name} has {series.len()} elements, but X has {length} rows."
        raise ValueError(msg)
    series = series.cast(pl.Float64)
    if allow_null:
        # is_finite is null for a null, which `all` ignores.
        if not series.is_finite().all():
            msg = (
                f"{name} must not contain NaN or infinite values.{hint} For a "
                "Series with NaN for unknown values, use fill_nan(None)."
            )
            raise ValueError(msg)
    elif series.null_count() > 0 or not series.is_finite().all():
        msg = f"{name} must not contain null, NaN or infinite values."
        raise ValueError(msg)
    return series


def _unknown_after_latest(
    cells: pl.DataFrame, keys: Keys, *, column: str, position: pl.Expr
) -> pl.DataFrame:
    """Rows with a null in `column` after the latest known diagonal of their group.

    `position` is the calendar position of a cell. A group without any known
    value has no such diagonal, all its rows are returned.
    """
    known = pl.col(column).is_not_null()
    latest = over(pl.when(known).then(position).max(), keys.groups)
    return cells.filter(~known & ((position > latest) | latest.is_null()))


def _origins_without_value(
    cells: pl.DataFrame, keys: Keys, *, column: str
) -> pl.DataFrame:
    """Origin periods whose values in `column` are all null."""
    return (
        cells.group_by(keys.series)
        .agg(_known=pl.col(column).is_not_null().any())
        .filter(~pl.col("_known"))
        .select(keys.series)
        .sort(keys.series)
    )


def drop_unusable_unknown(
    cells: pl.DataFrame, keys: Keys, *, column: str, position: pl.Expr
) -> pl.DataFrame:
    """Drop the rows for which `check_unknown` raises.

    What is left is the triangle as at its latest known diagonal, without the
    origin periods that have no known value.
    """
    after = _unknown_after_latest(cells, keys, column=column, position=position)
    cells = cells.join(after, on=keys.cell, how="anti", maintain_order="left")
    without = _origins_without_value(cells, keys, column=column)
    return cells.join(without, on=keys.series, how="anti", maintain_order="left")


def check_unknown(
    cells: pl.DataFrame,
    keys: Keys,
    *,
    column: str,
    origin_length: int,
    name: str,
) -> None:
    """Check where the values of `column` are unknown, i.e. null.

    The rows define the shape of a triangle, also those with a null. A null is
    therefore only possible up to the latest diagonal with a known value of
    its group: later cells are future cells, which have no row. And an origin
    period needs at least one known value to be projected from.
    """
    if cells[column].null_count() == 0:
        return
    position = calendar_position(keys, origin_length)
    after = _unknown_after_latest(cells, keys, column=column, position=position)
    if after.height > 0:
        msg = (
            f"{name} is null, i.e. unknown, for cells after the latest diagonal "
            "with a known value of their group. A triangle ends at its valuation "
            "date and has no rows for later cells. Drop these rows, e.g. the "
            "future cells of a wide triangle that was unpivoted:"
            f"{describe_rows(after.select(keys.cell).sort(keys.cell))}"
        )
        raise ValueError(msg)
    without = _origins_without_value(cells, keys, column=column)
    if without.height > 0:
        msg = (
            f"{name} is null, i.e. unknown, for all cells of the following "
            "origin periods. They have no value to be projected from, drop "
            f"their rows:{describe_rows(without)}"
        )
        raise ValueError(msg)


# A value counts as a rounding error of zero if its absolute value is at most
# this number of machine epsilons of its dtype, relative to the largest absolute
# value of its triangle. Sums of amounts that cancel are a few epsilons off.
ZERO_TOLERANCE = 100


def machine_epsilon(values: ArrayLike) -> float:
    """Relative precision of the floating point dtype of `values`.

    It is zero for a dtype without rounding errors, e.g. integer or decimal:
    there, a tiny value is a value.
    """
    if isinstance(values, pl.Series):
        if values.dtype == pl.Float32:
            return float(np.finfo(np.float32).eps)
        return float(np.finfo(np.float64).eps) if values.dtype.is_float() else 0.0
    dtype = np.asarray(values).dtype
    # Half precision is no dtype for claims: its epsilon is 0.1%.
    if dtype.kind == "f" and dtype.itemsize >= 4:
        return float(np.finfo(dtype).eps)
    return 0.0


def zero_rounding_errors(
    cells: pl.DataFrame, keys: Keys, *, column: str, epsilon: float
) -> pl.DataFrame:
    """Set the values of `column` that are a rounding error of zero to zero.

    Cumulative claims that are sums of amounts that cancel, e.g. a case
    reserve that is set up and released, are often not exactly zero in floating
    point arithmetic, but e.g. 5.6e-17. As the start of a link, such a value
    gives a link ratio without any meaning. A value is taken as such an error
    if its absolute value is at most `ZERO_TOLERANCE * epsilon` times the
    largest absolute value of its group, where `epsilon` is the machine epsilon
    of the dtype of the data. This is far below any amount that a value of the
    group could resolve.
    """
    if epsilon == 0:
        return cells
    scale = over(pl.col(column).abs().max(), keys.groups)
    is_rounding_error = pl.col(column).abs() <= ZERO_TOLERANCE * epsilon * scale
    return cells.with_columns(
        pl.when(is_rounding_error).then(0.0).otherwise(pl.col(column)).alias(column)
    )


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
    - If `value` is given: the column is numeric and has no NaN or infinite
      values. A null is a value that is unknown. It is only possible up to the
      latest diagonal with a known value of its group, and every origin period
      needs at least one known value.

    Parameters
    ----------
    df : polars.DataFrame
        Triangle in long format with one row per cell.
    origin : str, default="origin"
        Column with the origin period, e.g. the accident year, as integer.
    dev : str, default="dev"
        Column with the development lag as integer. The first lag may be any
        integer, e.g. 1 or 0.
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
        series = as_float_series(
            df[value], name=value, length=df.height, allow_null=True
        )
        check_unknown(
            df.select(keys.cell).with_columns(_value=series),
            keys,
            column="_value",
            origin_length=origin_length,
            name=value,
        )


def triangle_summary(
    df: pl.DataFrame,
    *,
    origin: str = "origin",
    dev: str = "dev",
    group_by: str | Sequence[str] | None = None,
    origin_length: int = 1,
    value: str | None = None,
    weight: str | None = None,
) -> pl.DataFrame:
    """Summarise every triangle of a long frame, including what is wrong with it.

    With many triangles in one frame, a single one that cannot be fitted stops
    `fit` for all of them. This function returns one row per triangle with the
    numbers that decide whether it can be fitted and projected, so that such
    triangles can be found and treated beforehand. It does not raise for the
    problems that it counts.

    Parameters
    ----------
    df : polars.DataFrame
        Triangles in long format with one row per cell.
    origin : str, default="origin"
        Column with the origin period, e.g. the accident year, as integer.
    dev : str, default="dev"
        Column with the development lag as integer.
    group_by : str, list of str or None, default=None
        Columns that identify independent triangles, e.g. the line of business.
    origin_length : int, default=1
        Number of development periods per origin period.
    value : str or None, default=None
        Column with the cumulative claims. It adds the columns `n_null`,
        `n_negative` and `n_from_zero`. A null is a value that is unknown.
    weight : str or None, default=None
        Column with the weights that will be passed as `sample_weight`. A link
        with a weight of 0 is excluded and does not count as a link.

    Returns
    -------
    polars.DataFrame
        One row per group, sorted by the group columns, with the columns

        - the group columns,
        - `n_origins`: number of origin periods,
        - `n_cells`: number of rows,
        - `first_dev`, `last_dev`: first and last development lag,
        - `n_duplicates`: number of rows whose cell appears in several rows,
        - `n_gaps`: number of gaps in the development lags of origin periods,
        - `n_short_origins`: number of origin periods that end before the
          latest diagonal without having reached the last development lag,
        - `n_links`: number of links, i.e. of cells with a previous cell and a
          positive weight. If `value` is given, both values have to be known,
        - `n_factors`: number of development lags with a factor, i.e. that a
          link leads to. If `value` is given, only links that start from a
          positive value count, because only they give a factor,
        - `n_missing_factors`: number of development lags that the projection
          of an origin period needs and that have no factor. An origin period
          is projected from its latest known value,
        - `n_null`: number of cells with a value of null. Only if `value` is
          given,
        - `n_negative`: number of links that start from a negative value. Only
          if `value` is given,
        - `n_from_zero`: number of links that start from a value of zero and
          lead to a value that is not zero. Only if `value` is given.

    Raises
    ------
    TypeError
        If a column has the wrong type.
    ValueError
        If a column is missing, a key column or `weight` contains null,
        `value` or `weight` contain values that are not finite, or `weight`
        is negative.

    See Also
    --------
    validate_triangle : Raise at the first violated rule.

    Notes
    -----
    How [`ChainLadder`][reserving.ChainLadder] reacts to a group with a count
    that is not zero:

    - `n_duplicates`, `n_gaps`, `n_short_origins`: `fit` raises, as does
      [`validate_triangle`][reserving.validate_triangle]. With duplicates, the
      other counts of the group are not reliable.
    - `n_factors` of 0: `fit` raises, because no development factor can be
      estimated. This is the case for a triangle with a single diagonal, and
      for one whose links all start from zero.
    - `n_missing_factors`: `fit` works, but the `predict` methods raise for
      the cells that need these factors, unless they are supplied with the
      parameter `factors`.
    - `n_null`: `fit` warns, and raises if a null lies after the latest
      diagonal with a known value of its group, or if an origin period has no
      known value.
    - `n_negative`: `fit` raises.
    - `n_from_zero`: `fit` warns for `alpha >= 1` and raises for `alpha < 1`,
      see the Notes of [`ChainLadder`][reserving.ChainLadder].

    `fit` neither raises nor warns for a link into a development lag whose
    factor is given with the parameter `factors`, and a given factor also
    counts as a factor. The summary does not know the given factors.

    As in `fit`, a floating point value that is a rounding error of zero
    counts as zero, see the Notes of [`ChainLadder`][reserving.ChainLadder].

    The parameter `last_n` of the estimator excludes further links. The
    summary does not know it.

    Examples
    --------
    >>> import polars as pl
    >>> import reserving as rs
    >>> df = pl.DataFrame(
    ...     {
    ...         "lob": ["a", "a", "a", "b"],
    ...         "origin": [1, 1, 2, 1],
    ...         "dev": [1, 2, 1, 1],
    ...     }
    ... )
    >>> summary = rs.triangle_summary(df, group_by="lob")
    >>> summary.select("lob", "n_origins", "n_cells", "n_links")
    shape: (2, 4)
    ┌─────┬───────────┬─────────┬─────────┐
    │ lob ┆ n_origins ┆ n_cells ┆ n_links │
    │ --- ┆ ---       ┆ ---     ┆ ---     │
    │ str ┆ u32       ┆ u32     ┆ u32     │
    ╞═════╪═══════════╪═════════╪═════════╡
    │ a   ┆ 2         ┆ 3       ┆ 1       │
    │ b   ┆ 1         ┆ 1       ┆ 0       │
    └─────┴───────────┴─────────┴─────────┘

    Group "b" has no link, so no factor can be estimated for it.
    """
    keys = make_keys(origin, dev, group_by)
    check_origin_length(origin_length)
    check_key_columns(df, keys, name="df")
    check_key_range(df, keys, origin_length=origin_length, name="df")
    cells = df.select(keys.cell)
    for name, column in (("_value", value), ("_weight", weight)):
        if column is None:
            continue
        if column not in df.columns:
            msg = f"df is missing the column {column!r}. It has {df.columns}."
            raise ValueError(msg)
        series = as_float_series(
            df[column], name=column, length=df.height, allow_null=name == "_value"
        )
        cells = cells.with_columns(series.alias(name))
    if value is not None:
        # As in `fit` of the estimators.
        cells = zero_rounding_errors(
            cells, keys, column="_value", epsilon=machine_epsilon(df[value])
        )
    if weight is None:
        cells = cells.with_columns(_weight=pl.lit(1.0))
    elif (cells["_weight"] < 0).any():
        msg = f"Column {weight!r} must not be negative."
        raise ValueError(msg)

    def count(frame: pl.DataFrame, name: str) -> pl.DataFrame:
        return aggregate(frame, keys.groups, pl.len().alias(name))

    # A link leads from the previous lag of the same origin period into a cell.
    as_int = pl.col(keys.dev).cast(pl.Int64)
    is_link = (as_int.shift(1).over(keys.series) == as_int - 1) & (
        pl.col("_weight") > 0
    )
    known = pl.lit(value=True)
    if value is not None:
        # A link needs both of its values.
        known = pl.col("_value").is_not_null()
        is_link = is_link & known & known.shift(1).over(keys.series)
    cells = cells.sort(keys.cell).with_columns(_is_link=is_link.fill_null(value=False))
    gives_factor = pl.col("_is_link")
    if value is not None:
        previous = pl.col("_value").shift(1).over(keys.series)
        cells = cells.with_columns(
            _negative=pl.col("_is_link") & (previous < 0),
            _from_zero=pl.col("_is_link") & (previous == 0) & (pl.col("_value") != 0),
            _positive=pl.col("_is_link") & (previous > 0),
        )
        gives_factor = pl.col("_positive")
    # Lags that the projection of the youngest origin period passes through.
    # It starts from its latest known value.
    latest = cells.group_by(keys.series).agg(_latest=as_int.filter(known).max())
    needed = aggregate(latest, keys.groups, pl.col("_latest").min())
    with_factor = cells.filter(gives_factor).select(*keys.groups, _lag=as_int).unique()
    linked = join(with_factor, needed, on=keys.groups).filter(
        pl.col("_lag") > pl.col("_latest")
    )

    aggregations = [
        pl.col(keys.origin).n_unique().alias("n_origins"),
        pl.len().alias("n_cells"),
        pl.col(keys.dev).min().alias("first_dev"),
        pl.col(keys.dev).max().alias("last_dev"),
        pl.col("_is_link").sum().alias("n_links"),
    ]
    if value is not None:
        aggregations.append(pl.col("_value").null_count().alias("n_null"))
        aggregations.append(pl.col("_negative").sum().alias("n_negative"))
        aggregations.append(pl.col("_from_zero").sum().alias("n_from_zero"))
    summary = aggregate(cells, keys.groups, *aggregations)
    counts = {
        "n_duplicates": count(_duplicates(df, keys), "n_duplicates"),
        "n_gaps": count(_gaps(df, keys), "n_gaps"),
        "n_short_origins": count(
            _short_origins(df, keys, origin_length=origin_length), "n_short_origins"
        ),
        "n_factors": count(with_factor, "n_factors"),
        "_n_linked": count(linked, "_n_linked"),
        "_latest": needed,
    }
    for frame in counts.values():
        summary = join(summary, frame, on=keys.groups)
    n_needed = pl.col("last_dev").cast(pl.Int64) - pl.col("_latest")
    summary = summary.with_columns(
        pl.col(
            "n_duplicates", "n_gaps", "n_short_origins", "n_factors", "_n_linked"
        ).fill_null(0)
    ).with_columns(
        n_missing_factors=(n_needed - pl.col("_n_linked")).cast(pl.get_index_type())
    )
    columns = [
        *keys.groups,
        *["n_origins", "n_cells", "first_dev", "last_dev"],
        *["n_duplicates", "n_gaps", "n_short_origins"],
        *["n_links", "n_factors", "n_missing_factors"],
    ]
    if value is not None:
        columns += ["n_null", "n_negative", "n_from_zero"]
    return summary.select(columns)
