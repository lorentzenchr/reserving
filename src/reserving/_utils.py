"""Small helpers used across the package."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral, Real
from typing import Any, Literal

import numpy as np
import polars as pl


def over(expr: pl.Expr, by: Sequence[str]) -> pl.Expr:
    """Window `expr` over `by`, or over the whole frame if `by` is empty."""
    return expr.over(list(by)) if by else expr


def aggregate(df: pl.DataFrame, by: Sequence[str], *aggs: pl.Expr) -> pl.DataFrame:
    """Aggregate `df` per `by`, or over the whole frame if `by` is empty.

    The result is sorted by `by`.
    """
    if by:
        return df.group_by(list(by)).agg(*aggs).sort(list(by))
    return df.select(*aggs)


def join(
    left: pl.DataFrame,
    right: pl.DataFrame,
    on: Sequence[str],
    how: Literal["left", "inner"] = "left",
) -> pl.DataFrame:
    """Join that keeps the row order of `left`, or cross join if `on` is empty."""
    if on:
        return left.join(right, on=list(on), how=how, maintain_order="left")
    return left.join(right, how="cross", maintain_order="left")


def group_slices(
    df: pl.DataFrame, by: Sequence[str]
) -> list[tuple[dict[str, Any], slice]]:
    """Row ranges of the groups of a frame that is sorted by `by`.

    Returns pairs of the key of a group, as mapping from column to value, and
    the slice of its rows. If `by` is empty, the result is the single pair of
    an empty key and all rows. Slices of numpy arrays avoid the overhead of
    one polars query per group.
    """
    if not by:
        return [({}, slice(0, df.height))]
    runs = (
        df.select(list(by))
        .with_row_index("_start")
        .group_by(list(by), maintain_order=True)
        .agg(pl.col("_start").first(), pl.len().alias("_len"))
    )
    return [
        (
            {name: row[name] for name in by},
            slice(row["_start"], row["_start"] + row["_len"]),
        )
        for row in runs.iter_rows(named=True)
    ]


def is_real(value: object) -> bool:
    """Whether `value` is a real number. A bool is not a number here."""
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_))


def is_integer(value: object) -> bool:
    """Whether `value` is an integer. A bool is not a number here."""
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))


def check_bool(value: object, name: str) -> None:
    """Raise if `value` is not a bool, e.g. a string such as "no"."""
    if not isinstance(value, (bool, np.bool_)):
        msg = f"{name} must be True or False, got {value!r}."
        raise TypeError(msg)


def to_int(value: object) -> int:
    """Convert a scalar of an integer column, e.g. from `Series.min`, to int."""
    return int(value)  # type: ignore[call-overload]


def describe_rows(df: pl.DataFrame, limit: int = 5) -> str:
    """Format the first rows of `df` for an error message."""
    rows = [str(row) for row in df.head(limit).iter_rows(named=True)]
    if df.height > limit:
        rows.append(f"... and {df.height - limit} more")
    return "\n  " + "\n  ".join(rows)
