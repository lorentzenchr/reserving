"""Small polars helpers used across the package."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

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


def partition(
    df: pl.DataFrame, by: Sequence[str]
) -> list[tuple[dict[str, Any], pl.DataFrame]]:
    """Split `df` into one part per combination of `by`.

    Returns pairs of the key of a part, as mapping from column to value, and the
    part itself, in order of first appearance. If `by` is empty, the result is
    the single pair of an empty key and `df`.
    """
    if not by:
        return [({}, df)]
    parts = df.partition_by(list(by), maintain_order=True)
    return [(part.select(list(by)).row(0, named=True), part) for part in parts]


def to_int(value: object) -> int:
    """Convert a scalar of an integer column, e.g. from `Series.min`, to int."""
    return int(value)  # type: ignore[call-overload]


def describe_rows(df: pl.DataFrame, limit: int = 5) -> str:
    """Format the first rows of `df` for an error message."""
    rows = [str(row) for row in df.head(limit).iter_rows(named=True)]
    if df.height > limit:
        rows.append(f"... and {df.height - limit} more")
    return "\n  " + "\n  ".join(rows)
