import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from reserving import (
    link_ratios,
    to_cumulative,
    to_incremental,
    to_long,
    to_wide,
)
from reserving.datasets import load_taylor_ashe

from ._helpers import random_triangle, stack


@pytest.fixture
def grouped():
    """Two triangles of different size with a shuffled row order."""
    rng = np.random.default_rng(42)
    df = stack(a=random_triangle(rng, 5), b=random_triangle(rng, 3, first_origin=2000))
    return df.sample(fraction=1.0, shuffle=True, seed=1)


def test_wide_long_round_trip(grouped):
    wide = to_wide(grouped, "claims", group_by="lob")
    assert wide.columns == ["lob", "origin", "1", "2", "3", "4", "5"]
    assert wide.height == 5 + 3
    assert wide.select("lob", "origin").rows() == sorted(
        grouped.select("lob", "origin").unique().rows()
    )
    long = to_long(wide, value="claims", group_by="lob")
    assert_frame_equal(long, grouped.sort("lob", "origin", "dev"))


def test_to_wide_taylor_ashe():
    wide = to_wide(load_taylor_ashe(), "claims")
    assert wide.shape == (10, 11)
    assert wide.row(0)[:3] == (1, 357848.0, 1124788.0)
    # Origin period 10 has only its first lag.
    assert wide.row(9) == (10, 344014.0, *[None] * 9)


def test_to_long_names_and_errors():
    wide = pl.DataFrame({"year": [1, 2], "0": [10.0, 12.0], "1": [15.0, None]})
    long = to_long(wide, origin="year", dev="lag", value="paid")
    assert long.columns == ["year", "lag", "paid"]
    assert long.rows() == [(1, 0, 10.0), (1, 1, 15.0), (2, 0, 12.0)]

    with pytest.raises(ValueError, match="integer names"):
        to_long(wide.rename({"1": "second"}), origin="year")
    with pytest.raises(ValueError, match="missing the columns"):
        to_long(wide)
    with pytest.raises(TypeError, match=r"polars\.DataFrame"):
        to_long({"origin": [1]})


def test_to_long_keeps_cells_whose_value_is_unknown():
    """A null between two values of an origin period is a cell of the triangle."""
    wide = pl.DataFrame(
        {
            "origin": [1, 2, 3, 4],
            "1": [None, 5.0, 7.0, None],
            "2": [1.0, None, 8.0, None],
            "3": [None, None, None, None],
            "4": [3.0, 6.0, None, None],
            "5": [None, None, None, None],
        }
    )
    long = to_long(wide)
    assert long.rows() == [
        # Without the cells before the first value and after the last one.
        *[(1, 2, 1.0), (1, 3, None), (1, 4, 3.0)],
        *[(2, 1, 5.0), (2, 2, None), (2, 3, None), (2, 4, 6.0)],
        *[(3, 1, 7.0), (3, 2, 8.0)],
        # And without an origin period that has no value at all.
    ]
    assert to_wide(long, "value").rows() == [
        (1, None, 1.0, None, 3.0),
        (2, 5.0, None, None, 6.0),
        (3, 7.0, 8.0, None, None),
    ]


def test_cumulative_and_incremental_of_values_that_are_unknown():
    df = pl.DataFrame(
        {
            "origin": [1, 1, 1, 1, 1, 2, 2],
            "dev": [1, 2, 3, 4, 5, 2, 3],
            "paid": [10.0, None, 15.0, 17.0, None, 4.0, 9.0],
        }
    )
    # Neither the increment into the cell nor the one out of it is known. The
    # first cell of an origin period has no previous cell, at any lag.
    incremental = to_incremental(df, "paid")
    assert incremental["paid"].to_list() == [10.0, None, None, 2.0, None, 4.0, 5.0]
    assert_frame_equal(incremental.drop("paid"), df.drop("paid"))
    # In any row order.
    shuffled = df.sample(fraction=1, seed=1)
    assert_frame_equal(
        to_incremental(shuffled, "paid").sort("origin", "dev"), incremental
    )
    counts = df.with_columns(pl.col("paid").cast(pl.UInt32))
    assert to_incremental(counts, "paid")["paid"].to_list() == [
        *[10, None, None, 2, None, 4, 5]
    ]
    # An increment that is unknown leaves no cumulative value after it.
    with pytest.raises(ValueError, match="Column 'paid' contains null") as excinfo:
        to_cumulative(incremental, "paid")
    message = str(excinfo.value)
    assert "fill_null(0)" in message
    assert message.endswith(
        "{'origin': 1, 'dev': 2}\n  {'origin': 1, 'dev': 3}\n  {'origin': 1, 'dev': 5}"
    )
    # The link ratios into and out of the cell are unknown as well.
    ratios = link_ratios(df, "paid")["link_ratio"].to_list()
    assert ratios == [None, None, None, 17 / 15, None, None, 9 / 4]


def test_cumulative_incremental_round_trip(grouped):
    incremental = to_incremental(grouped, "claims", group_by="lob")
    # The row order and all other columns are unchanged.
    assert_frame_equal(incremental.drop("claims"), grouped.drop("claims"))
    # The triangles of the fixture have increasing cumulative claims.
    assert (incremental["claims"] > 0).all()
    first = incremental.filter(pl.col("dev") == 1)
    assert_frame_equal(first, grouped.filter(pl.col("dev") == 1))
    cumulative = to_cumulative(incremental, "claims", group_by="lob")
    assert_frame_equal(cumulative, grouped, abs_tol=1e-12)


@pytest.mark.parametrize("dtype", [pl.UInt8, pl.UInt32, pl.UInt64])
def test_incremental_of_unsigned_integers(dtype):
    """Claim counts, e.g. from `pl.len()`, are unsigned. Increments may decrease."""
    df = pl.DataFrame(
        {"origin": [1, 1, 1, 2], "dev": [1, 2, 3, 1], "n": [5, 3, 4, 7]},
        schema_overrides={"n": dtype},
    )
    incremental = to_incremental(df, "n")
    assert incremental["n"].to_list() == [5, -2, 1, 7]
    assert incremental["n"].dtype == pl.Int64
    assert to_cumulative(incremental, "n")["n"].to_list() == [5, 3, 4, 7]


def test_link_ratios(grouped):
    result = link_ratios(grouped, "claims", group_by="lob")
    assert result.columns == [*grouped.columns, "previous", "link_ratio"]
    assert_frame_equal(result.select(grouped.columns), grouped)
    first = result.filter(pl.col("dev") == 1)
    assert first["previous"].null_count() == first.height
    assert first["link_ratio"].null_count() == first.height
    rest = result.filter(pl.col("dev") > 1)
    lookup = {row[:3]: row[3] for row in grouped.iter_rows()}
    for lob, origin, dev, claims, previous, ratio in rest.iter_rows():
        assert previous == lookup[(lob, origin, dev - 1)]
        assert ratio == claims / previous


@pytest.mark.parametrize(
    "function", [to_wide, link_ratios, to_cumulative, to_incremental]
)
def test_helpers_validate_input(function):
    df = pl.DataFrame({"origin": [1, 1, 1], "dev": [1, 2, 2], "paid": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="duplicate cells"):
        function(df, "paid")
    df = pl.DataFrame({"origin": [1, 1], "dev": [1, 2], "paid": ["a", "b"]})
    with pytest.raises(TypeError, match="must be numeric"):
        function(df, "paid")
    with pytest.raises(ValueError, match="missing the column 'incurred'"):
        function(df, "incurred")
    with pytest.raises(ValueError, match=r"missing the columns \['lob'\]"):
        function(df, "paid", group_by="lob")
