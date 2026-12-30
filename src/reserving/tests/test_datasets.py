import polars as pl
import pytest

from reserving import to_incremental, validate_triangle
from reserving.datasets import load_mortgage, load_raa, load_taylor_ashe


@pytest.mark.parametrize(
    ("load", "n", "first_origin"),
    [(load_taylor_ashe, 10, 1), (load_mortgage, 9, 1), (load_raa, 10, 1981)],
)
def test_load(load, n, first_origin):
    """The data sets are complete triangles in the documented format."""
    df = load()
    assert df.schema == {"origin": pl.Int64, "dev": pl.Int64, "claims": pl.Float64}
    assert df.height == n * (n + 1) // 2
    validate_triangle(df, value="claims")
    latest = df.group_by("origin").agg(pl.col("dev").max()).sort("origin")
    assert latest["origin"].to_list() == list(range(first_origin, first_origin + n))
    assert (latest["origin"] - first_origin + latest["dev"] == n).all()
    assert load().equals(df)


def test_taylor_ashe_values():
    """Corner cells and latest diagonal of Table 1 of Mack (1993)."""
    df = load_taylor_ashe()
    cells = {(i, j): c for i, j, c in df.iter_rows()}
    assert cells[(1, 1)] == 357848
    assert cells[(1, 10)] == 3901463
    assert cells[(10, 1)] == 344014
    latest = df.filter(pl.col("origin") + pl.col("dev") == 11)["claims"].sum()
    assert latest == 34358090


def test_mortgage_values():
    """Corner cells of Table 4 of Mack (1993)."""
    df = load_mortgage()
    cells = {(i, j): c for i, j, c in df.iter_rows()}
    assert cells[(1, 1)] == 58046
    assert cells[(1, 9)] == 1950105
    assert cells[(9, 1)] == 13121


def test_raa_values():
    """Cells of Table 1 of England and Verrall (2002), printed as increments."""
    df = load_raa()
    increments = to_incremental(df, value="claims")
    first_values = [5012, 106, 3410, 5655, 1092, 1513, 557, 1351, 3133, 2063]
    origin_1 = [5012, 3257, 2638, 898, 1734, 2642, 1828, 599, 54, 172]
    # "Notice the negative incremental value in cell (2, 7)."
    origin_2 = [106, 4179, 1111, 5270, 3116, 1817, -103, 673, 535]
    assert increments.filter(dev=1)["claims"].to_list() == first_values
    # Origin periods 1 and 2 of the table are the accident years 1981 and 1982.
    assert increments.filter(origin=1981)["claims"].to_list() == origin_1
    assert increments.filter(origin=1982)["claims"].to_list() == origin_2
    cells = {(i, j): c for i, j, c in df.iter_rows()}
    assert cells[(1981, 10)] == 18834
    assert cells[(1989, 2)] == 3133 + 2262
    # All 55 increments of the table.
    assert increments["claims"].sum() == 160987
