import datetime

import polars as pl
import pytest

from reserving import validate_triangle
from reserving._keys import RESERVED_NAMES, make_keys


@pytest.fixture
def df():
    return pl.DataFrame(
        {
            "lob": ["a", "a", "a", "b"],
            "origin": [1, 1, 2, 1],
            "dev": [1, 2, 1, 1],
            "paid": [1.0, 2.0, 3.0, 4.0],
        }
    )


def test_valid_triangle_passes(df):
    assert validate_triangle(df, group_by="lob", value="paid") is None
    assert validate_triangle(df, group_by=["lob"]) is None
    # Lags may start anywhere and be negative, as long as they are consecutive.
    shifted = df.with_columns(pl.col("dev") - 2)
    assert validate_triangle(shifted, group_by="lob") is None
    # Any integer type is fine.
    small = df.with_columns(
        pl.col("origin").cast(pl.UInt16), pl.col("dev").cast(pl.Int8)
    )
    assert validate_triangle(small, group_by="lob") is None


def test_not_a_polars_frame(df):
    with pytest.raises(TypeError, match=r"df must be a polars\.DataFrame, got dict"):
        validate_triangle(df.to_dict())
    with pytest.raises(TypeError, match=r"got LazyFrame"):
        validate_triangle(df.lazy())


def test_missing_key_column(df):
    with pytest.raises(ValueError, match=r"df is missing the columns \['region'\]"):
        validate_triangle(df, group_by=["lob", "region"])
    with pytest.raises(ValueError, match=r"missing the columns \['year'\]"):
        validate_triangle(df, origin="year", group_by="lob")


@pytest.mark.parametrize(
    "column",
    [
        pl.col("origin").cast(pl.Float64),
        pl.col("origin").cast(pl.String),
        pl.lit(datetime.date(2020, 1, 1)).alias("origin"),
        pl.col("dev").cast(pl.Float64),
    ],
)
def test_origin_and_dev_must_be_integer(df, column):
    with pytest.raises(TypeError, match="must have an integer dtype"):
        validate_triangle(df.with_columns(column), group_by="lob")


@pytest.mark.parametrize("column", ["lob", "origin", "dev"])
def test_null_in_key_column(df, column):
    df = df.with_columns(pl.when(pl.col("paid") != 3).then(column).alias(column))
    with pytest.raises(ValueError, match=rf"key columns \['{column}'\] of df contain"):
        validate_triangle(df, group_by="lob")


def test_duplicate_cells(df):
    # Without the group column, cell (1, 1) appears twice.
    with pytest.raises(ValueError, match="duplicate cells") as excinfo:
        validate_triangle(df)
    assert "{'origin': 1, 'dev': 1}" in str(excinfo.value)


def test_gap_in_development_lags(df):
    df = df.with_columns(
        pl.when(pl.col("dev") == 2).then(3).otherwise("dev").alias("dev")
    )
    with pytest.raises(ValueError, match="must be consecutive integers") as excinfo:
        validate_triangle(df, group_by="lob")
    assert "{'lob': 'a', 'origin': 1, 'dev': 3, 'previous': 1}" in str(excinfo.value)


def test_value_column(df):
    with pytest.raises(ValueError, match="missing the column 'incurred'"):
        validate_triangle(df, group_by="lob", value="incurred")
    with pytest.raises(TypeError, match="paid must be numeric"):
        validate_triangle(
            df.with_columns(pl.col("paid").cast(pl.String)),
            group_by="lob",
            value="paid",
        )
    for bad in (None, float("nan"), float("inf")):
        invalid = df.with_columns(
            pl.when(pl.col("paid") == 3)
            .then(pl.lit(bad, dtype=pl.Float64))
            .otherwise("paid")
            .alias("paid")
        )
        with pytest.raises(ValueError, match="must not contain null, NaN or infinite"):
            validate_triangle(invalid, group_by="lob", value="paid")


def test_make_keys():
    keys = make_keys("origin", "dev", None)
    assert (keys.groups, keys.series, keys.lag, keys.cell) == (
        [],
        ["origin"],
        ["dev"],
        ["origin", "dev"],
    )
    keys = make_keys("year", "lag", ["lob", "region"])
    assert keys.groups == ["lob", "region"]
    assert keys.series == ["lob", "region", "year"]
    assert keys.lag == ["lob", "region", "lag"]
    assert keys.cell == ["lob", "region", "year", "lag"]
    assert make_keys("year", "lag", "lob") == make_keys("year", "lag", ("lob",))


def test_make_keys_errors():
    with pytest.raises(TypeError, match="origin must be a column name"):
        make_keys(1, "dev", None)
    with pytest.raises(TypeError, match="dev must be a column name"):
        make_keys("origin", None, None)
    with pytest.raises(TypeError, match="group_by must be column names"):
        make_keys("origin", "dev", ["lob", 2])
    with pytest.raises(ValueError, match="must be different columns"):
        make_keys("origin", "origin", None)
    with pytest.raises(ValueError, match="must be different columns"):
        make_keys("origin", "dev", ["lob", "dev"])


@pytest.mark.parametrize("name", sorted(RESERVED_NAMES))
def test_reserved_names(name):
    """Key columns cannot use names of output columns."""
    for arguments in (
        (name, "dev", None),
        ("origin", name, None),
        ("origin", "dev", name),
    ):
        with pytest.raises(ValueError, match=rf"\['{name}'\] are reserved"):
            make_keys(*arguments)
