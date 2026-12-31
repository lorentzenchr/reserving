"""Predictions that start from other cells than the latest ones: as_of and latest."""

from decimal import Decimal

import numpy as np
import polars as pl
import pytest
from numpy.testing import assert_allclose
from polars.testing import assert_frame_equal

from reserving import BornhuetterFerguson, CapeCod, ChainLadder, LossRatio
from reserving._base import Start
from reserving.datasets import load_wuthrich_merz

RTOL = 1e-12


def calendar(X):
    """Calendar period of the cells of a yearly triangle with lags from 1."""
    return (X["origin"] + X["dev"] - 1).to_numpy()


def with_fitted_factors(model, X, y):
    """Fit on (X, y) with all factors given as those of the fitted `model`.

    This is the long way to start from other cells: a second model that
    estimates nothing.
    """
    by = [c for c in model.factors_.columns if c in ("lob", "dev")]
    factors = model.factors_.select(*by, "f").filter(pl.col("f").is_not_null())
    params = {"factors": factors, "group_by": "lob" if "lob" in by else None}
    return ChainLadder(**params).fit(X, y)


def products(factors, latest_dev, end):
    """Product of the factors of the lags after `latest_dev` up to `end`."""
    f = dict(zip(factors["dev"].to_list(), factors["f"].to_list(), strict=True))
    return np.array(
        [np.prod([f[k] for k in range(dev + 1, end + 1)]) for dev in latest_dev]
    )


# ----------------------------------------------------------------------------
# as_of: an earlier diagonal of the training data
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("as_of", [1, 4, 8, 9])
def test_as_of_starts_from_an_earlier_diagonal(taylor_ashe, as_of):
    X, y = taylor_ashe
    cl = ChainLadder().fit(X, y)
    old = calendar(X) <= as_of
    result = cl.predict_ultimate(as_of=as_of)
    # The cells to start from are those of the earlier diagonal.
    assert result["origin"].to_list() == list(range(1, as_of + 1))
    assert result["latest_dev"].to_list() == list(range(as_of, 0, -1))
    on_diagonal = calendar(X) == as_of
    assert result["latest"].to_list() == y.filter(on_diagonal).to_list()
    # The factors are those of the fit on all cells.
    product = products(cl.factors_, result["latest_dev"], end=10)
    assert_allclose(result["ultimate"], result["latest"] * product, rtol=RTOL)
    assert_allclose(result["reserve"], result["ultimate"] - result["latest"], rtol=RTOL)

    # The same as a second model with given factors on the earlier triangle.
    expected = with_fitted_factors(cl, X.filter(old), y.filter(old))
    assert_frame_equal(result, expected.predict_ultimate())
    assert_frame_equal(
        cl.predict_ultimate(as_of=as_of, total=True),
        expected.predict_ultimate(total=True),
    )
    assert_frame_equal(
        cl.predict_development(as_of=as_of), expected.predict_development()
    )
    assert_frame_equal(cl.predict_cashflow(as_of=as_of), expected.predict_cashflow())
    cells = cl.predict_development(as_of=as_of).select("origin", "dev")
    assert_allclose(cl.predict(cells, as_of=as_of), expected.predict(cells), rtol=RTOL)


def test_as_of_predicts_the_cells_that_were_observed_since(taylor_ashe):
    X, y = taylor_ashe
    cl = ChainLadder().fit(X, y)
    known = X["origin"] <= 8
    X_known, y_known = X.filter(known), y.filter(known).to_numpy()
    y_pred = cl.predict(X_known, as_of=8)
    old = calendar(X_known) <= 8
    assert_allclose(y_pred[old], y_known[old], rtol=0)
    # Later training cells are predicted, not returned as observed.
    assert (y_pred[~old] != y_known[~old]).all()
    assert (cl.predict(X_known) == y_known).all()

    development = cl.predict_development(as_of=8)
    assert development.filter("observed")["calendar"].max() == 8
    assert development.filter(~pl.col("observed"))["calendar"].min() == 9
    later = development.join(X_known.filter(~old), on=["origin", "dev"])
    assert_allclose(later["cumulative"], y_pred[~old], rtol=RTOL)
    # The cash flow starts after as_of and contains what has passed since.
    cashflow = cl.predict_cashflow(as_of=8)
    assert cashflow["calendar"].to_list() == list(range(9, 18))
    expected = development.filter(calendar=9)["incremental"].sum()
    assert cashflow["incremental"][0] == pytest.approx(expected, rel=RTOL)

    # An origin period that begins after as_of has no cell to start from.
    match = "not in the training data up to as_of=8.*\n.*'origin': 9"
    with pytest.raises(ValueError, match=match):
        cl.predict(X, as_of=8)


@pytest.mark.parametrize("as_of", [10, np.int64(10)])
def test_as_of_the_latest_diagonal_is_the_default(taylor_ashe, as_of):
    X, y = taylor_ashe
    cl = ChainLadder().fit(X, y)
    for total in (False, True):
        assert_frame_equal(
            cl.predict_ultimate(total=total, return_std=True, as_of=as_of),
            cl.predict_ultimate(total=total, return_std=True),
        )
    assert_frame_equal(
        cl.predict_development(return_std=True, as_of=as_of),
        cl.predict_development(return_std=True),
    )
    assert_frame_equal(cl.predict_cashflow(as_of=as_of), cl.predict_cashflow())
    assert_allclose(cl.predict(X, as_of=as_of), y, rtol=0)


@pytest.mark.parametrize("as_of", [11, 10**9])
def test_as_of_after_the_training_data(taylor_ashe, as_of):
    """A calendar period in another unit must not pass as the default."""
    X, y = taylor_ashe
    cl = ChainLadder().fit(X, y)
    match = (
        f"as_of={as_of} is after the latest calendar period of the training "
        "data, 10.*later diagonal are given with the argument latest"
    )
    for predict in (cl.predict_ultimate, cl.predict_development, cl.predict_cashflow):
        with pytest.raises(ValueError, match=match):
            predict(as_of=as_of)
    with pytest.raises(ValueError, match=match):
        cl.predict(X, as_of=as_of)


def test_as_of_has_no_standard_errors(taylor_ashe):
    X, y = taylor_ashe
    cl = ChainLadder().fit(X, y)
    # The formulas would overstate the error, not understate it.
    match = (
        "Standard errors are not available with as_of=9. The formulas assume "
        "that the predicted cells are not part of the estimation.*overstate"
    )
    for predict in (
        lambda: cl.predict_ultimate(as_of=9, return_std=True),
        lambda: cl.predict_ultimate(as_of=9, return_std=True, total=True),
        lambda: cl.predict_development(as_of=9, return_std=True),
        lambda: cl.predict(X.head(1), as_of=9, return_std=True),
    ):
        with pytest.raises(ValueError, match=match):
            predict()


@pytest.mark.parametrize("as_of", [8.0, "8", True, [8], np.float64(8)])
def test_as_of_must_be_an_integer(taylor_ashe, as_of):
    X, y = taylor_ashe
    cl = ChainLadder().fit(X, y)
    for predict in (cl.predict_ultimate, cl.predict_development, cl.predict_cashflow):
        with pytest.raises(TypeError, match="as_of must be an integer: a calendar"):
            predict(as_of=as_of)
    with pytest.raises(TypeError, match="as_of must be an integer: a calendar"):
        cl.predict(X, as_of=as_of)


def test_as_of_before_the_training_data(taylor_ashe):
    X, y = taylor_ashe
    cl = ChainLadder().fit(X, y)
    match = "as_of=0 is before the first calendar period of the training data, 1"
    with pytest.raises(ValueError, match=match):
        cl.predict_ultimate(as_of=0)
    assert cl.predict_ultimate(as_of=np.int32(1)).height == 1


def test_as_of_is_one_calendar_period_for_all_groups(two_lobs):
    X, y, _ = two_lobs
    cl = ChainLadder(group_by="lob").fit(X, y)
    default = cl.predict_ultimate()
    # Motor has the calendar periods 1 to 10, mortgage 2001 to 2009.
    result = cl.predict_ultimate(as_of=2005)
    motor = pl.col("lob") == "motor"
    assert_frame_equal(result.filter(motor), default.filter(motor))
    mortgage = result.filter(~motor)
    assert mortgage["origin"].to_list() == list(range(2001, 2006))
    assert mortgage["latest_dev"].to_list() == [5, 4, 3, 2, 1]
    # A group without a cell up to as_of is left out.
    assert cl.predict_ultimate(as_of=8)["lob"].unique().to_list() == ["motor"]
    assert cl.predict_ultimate(as_of=8, total=True)["lob"].to_list() == ["motor"]
    assert cl.predict_cashflow(as_of=8)["lob"].unique().to_list() == ["motor"]

    old = (X["origin"] + X["dev"] - 1 <= 2005).to_numpy()
    expected = with_fitted_factors(cl, X.filter(old), y.filter(old))
    assert_frame_equal(result, expected.predict_ultimate())
    assert_frame_equal(
        cl.predict_development(as_of=2005), expected.predict_development()
    )


def test_as_of_with_groups_that_start_at_different_lags(two_lobs):
    X, y, _ = two_lobs
    # Motor is known from lag 4 on only, and both lobs get the same calendar.
    keep = ((X["lob"] == "mortgage") | (X["dev"] >= 4)).to_numpy()
    X = X.filter(keep).with_columns(
        origin=pl.when(lob="mortgage").then(pl.col("origin") - 2000).otherwise("origin")
    )
    y = y.filter(keep)
    cl = ChainLadder(group_by="lob").fit(X, y)
    # The calendar period counts from the first lag of all groups.
    position = (X["origin"] + X["dev"] - 1).to_numpy()
    for as_of in (6, 8):
        old = position <= as_of
        expected = with_fitted_factors(cl, X.filter(old), y.filter(old))
        assert_frame_equal(
            cl.predict_ultimate(as_of=as_of), expected.predict_ultimate()
        )
        assert_frame_equal(
            cl.predict_development(as_of=as_of), expected.predict_development()
        )
    motor = cl.predict_ultimate(as_of=6).filter(lob="motor")
    assert motor.select("origin", "latest_dev").rows() == [(1, 6), (2, 5), (3, 4)]
    # A given cell has to lie within the lags of its own group.
    latest = pl.DataFrame(
        {
            "lob": ["motor", "mortgage"],
            "origin": [9, 9],
            "latest_dev": [3, 3],
            "latest": [1e6, 1e6],
        }
    )
    match = (
        "before the first development lag of the training data.*\n"
        "  {'lob': 'motor', 'origin': 9, 'latest_dev': 3, 'first_dev': 4}$"
    )
    with pytest.raises(ValueError, match=match):
        cl.predict_ultimate(latest=latest)
    assert cl.predict_ultimate(latest=latest.tail(1)).height == 1


def test_as_of_with_origin_years_and_development_quarters():
    rows = [
        (year, quarter, 100.0 * (year - 2019) * quarter**0.5)
        for year in (2020, 2021, 2022)
        for quarter in range(1, 13 - 4 * (year - 2020))
    ]
    df = pl.DataFrame(rows, schema=["origin", "dev", "claims"], orient="row")
    X, y = df.select("origin", "dev"), df["claims"]
    cl = ChainLadder(origin_length=4).fit(X, y)
    development = cl.predict_development()
    assert development.filter("observed")["calendar"].max() == 2022 * 4 + 3
    # The end of 2021: eight quarters of 2020 and four of 2021.
    end_of_2021 = 2021 * 4 + 3
    result = cl.predict_ultimate(as_of=end_of_2021)
    assert result["origin"].to_list() == [2020, 2021]
    assert result["latest_dev"].to_list() == [8, 4]
    assert result["latest"].to_list() == [100.0 * 8**0.5, 200.0 * 4**0.5]
    product = products(cl.factors_, [8, 4], end=12)
    assert_allclose(result["ultimate"], result["latest"] * product, rtol=RTOL)
    cashflow = cl.predict_cashflow(as_of=end_of_2021)
    assert cashflow["calendar"][0] == end_of_2021 + 1


def test_start_does_not_change_the_end_of_development(taylor_ashe):
    """A lag without factor is missing, wherever the prediction starts."""
    X, y = taylor_ashe
    # The only link into the last lag is that of the first origin period.
    weight = X.select(pl.when(dev=10).then(0.0).otherwise(1.0)).to_series()
    cl = ChainLadder().fit(X, y, sample_weight=weight)
    assert cl.factors_.filter(dev=10)["f"].item() is None
    match = r"has none or it cannot be estimated.*:\n  {'dev': 10}"
    starts = (
        {},
        {"as_of": 9},
        {"as_of": 5},
        {"latest": cl.latest_.filter(pl.col("origin") >= 5)},
        {"latest": pl.DataFrame({"origin": [3], "latest_dev": [9], "latest": [1.0]})},
    )
    for start in starts:
        for predict in (
            cl.predict_ultimate,
            cl.predict_development,
            cl.predict_cashflow,
        ):
            with pytest.raises(ValueError, match=match):
                predict(**start)
    # Cells that do not need the factor are predicted.
    cell = pl.DataFrame({"origin": [3], "dev": [9]})
    assert np.isfinite(cl.predict(cell, as_of=5)).all()
    with pytest.raises(ValueError, match=match):
        cl.predict(cell.with_columns(dev=10), as_of=5)
    # The first origin period has reached the end of development.
    first = cl.latest_.filter(origin=1)
    assert cl.predict_ultimate(latest=first)["reserve"].to_list() == [0.0]


# ----------------------------------------------------------------------------
# Values that are unknown (null in y)
# ----------------------------------------------------------------------------
def with_null(X, y, cells):
    """`y` with null in the given cells (origin, dev)."""
    is_null = pl.any_horizontal(
        (pl.col("origin") == origin) & (pl.col("dev") == dev) for origin, dev in cells
    )
    return X.select(pl.when(is_null).then(None).otherwise(pl.lit(y)).alias(y.name))[
        y.name
    ]


def fit_with_null(X, y, **params):
    with pytest.warns(UserWarning, match="y contains null"):
        return ChainLadder(**params).fit(X, y)


def test_as_of_starts_from_the_latest_known_value(taylor_ashe):
    X, y = taylor_ashe
    # One value on the diagonal of as_of=7 is unknown, and one before it.
    y = with_null(X, y, [(3, 5), (2, 3)])
    cl = fit_with_null(X, y)
    result = cl.predict_ultimate(as_of=7)
    assert result["origin"].to_list() == list(range(1, 8))
    assert result["latest_dev"].to_list() == [7, 6, 4, 4, 3, 2, 1]
    assert result["latest"][2] == y.filter((X["origin"] == 3) & (X["dev"] == 4)).item()
    product = products(cl.factors_, result["latest_dev"], end=10)
    assert_allclose(result["ultimate"], result["latest"] * product, rtol=RTOL)

    # The same as a second model with given factors on the earlier triangle.
    old = calendar(X) <= 7
    with pytest.warns(UserWarning, match="y contains null"):
        fixed = with_fitted_factors(cl, X.filter(old), y.filter(old))
    assert_frame_equal(result, fixed.predict_ultimate())
    development = cl.predict_development(as_of=7)
    assert_frame_equal(development, fixed.predict_development())
    assert_frame_equal(cl.predict_cashflow(as_of=7), fixed.predict_cashflow())

    # The unknown value on the diagonal is predicted, the one before is not.
    unknown = development.filter(
        ((pl.col("origin") == 3) & (pl.col("dev") == 5))
        | ((pl.col("origin") == 2) & (pl.col("dev") == 3))
    )
    assert unknown["observed"].to_list() == [False, False]
    f5 = cl.factors_.filter(dev=5)["f"].item()
    assert unknown["cumulative"][0] is None
    assert_allclose(unknown["cumulative"][1], result["latest"][2] * f5, rtol=RTOL)
    cells = pl.DataFrame({"origin": [3, 3], "dev": [4, 5]})
    assert_allclose(
        cl.predict(cells, as_of=7),
        [result["latest"][2], result["latest"][2] * f5],
        rtol=RTOL,
    )
    match = "whose value is unknown.*not predicted:\n  {'origin': 2, 'dev': 3}"
    with pytest.raises(ValueError, match=match):
        cl.predict(pl.DataFrame({"origin": [2], "dev": [3]}), as_of=7)
    # The cash flows start in the calendar period of the unknown value.
    cashflow = cl.predict_cashflow(as_of=7)
    assert cashflow["calendar"][0] == 7
    assert_allclose(cashflow["incremental"].sum(), result["reserve"].sum(), rtol=RTOL)


def test_as_of_needs_a_known_value_to_start_from(taylor_ashe):
    X, y = taylor_ashe
    cl = fit_with_null(X, with_null(X, y, [(1, 1), (4, 1)]))
    # No value is known in the first calendar period.
    match = "as_of=1 is before the first calendar period of the training data, 2"
    with pytest.raises(ValueError, match=match):
        cl.predict_ultimate(as_of=1)
    assert cl.predict_ultimate(as_of=2)["origin"].to_list() == [1, 2]
    # An origin period without known value up to as_of is left out, like one
    # that begins later.
    assert cl.predict_ultimate(as_of=4)["origin"].to_list() == [1, 2, 3]
    assert cl.predict_development(as_of=4)["origin"].unique().to_list() == [1, 2, 3]
    match = "origin periods that are not in the training data up to as_of=4"
    with pytest.raises(ValueError, match=match):
        cl.predict(pl.DataFrame({"origin": [4], "dev": [3]}), as_of=4)
    assert cl.predict_ultimate(as_of=5)["origin"].to_list() == [1, 2, 3, 4, 5]


def test_latest_gives_a_value_that_is_unknown_in_the_training_data(taylor_ashe):
    X, y = taylor_ashe
    lost = (X["origin"] == 3) & (X["dev"] == 8)
    cl = fit_with_null(X, with_null(X, y, [(3, 8)]))
    default = cl.predict_ultimate(return_std=True).filter(origin=3)
    assert default["latest_dev"].item() == 7
    # The value has been found again. The factors stay as they are.
    given = pl.DataFrame(
        {"origin": [3], "latest_dev": [8], "latest": [float(y.filter(lost).item())]}
    )
    result = cl.predict_ultimate(latest=given, return_std=True)
    product = products(cl.factors_, [8], end=10)
    assert_allclose(result["ultimate"], given["latest"] * product, rtol=RTOL)
    # One lag less to project.
    assert result["std"].item() < default["std"].item()


def test_unknown_value_at_the_last_lag_does_not_change_the_end_of_development(
    taylor_ashe,
):
    """The rows of the training data give the end, also if a value is unknown."""
    X, y = taylor_ashe
    cl = fit_with_null(X, with_null(X, y, [(1, 10)]))
    # No link is left for the last lag.
    assert cl.factors_["dev"].max() == 9
    match = r"the values that its links need are unknown:\n  {'dev': 10}"
    starts = (
        {},
        {"as_of": 8},
        {"latest": cl.latest_.filter(pl.col("origin") >= 5)},
    )
    for start in starts:
        for predict in (
            cl.predict_ultimate,
            cl.predict_development,
            cl.predict_cashflow,
        ):
            with pytest.raises(ValueError, match=match):
                predict(**start)
    cell = pl.DataFrame({"origin": [3], "dev": [9]})
    assert np.isfinite(cl.predict(cell, as_of=5)).all()


# ----------------------------------------------------------------------------
# latest: given cells to start from
# ----------------------------------------------------------------------------
def test_latest_of_the_training_data_is_the_default(two_lobs):
    X, y, _ = two_lobs
    cl = ChainLadder(group_by="lob").fit(X, y)
    # The order of rows and columns does not matter.
    latest = cl.latest_.sample(fraction=1.0, shuffle=True, seed=1).select(
        "latest", "origin", "latest_dev", "lob"
    )
    for total in (False, True):
        assert_frame_equal(
            cl.predict_ultimate(total=total, return_std=True, latest=latest),
            cl.predict_ultimate(total=total, return_std=True),
        )
    assert_frame_equal(cl.predict_cashflow(latest=latest), cl.predict_cashflow())
    future = pl.col("observed").not_()
    assert_frame_equal(
        cl.predict_development(return_std=True, latest=latest).filter(future),
        cl.predict_development(return_std=True).filter(future),
    )


def test_latest_with_other_values_and_origin_periods(taylor_ashe):
    X, y = taylor_ashe
    cl = ChainLadder().fit(X, y)
    latest = pl.DataFrame(
        {
            "origin": [11, 10, 4],
            "latest_dev": [1, 1, 3],
            "latest": [400_000, 500_000, 2_000_000],
            "comment": ["new", "what if", "earlier lag"],
        },
        schema_overrides={"origin": pl.Int32, "latest_dev": pl.UInt8},
    )
    result = cl.predict_ultimate(latest=latest, return_std=True)
    assert result["origin"].to_list() == [4, 10, 11]
    assert result.schema["origin"] == pl.Int64
    assert result["latest_dev"].to_list() == [3, 1, 1]
    assert result["latest"].to_list() == [2e6, 5e5, 4e5]
    product = products(cl.factors_, [3, 1, 1], end=10)
    assert_allclose(result["ultimate"], result["latest"] * product, rtol=RTOL)
    # The standard error of an origin period is that of Mack's recursion from
    # its cell. With the same cell it is the same.
    assert result["std"].is_finite().all()
    assert (result["std"] > 0).all()
    some = cl.latest_.filter(pl.col("origin").is_in([3, 7]))
    assert_frame_equal(
        cl.predict_ultimate(latest=some, return_std=True),
        cl.predict_ultimate(return_std=True).filter(pl.col("origin").is_in([3, 7])),
    )
    total = cl.predict_ultimate(latest=latest, total=True, return_std=True)
    assert total["ultimate"].item() == pytest.approx(result["ultimate"].sum())
    assert result["std_process"].pow(2).sum() == pytest.approx(
        total["std_process"].item() ** 2
    )
    assert total["std_parameter"].item() > result["std_parameter"].max()

    # Only the given cell counts as observed.
    development = cl.predict_development(latest=latest)
    observed = development.filter("observed")
    assert observed.select("origin", "dev").rows() == [(4, 3), (10, 1), (11, 1)]
    assert development.filter(origin=11)["calendar"].to_list() == list(range(11, 21))
    assert development.filter(origin=11)["cumulative"][-1] == pytest.approx(
        result["ultimate"][2], rel=RTOL
    )
    cashflow = cl.predict_cashflow(latest=latest)
    assert cashflow["incremental"].sum() == pytest.approx(result["reserve"].sum())

    cells = pl.DataFrame({"origin": [4, 4, 11], "dev": [3, 10, 10]})
    y_pred, y_std = cl.predict(cells, latest=latest, return_std=True)
    assert_allclose(y_pred[[1, 2]], result["ultimate"][[0, 2]], rtol=RTOL)
    assert_allclose(y_std[[1, 2]], result["std"][[0, 2]], rtol=RTOL)
    assert (y_pred[0], y_std[0]) == (2e6, 0.0)
    match = "neither in latest nor between the latest observed cell.*\n.*'dev': 2"
    with pytest.raises(ValueError, match=match):
        cl.predict(pl.DataFrame({"origin": [4], "dev": [2]}), latest=latest)
    with pytest.raises(ValueError, match="not in latest.*\n.*'origin': 5"):
        cl.predict(pl.DataFrame({"origin": [5], "dev": [9]}), latest=latest)


@pytest.mark.parametrize("tail", [None, 1.05])
def test_latest_beyond_the_last_lag_raises(taylor_ashe, tail):
    """The model knows nothing about the development after its last lag."""
    X, y = taylor_ashe
    cl = ChainLadder(tail=tail).fit(X, y)
    latest = pl.DataFrame(
        {"origin": [1, 2, 3, 4], "latest_dev": [9, 10, 11, 15], "latest": [4e6] * 4}
    )
    # The lag of a tail is no lag of a cell.
    match = (
        "beyond the last development lag of the model, 'last_dev'.*\n"
        "  {'origin': 3, 'latest_dev': 11, 'last_dev': 10}\n"
        "  {'origin': 4, 'latest_dev': 15, 'last_dev': 10}\n"
        "Give such an origin period at the last lag"
    )
    for predict in (cl.predict_ultimate, cl.predict_development, cl.predict_cashflow):
        with pytest.raises(ValueError, match=match):
            predict(latest=latest)
    with pytest.raises(ValueError, match=match):
        cl.predict(X, latest=latest)

    # At the last lag, only the tail is left.
    at_the_end = latest.with_columns(pl.col("latest_dev").clip(upper_bound=10))
    result = cl.predict_ultimate(latest=at_the_end)
    f10 = cl.factors_.filter(dev=10)["f"].item()
    factor = 1.0 if tail is None else tail
    assert_allclose(result["ultimate"], 4e6 * factor * np.array([f10, 1, 1, 1]))
    if tail is None:
        # A tail has no standard error.
        assert result["reserve"][1:].to_list() == [0.0] * 3
        std = cl.predict_ultimate(latest=at_the_end, return_std=True)["std"]
        assert std[0] > 0
        assert std[1:].to_list() == [0.0] * 3
    development = cl.predict_development(latest=at_the_end)
    n_future = 1 if tail is None else 5
    assert development.filter(~pl.col("observed")).height == n_future
    # The share developed of Bornhuetter-Ferguson is that of the last lag.
    prior = pl.DataFrame({"origin": [1, 2, 3, 4], "prior": [5e6] * 4})
    bf = BornhuetterFerguson(ChainLadder(tail=tail), prior=prior).fit(X, y)
    with pytest.raises(ValueError, match=match):
        bf.predict_ultimate(latest=latest)
    result = bf.predict_ultimate(latest=at_the_end)
    z = 1 / (factor * np.array([f10, 1, 1, 1]))
    assert_allclose(result["reserve"], 5e6 * (1 - z), atol=1e-6)


def test_latest_within_given_factors_beyond_the_training_data(taylor_ashe):
    X, y = taylor_ashe
    factors = pl.DataFrame({"dev": [11, 12], "f": [1.02, 1.01]})
    cl = ChainLadder(factors=factors, tail=1.005).fit(X, y)
    assert cl.factors_.filter(source="tail")["dev"].item() == 13
    latest = pl.DataFrame(
        {"origin": [1, 2], "latest_dev": [11, 12], "latest": [4e6] * 2}
    )
    result = cl.predict_ultimate(latest=latest)
    assert_allclose(result["ultimate"], [4e6 * 1.01 * 1.005, 4e6 * 1.005], rtol=RTOL)
    match = "beyond the last development lag.*\n.*'latest_dev': 13, 'last_dev': 12}"
    with pytest.raises(ValueError, match=match):
        cl.predict_ultimate(
            latest=latest.with_columns(latest_dev=pl.col("origin") + 11)
        )


def test_latest_from_a_later_diagonal_than_the_training_data(taylor_ashe):
    """Factors of the last closing, applied to the cells of today."""
    X, y = taylor_ashe
    old = calendar(X) <= 9
    cl = ChainLadder().fit(X.filter(old), y.filter(old))
    assert cl.factors_["dev"].max() == 9
    today = X.with_columns(latest=y).filter(calendar(X) == 10)
    latest = today.rename({"dev": "latest_dev"})
    # The first origin period has passed the last lag of the model.
    match = "beyond the last development lag.*\n  {'origin': 1, 'latest_dev': 10, 'la"
    with pytest.raises(ValueError, match=match):
        cl.predict_ultimate(latest=latest)
    latest = latest.with_columns(pl.col("latest_dev").clip(upper_bound=9))
    result = cl.predict_ultimate(latest=latest)
    # The last origin period is new.
    assert result["origin"].to_list() == list(range(1, 11))
    product = products(cl.factors_, result["latest_dev"], end=9)
    assert product[0] == product[1] == 1.0
    assert_allclose(result["ultimate"], result["latest"] * product, rtol=RTOL)
    assert result["reserve"][:2].to_list() == [0.0, 0.0]


def test_increment_of_a_given_cell(taylor_ashe):
    """Nothing is known about the lags before a given cell."""
    X, y = taylor_ashe
    cl = ChainLadder().fit(X, y)
    latest = pl.DataFrame(
        {"origin": [2, 10, 11], "latest_dev": [3, 1, 1], "latest": [2e6, 3e5, 4e5]}
    )
    development = cl.predict_development(latest=latest)
    given = development.filter("observed")
    assert given["cumulative"].to_list() == [2e6, 3e5, 4e5]
    # At the first lag, the increment is the value.
    assert given["incremental"].to_list() == [None, 3e5, 4e5]
    future = development.filter(~pl.col("observed"))
    assert future["incremental"].null_count() == 0
    reserve = cl.predict_ultimate(latest=latest)["reserve"].sum()
    assert future["incremental"].sum() == pytest.approx(reserve, rel=RTOL)
    # The training data and as_of have the cells before.
    for kwargs in ({}, {"as_of": 8}):
        assert cl.predict_development(**kwargs)["incremental"].null_count() == 0


@pytest.mark.parametrize("value", [0.0, -1e5])
def test_latest_that_is_not_positive(taylor_ashe, value):
    X, y = taylor_ashe
    cl = ChainLadder().fit(X, y)
    latest = cl.latest_.with_columns(
        latest=pl.when(origin=10).then(value).otherwise("latest")
    )
    result = cl.predict_ultimate(latest=latest, return_std=True)
    f = products(cl.factors_, [1], end=10)[0]
    assert result["ultimate"][-1] == pytest.approx(value * f)
    # The variance of the model says nothing about such an origin period.
    assert result["std"][:-1].is_finite().all()
    assert np.isnan(result["std"][-1])
    total = cl.predict_ultimate(latest=latest, return_std=True, total=True)
    if value == 0:
        # The total leaves it out.
        others = cl.predict_ultimate(
            latest=latest.filter(pl.col("origin") < 10), return_std=True, total=True
        )
        assert total["std"].item() == others["std"].item()
    else:
        assert np.isnan(total["std"].item())


def test_latest_keeps_a_decimal(taylor_ashe):
    X, y = taylor_ashe
    cl = ChainLadder().fit(X, y)
    exact = cl.latest_.with_columns(
        pl.col("latest").map_elements(
            lambda value: Decimal(int(value)), return_dtype=pl.Decimal(scale=2)
        )
    )
    result = cl.predict_ultimate(latest=exact)
    assert result.schema["latest"].is_decimal()
    assert result.schema["ultimate"] == pl.Float64
    assert_allclose(result["ultimate"], cl.predict_ultimate()["ultimate"])
    assert cl.predict_ultimate(latest=exact, total=True).schema["latest"].is_decimal()


LATEST = pl.DataFrame({"origin": [9, 10], "latest_dev": [2, 1], "latest": [1e6, 3e5]})


@pytest.mark.parametrize(
    ("latest", "error", "match"),
    [
        (LATEST.to_dict(), TypeError, "latest must be a polars.DataFrame, got dict"),
        (9, TypeError, "latest must be a polars.DataFrame, got int"),
        (
            LATEST.rename({"latest_dev": "dev"}),
            ValueError,
            (
                r"latest is missing the columns \['latest_dev'\]. It needs "
                r"\['origin', 'latest_dev', 'latest'\], as the attribute latest_"
            ),
        ),
        (LATEST.drop("latest"), ValueError, r"latest is missing the columns \['lat"),
        (LATEST.head(0), ValueError, "latest has no rows"),
        (
            LATEST.with_columns(pl.col("origin").cast(pl.Float64)),
            TypeError,
            "Column 'origin' of latest has dtype Float64, but the training data has",
        ),
        (
            LATEST.with_columns(pl.col("latest_dev").cast(pl.String)),
            TypeError,
            "Column 'latest_dev' of latest has dtype String",
        ),
        (
            LATEST.with_columns(pl.col("latest").cast(pl.String)),
            TypeError,
            "The column 'latest' of latest must be numeric, got dtype String",
        ),
        (
            LATEST.with_columns(latest=pl.Series([1e6, None])),
            ValueError,
            "latest must have finite values in 'latest' and no null.*\n.*'origin': 10",
        ),
        (
            LATEST.with_columns(latest=pl.Series([float("nan"), 3e5])),
            ValueError,
            "latest must have finite values in 'latest' and no null.*\n.*'origin': 9",
        ),
        (
            LATEST.with_columns(latest=pl.Series([1e6, float("inf")])),
            ValueError,
            "latest must have finite values in 'latest'",
        ),
        (
            LATEST.with_columns(latest_dev=pl.Series([None, 1])),
            ValueError,
            "latest must have finite values in 'latest' and no null in the other",
        ),
        (
            pl.concat(
                [
                    LATEST,
                    LATEST.tail(1).with_columns(latest_dev=pl.lit(3, dtype=pl.Int64)),
                ]
            ),
            ValueError,
            "latest must have one row per origin period.*\n  {'origin': 10}$",
        ),
    ],
)
def test_invalid_latest(taylor_ashe, latest, error, match):
    X, y = taylor_ashe
    cl = ChainLadder().fit(X, y)
    for predict in (cl.predict_ultimate, cl.predict_development, cl.predict_cashflow):
        with pytest.raises(error, match=match):
            predict(latest=latest)
    with pytest.raises(error, match=match):
        cl.predict(X, latest=latest)


@pytest.mark.parametrize(
    ("origin", "latest_dev", "match"),
    [
        (10, -(10**15), "before the first development lag of the training data"),
        (
            10,
            0,
            "before the first development lag.*\n.*'latest_dev': 0, 'first_dev': 1",
        ),
        (10, 10**15, "beyond the last development lag of the model"),
        (2**62, 1, "columns 'origin' and 'dev' of latest are too large"),
        (-(2**62), 1, "columns 'origin' and 'dev' of latest are too large"),
    ],
)
def test_latest_out_of_the_range_of_the_keys(taylor_ashe, origin, latest_dev, match):
    X, y = taylor_ashe
    cl = ChainLadder().fit(X, y)
    latest = pl.DataFrame(
        {"origin": [origin], "latest_dev": [latest_dev], "latest": [1e6]}
    )
    for predict in (cl.predict_ultimate, cl.predict_development, cl.predict_cashflow):
        with pytest.raises(ValueError, match=match):
            predict(latest=latest)


@pytest.mark.parametrize("training", [pl.String, pl.Categorical, "enum"])
@pytest.mark.parametrize("given", [pl.String, pl.Categorical, "enum"])
def test_latest_with_another_string_type_of_the_groups(two_lobs, training, given):
    X, y, _ = two_lobs
    lobs = pl.Enum(["motor", "mortgage"])
    training = lobs if training == "enum" else training
    cl = ChainLadder(group_by="lob").fit(
        X.with_columns(pl.col("lob").cast(training)), y
    )
    latest = cl.latest_.cast({"lob": pl.String})
    known = latest.cast({"lob": lobs if given == "enum" else given})
    result = cl.predict_ultimate(latest=known)
    assert result.schema["lob"] == training
    assert_frame_equal(result, cl.predict_ultimate())
    # A group that the type of the training data cannot hold is unknown too.
    more = pl.Enum(["motor", "mortgage", "liability"]) if given == "enum" else given
    unknown = pl.concat(
        [latest, latest.head(1).with_columns(lob=pl.lit("liability"))]
    ).cast({"lob": more})
    match = "groups that are not in the training data.*\n  {'lob': 'liability'}$"
    with pytest.raises(ValueError, match=match):
        cl.predict_ultimate(latest=unknown)


def test_latest_of_an_unknown_group(two_lobs):
    X, y, _ = two_lobs
    cl = ChainLadder(group_by="lob").fit(X, y)
    latest = pl.DataFrame(
        {
            "lob": ["motor", "liability"],
            "origin": [10, 10],
            "latest_dev": [1, 1],
            "latest": [3e5, 3e5],
        }
    )
    match = "groups that are not in the training data.*\n  {'lob': 'liability'}$"
    with pytest.raises(ValueError, match=match):
        cl.predict_ultimate(latest=latest)
    with pytest.raises(ValueError, match=r"latest is missing the columns \['lob'\]"):
        cl.predict_ultimate(latest=latest.drop("lob"))
    result = cl.predict_ultimate(latest=latest.head(1))
    assert result.select("lob", "origin").rows() == [("motor", 10)]


def test_start_is_no_value():
    """Two starts are not compared by their frames, which has no truth value."""
    frame = pl.DataFrame({"origin": [1]})
    start = Start(cells=frame, latest=frame)
    assert start != Start(cells=frame, latest=frame)


def test_as_of_and_latest_exclude_each_other(taylor_ashe):
    X, y = taylor_ashe
    cl = ChainLadder().fit(X, y)
    match = "as_of and latest are two ways to say where the prediction starts"
    for predict in (cl.predict_ultimate, cl.predict_development, cl.predict_cashflow):
        with pytest.raises(ValueError, match=match):
            predict(as_of=9, latest=cl.latest_)
    with pytest.raises(ValueError, match=match):
        cl.predict(X, as_of=9, latest=cl.latest_)


def test_start_does_not_change_the_fitted_model(taylor_ashe):
    X, y = taylor_ashe
    cl = ChainLadder().fit(X, y)
    before = (cl.latest_.clone(), cl.cells_.clone(), cl.predict_ultimate())
    cl.predict_ultimate(as_of=5)
    cl.predict_development(latest=LATEST)
    assert_frame_equal(cl.latest_, before[0])
    assert_frame_equal(cl.cells_, before[1])
    assert_frame_equal(cl.predict_ultimate(), before[2])


# ----------------------------------------------------------------------------
# Bornhuetter-Ferguson
# ----------------------------------------------------------------------------
@pytest.fixture
def wuthrich_merz():
    """X with premium, y and the priors of the example of Wüthrich and Merz."""
    df = load_wuthrich_merz()
    prior = df.select("origin", "prior").unique().sort("origin")
    return df.select("origin", "dev", "premium"), df["claims"], prior


@pytest.mark.parametrize("n_iter", [1, 2, 3])
@pytest.mark.parametrize("as_of", [3, 7, 8])
def test_bornhuetter_ferguson_as_of(wuthrich_merz, as_of, n_iter):
    """Factors and priors stay, the latest value and the share developed move."""
    X, y, prior = wuthrich_merz
    estimator = ChainLadder()
    bf = BornhuetterFerguson(estimator, prior=prior, n_iter=n_iter).fit(X, y)
    result = bf.predict_ultimate(as_of=as_of)
    # Origin periods and lags are counted from 0, the calendar period as well.
    assert result["origin"].to_list() == list(range(as_of + 1))
    assert result["latest_dev"].to_list() == list(range(as_of, -1, -1))
    z = 1 / products(bf.estimator_.factors_, result["latest_dev"], end=9)
    level = prior["prior"].head(as_of + 1).to_numpy()
    for _ in range(n_iter):
        level = result["latest"].to_numpy() + (1 - z) * level
    assert_allclose(result["ultimate"], level, rtol=RTOL)
    # The chain ladder prediction from the same cells.
    chain_ladder = bf.estimator_.predict_ultimate(as_of=as_of)
    assert_allclose(chain_ladder["ultimate"], result["latest"] / z, rtol=RTOL)

    # The same as a second model with given factors on the earlier triangle.
    old = (X["origin"] + X["dev"] <= as_of).to_numpy()
    fixed = with_fitted_factors(bf.estimator_, X.filter(old), y.filter(old))
    expected = BornhuetterFerguson(
        ChainLadder(factors=fixed.factors), prior=prior, n_iter=n_iter
    ).fit(X.filter(old), y.filter(old))
    assert_frame_equal(result, expected.predict_ultimate())
    assert_frame_equal(
        bf.predict_ultimate(as_of=as_of, total=True),
        expected.predict_ultimate(total=True),
    )
    assert_frame_equal(
        bf.predict_development(as_of=as_of), expected.predict_development()
    )
    assert_frame_equal(bf.predict_cashflow(as_of=as_of), expected.predict_cashflow())
    cells = pl.DataFrame({"origin": [0, as_of], "dev": [9, 9]})
    assert_allclose(bf.predict(cells, as_of=as_of), result["ultimate"][[0, -1]])
    # The fitted attributes describe the fit.
    assert bf.prior_["developed"][0] == 1.0


def test_bornhuetter_ferguson_as_of_with_an_unknown_value(wuthrich_merz):
    X, y, prior = wuthrich_merz
    # Lags, origin and calendar periods are counted from 0: diagonal 7.
    is_null = (X["origin"] == 3) & (X["dev"] == 4)
    y = X.select(pl.when(is_null).then(None).otherwise(pl.lit(y)).alias("claims"))[
        "claims"
    ]
    with pytest.warns(UserWarning, match="y contains null"):
        bf = BornhuetterFerguson(ChainLadder(), prior=prior).fit(X, y)
    result = bf.predict_ultimate(as_of=7)
    assert result["latest_dev"].to_list() == [7, 6, 5, 3, 3, 2, 1, 0]
    z = 1 / products(bf.estimator_.factors_, result["latest_dev"], end=9)
    level = prior["prior"].head(8).to_numpy()
    assert_allclose(
        result["ultimate"], result["latest"].to_numpy() + (1 - z) * level, rtol=RTOL
    )
    cashflow = bf.predict_cashflow(as_of=7)
    assert cashflow["calendar"][0] == 7
    assert_allclose(cashflow["incremental"].sum(), result["reserve"].sum(), rtol=RTOL)


def test_cape_cod_keeps_its_loss_ratio(wuthrich_merz):
    X, y, _ = wuthrich_merz
    cc = BornhuetterFerguson(ChainLadder(), prior=CapeCod(exposure="premium"))
    cc.fit(X, y)
    result = cc.predict_ultimate(as_of=6)
    z = 1 / products(cc.estimator_.factors_, result["latest_dev"], end=9)
    # The loss ratio is the one of fit, estimated with the cells of today.
    prior = cc.prior_["prior"].head(7).to_numpy()
    assert_allclose(result["ultimate"], result["latest"] + (1 - z) * prior, rtol=RTOL)


def test_bornhuetter_ferguson_predicts_the_origin_periods_with_a_prior(wuthrich_merz):
    X, y, prior = wuthrich_merz
    bf = BornhuetterFerguson(ChainLadder(), prior=prior.filter(pl.col("origin") >= 6))
    bf.fit(X, y)
    assert bf.predict_ultimate(as_of=7)["origin"].to_list() == [6, 7]
    match = "sum over all origin periods of a triangle.*\n  {'origin': 0}"
    for predict in (
        lambda: bf.predict_ultimate(as_of=7, total=True),
        bf.predict_cashflow,
    ):
        with pytest.raises(ValueError, match=match):
            predict()
    # Before the first origin period with a prior, nothing is predicted.
    assert bf.predict_ultimate(as_of=5).height == 0
    assert bf.predict_development(as_of=5).height == 0

    # An origin period that is not in the training data has no prior.
    latest = pl.DataFrame(
        {"origin": [9, 10], "latest_dev": [1, 0], "latest": [8e6, 5e6]}
    )
    result = bf.predict_ultimate(latest=latest)
    assert result["origin"].to_list() == [9]
    z = 1 / products(bf.estimator_.factors_, [1], end=9)
    expected = 8e6 + (1 - z[0]) * prior["prior"][9]
    assert result["ultimate"].item() == pytest.approx(expected, rel=RTOL)
    match = "sum over all origin periods of a triangle.*\n  {'origin': 10}"
    with pytest.raises(ValueError, match=match):
        bf.predict_ultimate(latest=latest, total=True)
    match = "X contains cells of origin periods without a prior.*\n  {'origin': 10}"
    with pytest.raises(ValueError, match=match):
        bf.predict(pl.DataFrame({"origin": [10], "dev": [5]}), latest=latest)
    total = bf.predict_ultimate(latest=latest.head(1), total=True)
    assert total["ultimate"].item() == pytest.approx(expected, rel=RTOL)


# A later diagonal: every origin period one lag further, and a new one. The
# first origin period stays at the last lag of the model.
def later_diagonal(model, new_origin, claims):
    """The cells one period after the training data of `model`."""
    last = model.latest_["latest_dev"].max()
    known = model.latest_.with_columns(
        latest_dev=(pl.col("latest_dev") + 1).clip(upper_bound=last),
        latest=pl.col("latest").cast(pl.Float64) * 1.05,
    )
    new = pl.DataFrame(
        {"origin": [new_origin], "latest_dev": [0], "latest": [claims]},
        schema=known.schema,
    )
    return pl.concat([known, new])


@pytest.mark.parametrize("n_iter", [1, 2, 3])
def test_bornhuetter_ferguson_with_the_prior_of_a_new_origin_period(
    wuthrich_merz, n_iter
):
    """The frame latest brings the prior of an origin period that fit has not seen."""
    X, y, prior = wuthrich_merz
    bf = BornhuetterFerguson(ChainLadder(), prior=prior, n_iter=n_iter).fit(X, y)
    latest = later_diagonal(bf, new_origin=10, claims=6e6)
    # Without a prior, the new origin period is not predicted.
    assert bf.predict_ultimate(latest=latest)["origin"].to_list() == list(range(10))
    match = (
        "sum over all origin periods of a triangle.*\n  {'origin': 10}\n.*"
        "gets its prior from the column 'prior' of latest"
    )
    with pytest.raises(ValueError, match=match):
        bf.predict_ultimate(latest=latest, total=True)
    with pytest.raises(ValueError, match=match):
        bf.predict_cashflow(latest=latest)

    # Null keeps the prior of fit, a value takes its place.
    given = [None] * 9 + [9e6, 12e6]
    with_prior = latest.with_columns(prior=pl.Series(given, dtype=pl.Float64))
    result = bf.predict_ultimate(latest=with_prior)
    assert result["origin"].to_list() == list(range(11))
    assert result.columns == ["origin", "latest_dev", "latest", "ultimate", "reserve"]
    z = 1 / products(bf.estimator_.factors_, result["latest_dev"], end=9)
    level = np.array([*prior["prior"].head(9), 9e6, 12e6])
    for _ in range(n_iter):
        level = result["latest"].to_numpy() + (1 - z) * level
    assert_allclose(result["ultimate"], level, rtol=RTOL)

    total = bf.predict_ultimate(latest=with_prior, total=True)
    assert total["ultimate"].item() == pytest.approx(level.sum(), rel=RTOL)
    cashflow = bf.predict_cashflow(latest=with_prior)
    assert cashflow["incremental"].sum() == pytest.approx(
        result["reserve"].sum(), rel=RTOL
    )
    cell = pl.DataFrame({"origin": [10], "dev": [9]})
    assert_allclose(bf.predict(cell, latest=with_prior), level[-1], rtol=RTOL)
    development = bf.predict_development(latest=with_prior)
    assert development.filter(origin=10)["cumulative"][-1] == pytest.approx(level[-1])
    # The fit stays as it is.
    assert bf.prior_["origin"].to_list() == list(range(10))
    assert_frame_equal(
        bf.predict_ultimate(latest=bf.latest_.with_columns(prior=None)),
        bf.predict_ultimate(),
    )


@pytest.mark.parametrize("loss_ratio", [0.7, "frame"])
def test_loss_ratio_with_the_exposure_of_a_new_origin_period(wuthrich_merz, loss_ratio):
    X, y, _ = wuthrich_merz
    if loss_ratio == "frame":
        # A row for an origin period that is yet to come.
        loss_ratio = pl.DataFrame(
            {"origin": range(11), "loss_ratio": [0.7] * 10 + [0.75]}
        )
        new_ratio = 0.75
    else:
        new_ratio = 0.7
    prior = LossRatio(loss_ratio, exposure="premium")
    bf = BornhuetterFerguson(ChainLadder(), prior=prior).fit(X, y)
    latest = later_diagonal(bf, new_origin=10, claims=6e6)
    assert bf.predict_ultimate(latest=latest)["origin"].to_list() == list(range(10))
    match = "gets its prior from the column 'premium' of latest"
    with pytest.raises(ValueError, match=match):
        bf.predict_ultimate(latest=latest, total=True)

    premium = [None] * 9 + [20e6, 16e6]
    with_premium = latest.with_columns(premium=pl.Series(premium, dtype=pl.Float64))
    result = bf.predict_ultimate(latest=with_premium)
    z = 1 / products(bf.estimator_.factors_, result["latest_dev"], end=9)
    # A given exposure takes the place of the one of fit, the loss ratio stays.
    expected = np.array([*bf.prior_["prior"].head(9), 0.7 * 20e6, new_ratio * 16e6])
    assert_allclose(
        result["ultimate"], result["latest"] + (1 - z) * expected, rtol=RTOL
    )
    # A column with the name of a prior frame means nothing here.
    ignored = latest.with_columns(prior=pl.lit(1e9))
    assert_frame_equal(
        bf.predict_ultimate(latest=ignored), bf.predict_ultimate(latest=latest)
    )


@pytest.mark.parametrize("decay", [1.0, 0.5, 0.0])
def test_cape_cod_with_the_exposure_of_a_new_origin_period(wuthrich_merz, decay):
    X, y, _ = wuthrich_merz
    prior = CapeCod(exposure="premium", decay=decay)
    cc = BornhuetterFerguson(ChainLadder(), prior=prior).fit(X, y)
    latest = later_diagonal(cc, new_origin=10, claims=6e6).with_columns(
        premium=pl.Series([None] * 10 + [16e6], dtype=pl.Float64)
    )
    result = cc.predict_ultimate(latest=latest)
    if decay == 0:
        # Only the origin period itself counts, and it is not in the fit.
        assert result["origin"].to_list() == list(range(10))
        return
    # The loss ratio is the estimate of fit for this origin period: the
    # training data, weighted by the distance to it.
    weight = decay ** (10 - np.arange(10))
    claims = cc.latest_["latest"].to_numpy()
    used_up = (cc.prior_["developed"] * cc.prior_["exposure"]).to_numpy()
    kappa = (weight @ claims) / (weight @ used_up)
    if decay == 1:
        assert kappa == pytest.approx(cc.prior_["loss_ratio"][0], rel=RTOL)
    z = 1 / products(cc.estimator_.factors_, [0], end=9)[0]
    assert result["ultimate"][-1] == pytest.approx(
        6e6 + (1 - z) * kappa * 16e6, rel=RTOL
    )
    # The origin periods of the training data keep their prior.
    known = cc.predict_ultimate(latest=latest.head(10))
    assert_frame_equal(result.head(10), known)


@pytest.mark.parametrize(
    ("prior", "column", "values", "error", "match"),
    [
        (
            "frame",
            "prior",
            [-1.0, 1e6],
            ValueError,
            "'prior' of latest must have non-n",
        ),
        ("frame", "prior", [1e6, float("inf")], ValueError, "non-negative finite"),
        ("frame", "prior", ["a", "b"], TypeError, "'prior' of latest must be numeric"),
        (
            "ratio",
            "premium",
            [0.0, 1e6],
            ValueError,
            "'premium' of latest must have po",
        ),
        ("ratio", "premium", [float("nan"), 1e6], ValueError, "positive finite values"),
        (
            "ratio",
            "premium",
            [True, False],
            TypeError,
            "'premium' of latest must be nu",
        ),
    ],
)
def test_invalid_prior_of_given_cells(
    wuthrich_merz, prior, column, values, error, match
):
    X, y, frame = wuthrich_merz
    prior = frame if prior == "frame" else LossRatio(0.7, exposure="premium")
    bf = BornhuetterFerguson(ChainLadder(), prior=prior).fit(X, y)
    latest = bf.latest_.tail(2).with_columns(pl.Series(column, values))
    for predict in (bf.predict_ultimate, bf.predict_development, bf.predict_cashflow):
        with pytest.raises(error, match=match):
            predict(latest=latest)
    # A prior of zero is one: nothing is expected any more.
    if column == "prior":
        zero = bf.latest_.tail(2).with_columns(prior=0.0)
        assert bf.predict_ultimate(latest=zero)["reserve"].to_list() == [0.0, 0.0]


def test_bornhuetter_ferguson_with_groups(two_lobs):
    X, y, prior = two_lobs
    motor = prior.filter(lob="motor")
    bf = BornhuetterFerguson(ChainLadder(group_by="lob"), prior=motor, n_iter=2)
    bf.fit(X, y)
    # A group without any prior is left out as a whole.
    assert bf.predict_ultimate(as_of=8, total=True)["lob"].to_list() == ["motor"]
    assert bf.predict_cashflow(as_of=2005)["lob"].unique().to_list() == ["motor"]
    old = (X["lob"] == "motor") & (X["origin"] + X["dev"] - 1 <= 8)
    fixed = with_fitted_factors(bf.estimator_, X.filter(old), y.filter(old))
    expected = BornhuetterFerguson(
        ChainLadder(group_by="lob", factors=fixed.factors), prior=motor, n_iter=2
    ).fit(X.filter(old), y.filter(old))
    assert_frame_equal(bf.predict_ultimate(as_of=8), expected.predict_ultimate())

    # If no origin period at all has a prior, there is no sum, with groups
    # as without.
    mortgage = bf.latest_.filter(lob="mortgage")
    assert bf.predict_ultimate(latest=mortgage).height == 0
    match = "sum over all origin periods.*\n  {'lob': 'mortgage', 'origin': 2001}"
    with pytest.raises(ValueError, match=match):
        bf.predict_ultimate(latest=mortgage, total=True)
    with pytest.raises(ValueError, match=match):
        bf.predict_cashflow(latest=mortgage)
    # The prior of given cells belongs to their group.
    given = mortgage.with_columns(prior=3e6)
    result = bf.predict_ultimate(latest=given, total=True)
    assert result["lob"].to_list() == ["mortgage"]
    no_value = pl.lit(None, dtype=pl.Float64)
    both = pl.concat(
        [bf.latest_.filter(lob="motor").with_columns(prior=no_value), given]
    )
    assert_frame_equal(
        bf.predict_ultimate(latest=both, total=True).filter(lob="mortgage"), result
    )


def test_parameters_changed_after_fit_do_not_change_the_prediction(wuthrich_merz):
    X, y, _ = wuthrich_merz
    prior = LossRatio(0.7, exposure="premium")
    bf = BornhuetterFerguson(ChainLadder(), prior=prior, n_iter=2).fit(X, y)
    latest = later_diagonal(bf, new_origin=10, claims=6e6).with_columns(
        premium=pl.Series([None] * 10 + [16e6], dtype=pl.Float64)
    )
    before = (bf.predict_ultimate(), bf.predict_ultimate(latest=latest))
    bf.set_params(n_iter=1)
    prior.set_params(loss_ratio=0.9, exposure="other")
    assert_frame_equal(bf.predict_ultimate(), before[0])
    assert_frame_equal(bf.predict_ultimate(latest=latest), before[1])


def test_bornhuetter_ferguson_start_does_not_change_the_end_of_development(
    taylor_ashe,
):
    X, y = taylor_ashe
    weight = X.select(pl.when(dev=10).then(0.0).otherwise(1.0)).to_series()
    prior = pl.DataFrame({"origin": range(1, 11), "prior": [5e6] * 10})
    bf = BornhuetterFerguson(ChainLadder(), prior=prior)
    bf.fit(X, y, sample_weight=weight)
    match = r"The following lag \(and possibly later ones\) has none:\n  {'dev': 10}"
    latest = bf.latest_.filter(pl.col("origin").is_in([4, 5]))
    for start in ({"as_of": 9}, {"as_of": 4}, {"latest": latest}):
        for predict in (bf.predict_ultimate, bf.predict_development):
            with pytest.raises(ValueError, match=match):
                predict(**start)


def test_bornhuetter_ferguson_has_no_standard_errors(wuthrich_merz):
    X, y, prior = wuthrich_merz
    bf = BornhuetterFerguson(ChainLadder(), prior=prior).fit(X, y)
    with pytest.raises(ValueError, match="Standard errors are not available with as_"):
        bf.predict_ultimate(as_of=5, return_std=True)
    with pytest.raises(NotImplementedError, match="not available for Bornhuetter"):
        bf.predict_ultimate(latest=bf.latest_, return_std=True)
