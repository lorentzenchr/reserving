import pickle
import warnings

import numpy as np
import polars as pl
import pytest
import sklearn
from numpy.testing import assert_allclose, assert_array_equal
from polars.testing import assert_frame_equal
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import FitFailedWarning
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_gamma_deviance,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score, cross_validate
from sklearn.pipeline import Pipeline

from reserving import (
    ChainLadder,
    DiagonalSplit,
    WhittakerHenderson,
    make_scorer,
    to_incremental,
)
from reserving._model_selection import _key_parameters
from reserving.datasets import load_mortgage, load_taylor_ashe

from ._helpers import random_triangle, stack


@pytest.fixture
def two_lobs():
    df = stack(motor=load_taylor_ashe(), mortgage=load_mortgage())
    return df.drop("claims"), df["claims"]


# ----------------------------------------------------------------------------
# DiagonalSplit
# ----------------------------------------------------------------------------
def test_diagonal_split(taylor_ashe):
    X, _ = taylor_ashe
    cv = DiagonalSplit(n_splits=3)
    assert cv.get_n_splits() == 3
    assert cv.get_n_splits(X, None, None) == 3
    splits = list(cv.split(X))
    assert len(splits) == 3
    position = (X["origin"] + X["dev"]).to_numpy()
    for (train, test), cut in zip(splits, [8, 9, 10], strict=True):
        assert train.dtype == np.intp
        assert test.dtype == np.intp
        # Train on everything up to a diagonal, test on the next one.
        assert sorted(train) == np.flatnonzero(position <= cut).tolist()
        assert set(position[test]) == {cut + 1}
        test_cells = X[test]
        # The new origin period has no previous cell to start from, and the
        # next lag of the oldest origin period has no factor.
        assert test_cells["origin"].sort().to_list() == list(range(2, cut))
        assert test_cells["dev"].max() == cut - 1
        assert test_cells["dev"].min() == 2
    # The last split tests on the latest diagonal.
    assert position[splits[-1][1]].max() == position.max()


@pytest.mark.parametrize("test_size", [1, 2, 3])
@pytest.mark.parametrize("group_by", [None, "lob"])
def test_test_cells_can_be_predicted(taylor_ashe, two_lobs, test_size, group_by):
    X, y = taylor_ashe if group_by is None else two_lobs
    cv = DiagonalSplit(
        n_splits=2, test_size=test_size, group_by=group_by, diagonals="calendar"
    )
    for train, test in cv.split(X):
        assert len(set(train) & set(test)) == 0
        assert len(set(test)) == len(test) > 0
        cl = ChainLadder(group_by=group_by).fit(X[train], y[train])
        y_pred = cl.predict(X[test])
        assert np.isfinite(y_pred).all()
        # None of them is a training cell.
        assert not np.any(y_pred == y[test].to_numpy())


@pytest.mark.parametrize("n_origins", [4, 5, 8])
@pytest.mark.parametrize("n_splits", [1, 2])
@pytest.mark.parametrize("test_size", [1, 2])
def test_diagonal_split_for_triangles_of_any_size(n_origins, n_splits, test_size):
    """Every test cell is a later cell that the training set can predict."""
    if n_splits * test_size > n_origins - 2:
        pytest.skip("too few diagonals")
    df = random_triangle(np.random.default_rng(n_origins), n_origins)
    X, y = df.select("origin", "dev"), df["claims"]
    position = (X["origin"] + X["dev"]).to_numpy()
    splits = list(DiagonalSplit(n_splits, test_size=test_size).split(X))
    assert len(splits) == n_splits
    for train, test in splits:
        assert position[test].min() > position[train].max()
        cl = ChainLadder().fit(X[train], y[train])
        assert np.isfinite(cl.predict(X[test])).all()
    # With one diagonal per test set, the last one is the latest diagonal. With
    # more, the later diagonals of a test set may need factors of lags that the
    # training set has not reached yet.
    if test_size == 1:
        assert position[splits[-1][1]].max() == position.max()


def test_diagonal_split_test_size(taylor_ashe):
    X, _ = taylor_ashe
    position = (X["origin"] + X["dev"]).to_numpy()
    splits = list(DiagonalSplit(n_splits=2, test_size=3).split(X))
    for (train, test), cut in zip(splits, [5, 8], strict=True):
        assert position[train].max() == cut
        assert set(position[test]) == {cut + 1, cut + 2, cut + 3}


def test_diagonal_split_groups(two_lobs):
    """All groups share the calendar time, i.e. are split at the same diagonals."""
    X, _ = two_lobs
    # Mortgage ends one diagonal earlier than motor.
    position = (X["origin"] + X["dev"]).to_numpy()
    lob = X["lob"].to_numpy()
    cv = DiagonalSplit(2, group_by="lob", diagonals="calendar")
    (train, test), (last_train, last_test) = cv.split(X)
    assert position[train].max() == 9
    assert set(position[test]) == {10}
    assert set(lob[test]) == {"motor", "mortgage"}
    assert set(position[last_test]) == {11}
    assert set(lob[last_test]) == {"motor"}
    assert set(lob[last_train]) == {"motor", "mortgage"}
    # Reachable lags are determined per group.
    first_test = X[test]
    assert first_test.filter(lob="motor")["dev"].max() == 8
    assert first_test.filter(lob="mortgage")["dev"].max() == 8


def test_diagonal_split_asks_how_to_align_groups(two_lobs, taylor_ashe):
    """Groups that end on different diagonals need a decision of the user."""
    X, _ = two_lobs
    with pytest.raises(ValueError, match="end on different diagonals") as error:
        list(DiagonalSplit(2, group_by="lob").split(X))
    message = str(error.value)
    assert "{'lob': 'mortgage'}: 1" in message
    assert "diagonals='calendar'" in message
    assert "diagonals='group'" in message
    with pytest.raises(ValueError, match="diagonals must be 'calendar', 'group'"):
        list(DiagonalSplit(2, group_by="lob", diagonals="origin").split(X))

    # Groups that end on the same diagonal need none: all choices agree.
    X, _ = taylor_ashe
    same = pl.concat([X.with_columns(lob=pl.lit(name)) for name in ("a", "b")])
    splits = {
        diagonals: list(
            DiagonalSplit(2, group_by="lob", diagonals=diagonals).split(same)
        )
        for diagonals in (None, "calendar", "group")
    }
    for diagonals in ("calendar", "group"):
        for (train, test), (expected_train, expected_test) in zip(
            splits[diagonals], splits[None], strict=True
        ):
            assert_array_equal(train, expected_train)
            assert_array_equal(test, expected_test)
    # Without groups, the parameter has no effect.
    for (train, test), (expected_train, expected_test) in zip(
        DiagonalSplit(2, diagonals="group").split(X),
        DiagonalSplit(2).split(X),
        strict=True,
    ):
        assert_array_equal(train, expected_train)
        assert_array_equal(test, expected_test)


def test_diagonal_split_per_group(two_lobs):
    """With diagonals='group', every group is split as if it were alone."""
    X, _ = two_lobs
    X = X.with_row_index("row")
    cv = DiagonalSplit(2, test_size=2, group_by="lob", diagonals="group")
    splits = list(cv.split(X.drop("row")))
    for lob in ("motor", "mortgage"):
        alone = X.filter(lob=lob)
        expected = DiagonalSplit(2, test_size=2).split(alone.select("origin", "dev"))
        for (train, test), (alone_train, alone_test) in zip(
            splits, expected, strict=True
        ):
            is_lob = X["lob"].to_numpy() == lob
            assert_array_equal(
                train[is_lob[train]], alone["row"].to_numpy()[alone_train]
            )
            assert_array_equal(test[is_lob[test]], alone["row"].to_numpy()[alone_test])
    # Mortgage ends one diagonal earlier than motor and is still tested last.
    last_test = X[splits[-1][1]]
    assert last_test.filter(lob="mortgage")["dev"].len() > 0
    position = last_test.select(p=pl.col("origin") + pl.col("dev"), lob="lob")
    assert position.filter(lob="motor")["p"].max() == 11
    assert position.filter(lob="mortgage")["p"].max() == 10


def test_diagonal_split_origin_length():
    """Annual origin periods with quarterly development."""
    rows = [(year, quarter) for year in range(3) for quarter in range(12 - 4 * year)]
    X = pl.DataFrame(rows, schema=["origin", "dev"], orient="row")
    position = (4 * X["origin"] + X["dev"]).to_numpy()
    cv = DiagonalSplit(n_splits=2, test_size=2, origin_length=4)
    (train, test), (last_train, last_test) = cv.split(X)
    assert position[train].max() == 7
    assert set(position[test]) == {8, 9}
    assert position[last_train].max() == 9
    assert set(position[last_test]) == {10, 11}
    # Year 2 starts after the first training set, so it has no cell to start
    # from in the first test set.
    assert X[test].filter(origin=2).rows() == []
    assert X[last_train].filter(origin=2).rows() == [(2, 0), (2, 1)]
    assert X[last_test].filter(origin=2).rows() == [(2, 2), (2, 3)]


def test_diagonal_split_other_columns_and_row_order(taylor_ashe):
    X, _ = taylor_ashe
    shuffled = X.sample(fraction=1.0, shuffle=True, seed=0).rename(
        {"origin": "year", "dev": "lag"}
    )
    cv = DiagonalSplit(n_splits=2, origin="year", dev="lag")
    for (train, test), (ref_train, ref_test) in zip(
        cv.split(shuffled), DiagonalSplit(n_splits=2).split(X), strict=True
    ):
        assert sorted(shuffled[train].rows()) == sorted(X[ref_train].rows())
        assert sorted(shuffled[test].rows()) == sorted(X[ref_test].rows())


def test_diagonal_split_errors(taylor_ashe):
    X, _ = taylor_ashe
    with pytest.raises(ValueError, match="Split 1 of 9 has an empty training or test"):
        list(DiagonalSplit(n_splits=9).split(X))
    with pytest.raises(ValueError, match="too few diagonals for n_splits=3 and test"):
        list(DiagonalSplit(n_splits=3, test_size=4).split(X))
    assert len(list(DiagonalSplit(n_splits=8).split(X))) == 8
    for params in (
        *({"n_splits": 0}, {"test_size": 0}, {"origin_length": 1.5}),
        *({"n_splits": True}, {"test_size": 1.0}),
    ):
        with pytest.raises(ValueError, match="must be a positive integer"):
            list(DiagonalSplit(**params).split(X))
    with pytest.raises(ValueError, match="X has no rows"):
        list(DiagonalSplit().split(X.clear()))
    with pytest.raises(ValueError, match=r"X is missing the columns \['lob'\]"):
        list(DiagonalSplit(group_by="lob").split(X))
    with pytest.raises(TypeError, match=r"X must be a polars\.DataFrame"):
        list(DiagonalSplit().split(X.to_numpy()))


def _ragged_triangles(rng: np.random.Generator) -> pl.DataFrame:
    """Groups of different size whose origin periods start at any lag."""
    rows = []
    for group in range(int(rng.integers(1, 4))):
        n = int(rng.integers(3, 9))
        for origin in range(n):
            first = int(rng.integers(1, max(2, n - origin)))
            cumulative = 0.0
            for dev in range(1, n - origin + 1):
                cumulative += rng.uniform(50, 150) * 0.6**dev
                if dev >= first:
                    rows.append((group, origin, dev, cumulative))
    return pl.DataFrame(rows, schema=["lob", "origin", "dev", "claims"], orient="row")


@pytest.mark.parametrize("diagonals", ["calendar", "group"])
@pytest.mark.parametrize("seed", range(40))
def test_test_cells_of_ragged_triangles_can_be_predicted(seed, diagonals):
    """Origin periods that start late leave gaps in the lags with a factor."""
    df = _ragged_triangles(np.random.default_rng(seed))
    X, y = df.drop("claims"), df["claims"]
    n_splits = 0
    for params in ({"n_splits": 1}, {"n_splits": 2}, {"n_splits": 2, "test_size": 2}):
        try:
            cv = DiagonalSplit(**params, group_by="lob", diagonals=diagonals)
            splits = list(cv.split(X))
        except ValueError as error:
            assert "has an empty training or test set" in str(error)
            continue
        for train, test in splits:
            n_splits += 1
            cl = ChainLadder(group_by="lob").fit(X[train], y[train])
            assert np.isfinite(cl.predict(X[test])).all()
            # No cell is tested that the model was trained on.
            assert np.intersect1d(train, test).size == 0
    # Guard against a test that tests nothing.
    assert n_splits > 0 or df.height < 12


def _with_zeros(df: pl.DataFrame, rng: np.random.Generator) -> pl.DataFrame:
    """Set the first cells of some origin periods to zero, or almost zero."""
    df = df.sort("lob", "origin", "dev").with_columns(
        _draw=pl.Series(rng.integers(-9, 4, size=df.height)),
        _zero=pl.Series(rng.choice([0.0, 1e-17, -1e-17], size=df.height)),
    )
    # The same number of zeros for all cells of an origin period.
    n_zeros = pl.col("_draw").first().over("lob", "origin")
    index = pl.int_range(pl.len()).over("lob", "origin")
    return df.with_columns(
        claims=pl.when(index < n_zeros).then("_zero").otherwise("claims")
    ).drop("_draw", "_zero")


@pytest.mark.parametrize("diagonals", ["calendar", "group"])
def test_test_cells_of_triangles_with_zeros_can_be_developed(diagonals):
    """With the values, no test cell is developed from zero or lacks a factor."""
    n_splits, n_left_out = 0, 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        df = _with_zeros(_ragged_triangles(rng), rng)
        X, y = df.drop("claims"), df["claims"]
        for params in ({"n_splits": 1}, {"n_splits": 2, "test_size": 2}):
            cv = DiagonalSplit(**params, group_by="lob", diagonals=diagonals)
            try:
                splits = list(cv.split(X, y))
            except ValueError as error:
                assert "has an empty training or test set" in str(error)
                continue
            without_values = list(cv.split(X))
            for (train, test), (_, larger) in zip(splits, without_values, strict=True):
                n_splits += 1
                n_left_out += len(larger) - len(test)
                assert np.isin(test, larger).all()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    cl = ChainLadder(group_by="lob").fit(X[train], y[train])
                predicted = cl.predict(X[test])
                assert np.isfinite(predicted).all()
                assert (predicted > 0).all()
    # Guard against a test that tests nothing.
    assert n_splits > 40
    assert n_left_out > 40


def test_diagonal_split_leaves_out_origin_periods_at_zero(raa):
    """Chain ladder predicts zero for them, whatever its parameters."""
    X, y = raa
    is_cell = (pl.col("origin") == 1988) & (pl.col("dev") == 1)
    cv = DiagonalSplit(n_splits=3)
    without_values = list(cv.split(X))
    assert [len(test) for _, test in without_values] == [6, 7, 8]
    assert [len(test) for _, test in cv.split(X, y)] == [6, 7, 8]
    # Also a rounding error of zero is zero, as in `fit`.
    for value in (0.0, 5.6e-17, -5.6e-17):
        claims = X.select(y=pl.when(is_cell).then(value).otherwise(y))["y"]
        splits = list(cv.split(X, claims))
        for (train, _), (expected, _) in zip(splits, without_values, strict=True):
            assert_array_equal(train, expected)
        assert [len(test) for _, test in splits] == [6, 6, 8]
        # In the second split, 1988 has a single training cell, which is zero.
        left_out = X[without_values[1][1]].join(
            X[splits[1][1]], on=["origin", "dev"], how="anti"
        )
        assert left_out.rows() == [(1988, 2)]
    # An integer has no rounding error.
    cents = (y * 1e12).cast(pl.Int64)
    claims = X.select(y=pl.when(is_cell).then(1).otherwise(cents))["y"]
    assert [len(test) for _, test in cv.split(X, claims)] == [6, 7, 8]
    assert [len(test) for _, test in cv.split(X, claims.cast(pl.Float64))] == [6, 6, 8]

    with pytest.raises(ValueError, match="y has 3 elements, but X has 55 rows"):
        list(cv.split(X, [1.0, 2.0, 3.0]))


def test_diagonal_split_needs_links_from_a_positive_value():
    """A lag whose training links all start from zero has no factor."""
    df = pl.DataFrame(
        {
            "origin": [1, 1, 1, 1, 2, 2, 2, 3, 3, 4],
            "dev": [1, 2, 3, 4, 1, 2, 3, 1, 2, 1],
            "claims": [0.0, 5.0, 9.0, 10.0, 0.0, 7.0, 14.0, 4.0, 6.0, 3.0],
        }
    )
    X, y = df.drop("claims"), df["claims"]
    cv = DiagonalSplit(n_splits=1)
    ((train, test),) = cv.split(X, y)
    ((_, test_without_values),) = cv.split(X)
    assert X[test].rows() == [(2, 3)]
    assert X[test_without_values].rows() == [(2, 3), (3, 2)]
    with pytest.warns(UserWarning, match="have no factor"):
        cl = ChainLadder().fit(X[train], y[train])
    assert cl.predict(X[test]) == pytest.approx([7 * 9 / 5])
    with pytest.raises(ValueError, match="needs a development factor"):
        cl.predict(X[test_without_values])


def test_group_without_link_is_left_out_of_a_split(taylor_ashe):
    """E.g. a line of business that is too young at the time of an early split."""
    X, y = taylor_ashe
    df = X.with_columns(claims=y)
    # The young triangle has its first diagonal where the old one has its 8th.
    young = df.filter(pl.col("origin") >= 8)
    both = stack(old=df, young=young)
    X, y = both.drop("claims"), both["claims"]
    assert both.filter(lob="young").height == 6
    splits = list(DiagonalSplit(n_splits=2, group_by="lob").split(X))
    in_train = [X[train]["lob"].unique().sort().to_list() for train, _ in splits]
    in_test = [X[test]["lob"].unique().sort().to_list() for _, test in splits]
    # In the first split, the young group has a single diagonal in the training
    # data: no link, no factor, no model.
    assert in_train == [["old"], ["old", "young"]]
    assert in_test == [["old"], ["old", "young"]]
    for train, test in splits:
        cl = ChainLadder(group_by="lob").fit(X[train], y[train])
        assert np.isfinite(cl.predict(X[test])).all()


def test_diagonal_split_validates_the_triangle(taylor_ashe, two_lobs):
    """The same rules as in `fit`, so that mistakes show up before any fit."""
    X, _ = two_lobs
    # Several triangles without group_by.
    with pytest.raises(ValueError, match="duplicate cells") as excinfo:
        list(DiagonalSplit().split(X))
    assert "DiagonalSplit needs the columns that identify them as group_by" in str(
        excinfo.value
    )
    X, _ = taylor_ashe
    sparse = X.filter(~((pl.col("origin") == 4) & (pl.col("dev") > 5)))
    with pytest.raises(ValueError, match="must all be observed up to the latest"):
        list(DiagonalSplit().split(sparse))
    with pytest.raises(ValueError, match="must be consecutive integers"):
        list(DiagonalSplit().split(X.filter(pl.col("dev") != 2)))


def test_diagonal_split_repr():
    assert repr(DiagonalSplit(2, group_by="lob")) == (
        "DiagonalSplit(n_splits=2, test_size=1, origin='origin', dev='dev', "
        "group_by='lob', origin_length=1, diagonals=None)"
    )


# ----------------------------------------------------------------------------
# make_scorer
# ----------------------------------------------------------------------------
@pytest.fixture
def backtest(two_lobs):
    """A model fitted on all but the latest 2 diagonals, and these as test set."""
    X, y = two_lobs
    train, test = next(
        iter(
            DiagonalSplit(1, test_size=2, group_by="lob", diagonals="calendar").split(X)
        )
    )
    cl = ChainLadder(group_by="lob").fit(X[train], y[train])
    X_test, y_test = X[test], y[test]
    frame = X_test.with_columns(actual=y_test, predicted=pl.Series(cl.predict(X_test)))
    return cl, X_test, y_test, frame


def test_scorer_per_cell(backtest):
    cl, X_test, y_test, frame = backtest
    scorer = make_scorer(mean_absolute_error, group_by="lob")
    expected = (frame["actual"] - frame["predicted"]).abs().mean()
    assert_allclose(scorer(cl, X_test, y_test), -expected)
    assert isinstance(scorer(cl, X_test, y_test), float)


def test_scorer_sign_and_kwargs(backtest):
    cl, X_test, y_test, frame = backtest
    scorer = make_scorer(r2_score, greater_is_better=True, group_by="lob")
    assert_allclose(
        scorer(cl, X_test, y_test), r2_score(frame["actual"], frame["predicted"])
    )
    # Additional arguments are passed to the metric.
    weights = np.arange(1.0, frame.height + 1)
    scorer = make_scorer(mean_squared_error, group_by="lob", sample_weight=weights)
    expected = mean_squared_error(
        frame["actual"], frame["predicted"], sample_weight=weights
    )
    assert_allclose(scorer(cl, X_test, y_test), -expected)


def test_scorer_latest_cells(backtest):
    """The latest cell of an origin period is the best proxy of its ultimate."""
    cl, X_test, y_test, frame = backtest
    scorer = make_scorer(mean_absolute_percentage_error, cells="latest", group_by="lob")
    latest = frame.filter(pl.col("dev") == pl.col("dev").max().over("lob", "origin"))
    assert latest.height < frame.height
    assert latest.height == frame.select("lob", "origin").n_unique()
    expected = (
        ((latest["actual"] - latest["predicted"]) / latest["actual"]).abs().mean()
    )
    assert_allclose(scorer(cl, X_test, y_test), -expected)


def test_scorer_incremental(backtest, two_lobs):
    cl, X_test, y_test, frame = backtest
    X, y = two_lobs
    scorer = make_scorer(mean_absolute_error, scale="incremental", group_by="lob")
    cells = ["lob", "origin", "dev"]
    actual = to_incremental(X.with_columns(actual=y), "actual", group_by="lob")
    predicted = cl.predict_development().select(*cells, predicted="incremental")
    expected = (
        X_test.join(actual, on=cells, how="left")
        .join(predicted, on=cells, how="left")
        .select((pl.col("actual") - pl.col("predicted")).abs().mean())
        .item()
    )
    assert_allclose(scorer(cl, X_test, y_test), -expected)
    # The first diagonal of the test set compares against training cells, so the
    # error of its increment is the error of its cumulative value.
    first = frame.filter(pl.col("origin") + pl.col("dev") == 10)
    is_first = (X_test["origin"] + X_test["dev"] == 10).to_numpy()
    assert_allclose(
        scorer(cl, X_test.filter(is_first), y_test.filter(is_first)),
        -(first["actual"] - first["predicted"]).abs().mean(),
    )
    # Cells beyond the end of development are refused, as in `predict`.
    beyond = pl.DataFrame({"lob": ["motor"], "origin": [3], "dev": [11]})
    with pytest.raises(ValueError, match="neither in the training data nor between"):
        scorer(cl, beyond, [1.0])
    # The second diagonal alone lacks the actual values of the first.
    with pytest.raises(ValueError, match="previous cell is neither in X nor in the"):
        scorer(cl, X_test.filter(~is_first), y_test.filter(~is_first))


def test_scorer_incremental_on_training_cells(taylor_ashe):
    """The first cell of an origin period has no previous cell."""
    X, y = taylor_ashe
    cl = ChainLadder().fit(X, y)
    scorer = make_scorer(mean_absolute_error, scale="incremental")
    assert scorer(cl, X, y) == 0
    assert scorer(cl, X.cast(pl.UInt8), y) == 0
    scorer = make_scorer(lambda y_true, y_pred: y_true.sum(), scale="incremental")
    assert_allclose(scorer(cl, X, y), -cl.latest_["latest"].sum())
    # The actual previous value is that of X, where X has the previous cell.
    assert_allclose(scorer(cl, X, 2 * y), -2 * cl.latest_["latest"].sum())


@pytest.mark.parametrize(
    "by", [["origin"], ["lob"], "lob", ["lob", "origin"], ["dev"], []]
)
def test_scorer_aggregation(backtest, by):
    """Errors within an aggregate may offset each other."""
    cl, X_test, y_test, frame = backtest
    scorer = make_scorer(mean_absolute_error, by=by, group_by="lob")
    if by:
        sums = frame.group_by(by).agg(pl.col("actual", "predicted").sum()).sort(by)
    else:
        sums = frame.select(pl.col("actual", "predicted").sum())
    expected = (sums["actual"] - sums["predicted"]).abs().mean()
    assert_allclose(scorer(cl, X_test, y_test), -expected)
    per_cell = make_scorer(mean_absolute_error, group_by="lob")(cl, X_test, y_test)
    assert scorer(cl, X_test, y_test) != per_cell


def test_scorer_aggregation_by_other_column(backtest):
    cl, X_test, y_test, frame = backtest
    calendar = pl.col("origin") + pl.col("dev")
    scorer = make_scorer(mean_absolute_error, by=["lob", "calendar"], group_by="lob")
    sums = frame.group_by("lob", calendar).agg(pl.col("actual", "predicted").sum())
    expected = (sums["actual"] - sums["predicted"]).abs().mean()
    score = scorer(cl, X_test.with_columns(calendar=calendar), y_test)
    assert_allclose(score, -expected)
    with pytest.raises(ValueError, match=r"X is missing the columns \['calendar'\]"):
        scorer(cl, X_test, y_test)


def test_scorer_takes_the_key_columns_from_the_estimator(backtest, two_lobs):
    cl, X_test, y_test, frame = backtest
    expected = -mean_absolute_error(frame["actual"], frame["predicted"])
    for kwargs in ({}, {"group_by": "lob"}, {"group_by": ["lob"], "origin": "origin"}):
        scorer = make_scorer(mean_absolute_error, **kwargs)
        assert_allclose(scorer(cl, X_test, y_test), expected)
    # Latest cells and increments are per origin period of a group.
    latest = frame.filter(pl.col("dev") == pl.col("dev").max().over("lob", "origin"))
    assert_allclose(
        make_scorer(mean_absolute_error, cells="latest")(cl, X_test, y_test),
        -mean_absolute_error(latest["actual"], latest["predicted"]),
    )
    assert make_scorer(mean_absolute_error, scale="incremental")(
        cl, X_test, y_test
    ) == make_scorer(mean_absolute_error, scale="incremental", group_by="lob")(
        cl, X_test, y_test
    )

    # A contradiction is an error instead of a score of something else.
    for kwargs, message in (
        (
            {"group_by": []},
            r"made with group_by=\[\], but the estimator has group_by='lob'",
        ),
        ({"group_by": "dev2"}, "made with group_by='dev2', but the estimator has"),
        ({"origin": "uw"}, "made with origin='uw', but the estimator has origin='ori"),
        ({"dev": "lag"}, "made with dev='lag', but the estimator has dev='dev'"),
    ):
        with pytest.raises(ValueError, match=message):
            make_scorer(mean_absolute_error, **kwargs)(cl, X_test, y_test)

    # Other column names than the default ones.
    X, y = two_lobs
    renamed = X.rename({"origin": "uw", "dev": "lag", "lob": "company"})
    train, test = next(
        iter(
            DiagonalSplit(
                1, origin="uw", dev="lag", group_by="company", diagonals="group"
            ).split(renamed)
        )
    )
    other = ChainLadder(origin="uw", dev="lag", group_by="company")
    other.fit(renamed[train], y[train])
    reference = ChainLadder(group_by="lob").fit(X[train], y[train])
    scorer = make_scorer(mean_absolute_error, scale="incremental", cells="latest")
    assert_allclose(
        scorer(other, renamed[test], y[test]), scorer(reference, X[test], y[test])
    )


def test_scorer_finds_the_estimator_in_wrappers(backtest, two_lobs):
    cl, X_test, y_test, _ = backtest
    scorer = make_scorer(mean_absolute_error, cells="latest")
    expected = scorer(cl, X_test, y_test)
    X, y = two_lobs
    train, _ = next(
        iter(
            DiagonalSplit(1, test_size=2, group_by="lob", diagonals="calendar").split(X)
        )
    )
    pipeline = Pipeline([("model", ChainLadder(group_by="lob"))])
    pipeline.fit(X[train], y[train])
    assert_allclose(scorer(pipeline, X_test, y_test), expected)
    transformed = TransformedTargetRegressor(ChainLadder(group_by="lob"))
    transformed.fit(X[train], y[train])
    assert_allclose(scorer(transformed, X_test, y_test), expected)
    search = GridSearchCV(
        ChainLadder(group_by="lob"),
        {"alpha": [1.0]},
        cv=DiagonalSplit(1, group_by="lob", diagonals="calendar"),
        scoring=scorer,
    ).fit(X[train], y[train])
    assert_allclose(scorer(search, X_test, y_test), expected)
    # A pipeline without an estimator of this package.
    assert _key_parameters(Pipeline([("model", "passthrough")])) is None
    assert _key_parameters(Pipeline([("a", Pipeline([("b", cl)]))])) == {
        "origin": "origin",
        "dev": "dev",
        "group_by": "lob",
    }


def test_scorer_errors(backtest):
    cl, X_test, y_test, _ = backtest
    with pytest.raises(TypeError, match="metric must be callable"):
        make_scorer("neg_mean_absolute_error")
    with pytest.raises(ValueError, match="cells must be 'all' or 'latest'"):
        make_scorer(mean_absolute_error, cells="ultimate")
    with pytest.raises(ValueError, match="scale must be 'cumulative' or 'incremental'"):
        make_scorer(mean_absolute_error, scale="paid")
    with pytest.raises(ValueError, match="reserved"):
        make_scorer(mean_absolute_error, origin="f")
    with pytest.raises(TypeError, match="origin must be a column name"):
        make_scorer(mean_absolute_error, origin=1)
    with pytest.raises(TypeError, match="dev must be a column name"):
        make_scorer(mean_absolute_error, dev=2.0)
    with pytest.raises(ValueError, match=r"\['_region'\] in by start with an under"):
        make_scorer(mean_absolute_error, by=["origin", "_region"])
    # No iterator: it would be empty at the second call of the scorer.
    for by in (3, ["origin", 1], iter(["origin"])):
        with pytest.raises(TypeError, match="by must be a list of column names"):
            make_scorer(mean_absolute_error, by=by)
    with pytest.raises(TypeError, match="greater_is_better must be True or False"):
        make_scorer(mean_absolute_error, greater_is_better="no")
    # Without the group column, cells cannot be identified.
    with pytest.raises(ValueError, match="y has 3 elements, but X has"):
        make_scorer(mean_absolute_error, group_by="lob")(cl, X_test, y_test[:3])

    class OnlyPredict:
        def predict(self, X):
            return np.zeros(X.height)

    scorer = make_scorer(mean_absolute_error, group_by="lob", scale="incremental")
    with pytest.raises(
        TypeError, match="needs an estimator of this package, which has the training"
    ):
        scorer(OnlyPredict(), X_test, y_test)
    # The cumulative scale only needs `predict`.
    scorer = make_scorer(mean_absolute_error, group_by="lob")
    assert_allclose(scorer(OnlyPredict(), X_test, y_test), -y_test.mean())


def test_scorer_repr_and_pickle(backtest):
    cl, X_test, y_test, _ = backtest
    scorer = make_scorer(
        mean_absolute_error, cells="latest", by=["lob"], group_by="lob"
    )
    assert repr(scorer) == (
        "make_scorer(mean_absolute_error, cells='latest', scale='cumulative', "
        "by=['lob'], weighted=False, greater_is_better=False)"
    )
    restored = pickle.loads(pickle.dumps(scorer))
    assert restored(cl, X_test, y_test) == scorer(cl, X_test, y_test)


@pytest.mark.parametrize("cells", ["all", "latest"])
@pytest.mark.parametrize("scale", ["cumulative", "incremental"])
def test_scorer_weighted(backtest, cells, scale):
    """With weighted=True, the weights of the compared cells go to the metric."""
    cl, X_test, y_test, _ = backtest
    weight = np.linspace(0.5, 2.0, X_test.height)
    weight[[0, 5]] = 0.0  # excluded cells
    kwargs = {"cells": cells, "scale": scale, "group_by": "lob"}
    score = make_scorer(mean_squared_error, weighted=True, **kwargs)(
        cl, X_test, y_test, sample_weight=weight
    )

    # The metric applied by hand to the compared cells.
    keys = ["lob", "origin", "dev"]
    frame = X_test.with_columns(actual=y_test, weight=pl.Series(weight)).join(
        cl.predict_development(), on=keys, how="left", maintain_order="left"
    )
    actual, predicted = "actual", "cumulative"
    if scale == "incremental":
        # Every test cell has its previous cell in the test or the training data.
        known = pl.concat(
            [
                X_test.select(*keys, previous=y_test),
                cl.cells_.select(*keys, previous="value"),
            ]
        ).with_columns(pl.col("dev") + 1)
        frame = frame.join(known, on=keys, how="left", maintain_order="left")
        frame = frame.with_columns(actual=pl.col("actual") - pl.col("previous"))
        predicted = "incremental"
    if cells == "latest":
        frame = frame.filter(pl.col("dev") == pl.col("dev").max().over("lob", "origin"))
    expected = mean_squared_error(
        frame[actual], frame[predicted], sample_weight=frame["weight"]
    )
    assert_allclose(score, -expected)

    if scale == "cumulative" and cells == "all":
        # A weight of 0 is the same as leaving the cell out.
        keep = weight > 0
        score_without = make_scorer(mean_squared_error, weighted=True, **kwargs)(
            cl, X_test.filter(keep), y_test.filter(keep), sample_weight=weight[keep]
        )
        assert_allclose(score, score_without)

    # Without the flag, weights are ignored.
    unweighted = make_scorer(mean_squared_error, **kwargs)
    assert unweighted(cl, X_test, y_test, sample_weight=weight) == unweighted(
        cl, X_test, y_test
    )
    assert unweighted(cl, X_test, y_test) != score


def test_scorer_weighted_errors(backtest):
    cl, X_test, y_test, _ = backtest
    with pytest.raises(TypeError, match="weighted must be True or False, got 1"):
        make_scorer(mean_absolute_error, weighted=1)
    with pytest.raises(ValueError, match=r"only available .* got by=\['origin'\]"):
        make_scorer(mean_absolute_error, weighted=True, by="origin")
    with pytest.raises(ValueError, match="Remove sample_weight from the additional"):
        make_scorer(mean_absolute_error, weighted=True, sample_weight=[1.0])

    with pytest.raises(TypeError, match="needs a metric with the argument sample_"):
        make_scorer(lambda y_true, y_pred: 0.0, weighted=True)
    # Arbitrary keyword arguments are enough to be called with sample_weight.
    make_scorer(lambda y_true, y_pred, **kwargs: 0.0, weighted=True)
    # A callable without signature is given the benefit of the doubt.
    make_scorer(max, weighted=True)

    scorer = make_scorer(mean_absolute_error, weighted=True, group_by="lob")
    with pytest.raises(ValueError, match="weighted=True, but it received no sample_"):
        scorer(cl, X_test, y_test)
    weight = np.ones(X_test.height)
    with pytest.raises(ValueError, match="sample_weight has 3 elements"):
        scorer(cl, X_test, y_test, sample_weight=weight[:3])
    weight[2] = -1.0
    with pytest.raises(ValueError, match="sample_weight must not be negative"):
        scorer(cl, X_test, y_test, sample_weight=weight)
    with pytest.raises(ValueError, match="total sample_weight of 0"):
        scorer(cl, X_test, y_test, sample_weight=np.zeros(X_test.height))
    # A scorer without the flag does not even look at the weights.
    make_scorer(mean_absolute_error, group_by="lob")(
        cl, X_test, y_test, sample_weight="no weights"
    )


@pytest.mark.parametrize("weighted", [False, True])
def test_scorer_metadata_request(weighted):
    """With metadata routing, the scorer wants the weights only if weighted."""
    request = make_scorer(mean_absolute_error, weighted=weighted).get_metadata_routing()
    assert request.score.requests == {"sample_weight": weighted}


# ----------------------------------------------------------------------------
# Together with scikit-learn
# ----------------------------------------------------------------------------
def test_grid_search(taylor_ashe):
    X, y = taylor_ashe
    cv = DiagonalSplit(n_splits=3)
    scorer = make_scorer(mean_absolute_error)
    grid = {"alpha": [0, 1, 2], "last_n": [None, 4]}
    search = GridSearchCV(ChainLadder(), grid, cv=cv, scoring=scorer).fit(X, y)

    assert len(search.cv_results_["params"]) == 6
    assert np.isfinite(search.cv_results_["mean_test_score"]).all()
    # The scores are those of a loop by hand.
    for params, mean_score in zip(
        search.cv_results_["params"], search.cv_results_["mean_test_score"], strict=True
    ):
        scores = []
        for train, test in cv.split(X):
            cl = ChainLadder(**params).fit(X[train], y[train])
            scores.append(-mean_absolute_error(y[test], cl.predict(X[test])))
        assert_allclose(mean_score, np.mean(scores))
    # The best model is refitted on all data.
    best = search.best_estimator_
    assert best.get_params()["alpha"] == search.best_params_["alpha"]
    assert best.cells_.height == X.height
    assert_allclose(search.predict(X), y)
    assert search.best_estimator_.predict_ultimate().height == 10


def test_grid_search_on_a_triangle_with_zeros(raa):
    """Origin periods without claims do not break a relative metric."""
    X, y = raa
    is_zero = pl.col("origin").is_in([1988, 1989]) & (pl.col("dev") == 1)
    claims = X.select(y=pl.when(is_zero).then(0.0).otherwise(y))["y"]
    search = GridSearchCV(
        ChainLadder(),
        {"alpha": [0, 1, 2]},
        cv=DiagonalSplit(n_splits=3),
        scoring=make_scorer(mean_gamma_deviance, cells="latest"),
    )
    # alpha=0 cannot use the links from zero to another value, and says so.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        search.fit(X, claims)
    failed = [w for w in caught if issubclass(w.category, FitFailedWarning)]
    assert len(failed) == 1
    assert "i.e. below 1" in str(failed[0].message)
    scores = search.cv_results_["mean_test_score"]
    assert np.isnan(scores[0])
    assert np.isfinite(scores[1:]).all()
    assert search.best_params_ == {"alpha": 1}
    with pytest.warns(UserWarning, match="2 link.s. start from a value of zero"):
        expected = ChainLadder().fit(X, claims)
    assert_frame_equal(search.best_estimator_.factors_, expected.factors_)

    # Without the values, the test sets contain cells that are predicted as zero.
    cv = list(DiagonalSplit(n_splits=3).split(X))
    search.set_params(cv=cv, param_grid={"alpha": [1, 2]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        search.fit(X, claims)
    assert np.isnan(search.cv_results_["mean_test_score"]).all()


def test_grid_search_nested_parameters_and_groups(two_lobs):
    X, y = two_lobs
    search = GridSearchCV(
        ChainLadder(group_by="lob", smoother=WhittakerHenderson()),
        {
            "smoother__lamb": [0.01, 1.0, 100.0, "reml"],
            "smoother__start_dev": [None, 4],
        },
        cv=DiagonalSplit(n_splits=2, group_by="lob", diagonals="group"),
        scoring={
            "cell": make_scorer(mean_absolute_percentage_error, group_by="lob"),
            "total": make_scorer(mean_absolute_error, by=["lob"], group_by="lob"),
        },
        refit="cell",
        return_train_score=True,
    ).fit(X, y)
    results = search.cv_results_
    assert len(results["params"]) == 8
    assert np.isfinite(results["mean_test_cell"]).all()
    assert np.isfinite(results["mean_test_total"]).all()
    assert len(set(results["mean_test_cell"])) > 1
    # Training cells are returned as observed, so the training score is perfect.
    assert_allclose(results["mean_train_cell"], 0, atol=1e-15)
    assert search.best_estimator_.smoother.lamb == search.best_params_["smoother__lamb"]


def test_grid_search_with_smoother_as_parameter(taylor_ashe):
    grid = {"smoother": [None, WhittakerHenderson(lamb=1.0), WhittakerHenderson()]}
    search = GridSearchCV(
        ChainLadder(),
        grid,
        cv=DiagonalSplit(n_splits=2),
        scoring=make_scorer(mean_squared_error),
    ).fit(*taylor_ashe)
    assert np.isfinite(search.cv_results_["mean_test_score"]).all()


@pytest.mark.parametrize("routing", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_sample_weight_in_grid_search(taylor_ashe, routing, weighted):
    """Weights always go to `fit`, and to the scorer if it is weighted."""
    X, y = taylor_ashe
    # One link is excluded in the training data of the first split, and one on
    # its test diagonal.
    cv = DiagonalSplit(n_splits=2)
    train, test = next(iter(cv.split(X)))
    in_fit = (X["origin"] == 2) & (X["dev"] == 2)
    in_test = (X["origin"] == 4) & (X["dev"] == 6)
    assert in_fit[train].sum() == 1
    assert in_test[test].sum() == 1
    weight = X.select(w=pl.when(in_fit | in_test).then(0.0).otherwise(1.0))["w"]
    search = GridSearchCV(
        ChainLadder(),
        {"alpha": [0, 1]},
        cv=cv,
        scoring=make_scorer(mean_absolute_error, weighted=weighted),
    )
    # No warning in any of the cases.
    if routing:
        # The explicit way of scikit-learn to say where the weights go. The
        # scorer requests them by itself.
        with sklearn.config_context(enable_metadata_routing=True):
            search.estimator.set_fit_request(sample_weight=True)
            search.fit(X, y, sample_weight=weight)
    else:
        search.fit(X, y, sample_weight=weight)

    links = search.best_estimator_.links_
    without_weight = links.filter(pl.col("weight") == 0)
    assert without_weight.select("origin", "dev").rows() == [(2, 2), (4, 6)]
    # The weights are sliced along with the cells in every split.
    scores = search.cv_results_["split0_test_score"]
    for alpha, score in zip([0, 1], scores, strict=True):
        cl = ChainLadder(alpha=alpha)
        cl.fit(X[train], y[train], sample_weight=weight[train])
        predicted = cl.predict(X[test])
        expected = {
            flag: -mean_absolute_error(
                y[test], predicted, sample_weight=weight[test] if flag else None
            )
            for flag in (False, True)
        }
        assert_allclose(score, expected[weighted])
        assert score != expected[not weighted]
        cl.fit(X[train], y[train])
        assert score != -mean_absolute_error(y[test], cl.predict(X[test]))


@pytest.mark.parametrize("function", [cross_val_score, cross_validate])
def test_sample_weight_in_cross_validation(taylor_ashe, function):
    """Without metadata routing, these functions give the scorer no weights."""
    X, y = taylor_ashe
    cv = DiagonalSplit(n_splits=2)
    excluded = (X["origin"] == 4) & (X["dev"] == 6)
    weight = X.select(w=pl.when(excluded).then(0.0).otherwise(1.0))["w"]
    kwargs = {"cv": cv, "params": {"sample_weight": weight}, "error_score": "raise"}

    def scores(estimator, **scorer_kwargs):
        scorer = make_scorer(mean_absolute_error, **scorer_kwargs)
        result = function(estimator, X, y, scoring=scorer, **kwargs)
        return result["test_score"] if isinstance(result, dict) else result

    unweighted = scores(ChainLadder())
    with pytest.raises(ValueError, match="cross_validate only do so with the metadata"):
        scores(ChainLadder(), weighted=True)

    with sklearn.config_context(enable_metadata_routing=True):
        estimator = ChainLadder().set_fit_request(sample_weight=True)
        assert_allclose(scores(estimator), unweighted)
        weighted = scores(estimator, weighted=True)
    # The excluded cell is a test cell of the first split only.
    assert weighted[0] != unweighted[0]
    assert weighted[1] == unweighted[1]


def test_cross_val_score_and_cross_validate(taylor_ashe):
    X, y = taylor_ashe
    cv = DiagonalSplit(n_splits=3)
    scorer = make_scorer(mean_absolute_error, by=[])
    scores = cross_val_score(ChainLadder(), X, y, cv=cv, scoring=scorer)
    assert scores.shape == (3,)
    assert (scores < 0).all()
    results = cross_validate(
        ChainLadder(), X, y, cv=cv, scoring=scorer, return_estimator=True
    )
    assert_allclose(results["test_score"], scores)
    assert [est.cells_.height for est in results["estimator"]] == [28, 36, 45]
    # The default scorer of a regressor works as well: R^2 of the cumulative claims.
    scores = cross_val_score(ChainLadder(), X, y, cv=cv)
    assert ((scores > 0.9) & (scores < 1)).all()


# ----------------------------------------------------------------------------
# Values that are unknown (null)
# ----------------------------------------------------------------------------
def _with_null(y, X, is_cell):
    return X.select(y=pl.when(is_cell).then(None).otherwise(y))["y"]


@pytest.mark.parametrize("diagonals", ["calendar", "group"])
def test_splits_of_triangles_with_unknown_values(diagonals):
    """Every training set can be fitted, and every test cell can be compared."""
    n_splits, n_left_out, n_dropped, n_nothing = 0, 0, 0, 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        df = _ragged_triangles(rng)
        X = df.drop("claims")
        y = _with_null(df["claims"], X, pl.Series(rng.random(df.height) < 0.2))
        for params in ({"n_splits": 1}, {"n_splits": 2, "test_size": 2}):
            cv = DiagonalSplit(**params, group_by="lob", diagonals=diagonals)
            try:
                splits = list(cv.split(X, y))
                without_values = list(cv.split(X))
            except ValueError as error:
                assert "has an empty training or test set" in str(error)
                continue
            for (train, test), (all_rows, larger) in zip(
                splits, without_values, strict=True
            ):
                n_splits += 1
                assert np.isin(train, all_rows).all()
                assert not np.isin(test, train).any()
                # Rows that the training set leaves out are rows without value
                # of the test set.
                dropped = test[np.isin(test, all_rows)]
                assert y[dropped].null_count() == len(dropped)
                n_dropped += len(dropped)
                is_known = y[test].is_not_null().to_numpy()
                n_left_out += len(larger) - is_known.sum()
                assert np.isin(test[is_known], larger).all()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    cl = ChainLadder(group_by="lob").fit(X[train], y[train])
                assert np.isfinite(cl.predict(X[test[is_known]])).all()
                # The scorers leave the cells without value out.
                for scale in ("cumulative", "incremental"):
                    scorer = make_scorer(mean_squared_error, scale=scale)
                    try:
                        assert np.isfinite(scorer(cl, X[test], y[test]))
                    except ValueError as error:
                        assert scale == "incremental"
                        assert "there is nothing to score" in str(error)
                        n_nothing += 1
                    assert scorer(cl, X[train], y[train]) == 0
    # Guard against a test that tests nothing.
    assert n_splits > 40
    assert n_left_out > 40
    assert n_dropped > 20
    assert n_nothing < n_splits / 4


def test_diagonal_split_with_a_diagonal_that_is_unknown(raa):
    """A training set that ends on it is the triangle as at the diagonal before."""
    X, y = raa
    position = X["origin"] + X["dev"]
    y_null = _with_null(y, X, position == 1988)
    cv = DiagonalSplit(n_splits=3)
    sizes = [(len(train), len(test)) for train, test in cv.split(X)]
    assert sizes == [(28, 6), (36, 7), (45, 8)]
    splits = list(cv.split(X, y_null))
    known = [(len(train), y_null[test].count()) for train, test in splits]
    assert known == [(21, 4), (36, 5), (45, 8)]
    # The first training set ends on the unknown diagonal. It leaves it out,
    # and with it the origin period that has no other cell.
    train, test = splits[0]
    assert (position[train] < 1988).all()
    cl = ChainLadder().fit(X[train], y_null[train])
    expected = ChainLadder().fit(X.filter(position < 1988), y.filter(position < 1988))
    assert_frame_equal(cl.factors_, expected.factors_)
    # These 7 cells are rows without value of the test set instead.
    is_known = y_null[test].is_not_null()
    assert sorted(position[test].filter(~is_known)) == [1988] * 7
    # The test cells are predicted over two lags, as far as there are factors.
    cells = X[test].filter(is_known)
    assert cells.rows() == [(1983, 6), (1984, 5), (1985, 4), (1986, 3)]
    assert_allclose(cl.predict(cells), expected.predict(cells))
    scorer = make_scorer(mean_absolute_error)
    assert_allclose(
        scorer(cl, X[test], y_null[test]),
        -np.abs(cl.predict(cells) - y_null[test].filter(is_known).to_numpy()).mean(),
    )
    # None of their increments is known.
    scorer = make_scorer(mean_absolute_error, scale="incremental")
    with pytest.raises(ValueError, match="there is nothing to score"):
        scorer(cl, X[test], y_null[test])
    # The second one has the diagonal within the triangle, where it leaves the
    # lags 7 and 8 without a link.
    train, test = splits[1]
    assert y_null[test].null_count() == 0
    with pytest.warns(UserWarning, match="y contains null") as record:
        cl = ChainLadder().fit(X[train], y_null[train])
    assert "7 cell(s)" in str(record[0].message)
    assert "latest value of the following" not in str(record[0].message)
    assert cl.factors_["dev"].to_list() == [2, 3, 4, 5, 6]
    assert X[test]["dev"].to_list() == [6, 5, 4, 3, 2]
    # The increments only need the factors of the cells that are compared.
    assert np.isfinite(scorer(cl, X[test], y_null[test]))
    with pytest.raises(ValueError, match="needs a development factor"):
        cl.predict_development()

    # A test set of unknown values has nothing to compare.
    with pytest.raises(ValueError, match="Split 1 of 3 has an empty test set") as e:
        list(cv.split(X, _with_null(y, X, position == 1989)))
    assert "values of all its cells are unknown" in str(e.value)
    # With two diagonals per test set after it, the second one has increments.
    cv = DiagonalSplit(n_splits=1, test_size=3)
    train, test = next(iter(cv.split(X, y_null)))
    assert (position[train] < 1988).all()
    assert sorted(position[test].filter(y_null[test].is_null())) == [1988] * 7
    cl = ChainLadder().fit(X[train], y_null[train])
    count = lambda y_true, y_pred: len(y_true)
    # 4, 3 and 2 cells of the diagonals have a factor for every lag.
    for scale, n_cells in (("cumulative", 9), ("incremental", 5)):
        scorer = make_scorer(count, scale=scale, greater_is_better=True)
        assert scorer(cl, X[test], y_null[test]) == n_cells


def test_diagonal_split_tests_an_origin_period_with_unknown_latest_value(raa):
    """It is developed from its latest known value, so its cells are tested."""
    X, y = raa
    is_cell = (pl.col("origin") == 1984) & (pl.col("dev") == 6)
    y_null = _with_null(y, X, is_cell)
    cv = DiagonalSplit(n_splits=1)
    (train, test), (_, expected) = (
        next(iter(cv.split(X, y_null))),
        next(iter(cv.split(X))),
    )
    assert_array_equal(test, expected)
    assert (1984, 7) in X[test].rows()
    assert y_null[train].null_count() == 1
    with pytest.warns(UserWarning, match="'origin': 1984, 'latest_dev': 5"):
        cl = ChainLadder().fit(X[train], y_null[train])
    factors = cl.factors_.filter(pl.col("dev").is_in([6, 7]))["f"].to_numpy()
    cell = pl.DataFrame({"origin": [1984], "dev": [7]})
    assert_allclose(cl.predict(cell), 23425.0 * factors.prod())
    # At zero, it cannot be developed, as an origin period with a latest zero.
    is_zero = (pl.col("origin") == 1984) & (pl.col("dev") <= 5)
    y_zero = X.select(y=pl.when(is_zero).then(0.0).otherwise(y_null))["y"]
    _, test = next(iter(cv.split(X, y_zero)))
    assert (1984, 7) not in X[test].rows()


def test_scorer_leaves_out_cells_that_are_unknown(backtest):
    cl, X_test, y_test, frame = backtest
    unknown = pl.Series(np.arange(X_test.height) % 4 == 1)
    y_null = X_test.select(y=pl.when(unknown).then(None).otherwise(y_test))["y"]
    known = frame.filter(~unknown)
    error = (known["actual"] - known["predicted"]).abs()

    scorer = make_scorer(mean_absolute_error)
    assert_allclose(scorer(cl, X_test, y_null), -error.mean())
    assert scorer(cl, X_test, y_null) == scorer(
        cl, X_test.filter(~unknown), y_test.filter(~unknown)
    )
    # Before the values are summed.
    scorer = make_scorer(mean_absolute_error, by=[])
    assert_allclose(
        scorer(cl, X_test, y_null),
        -abs(known["actual"].sum() - known["predicted"].sum()),
    )
    # The latest cell of an origin period is its latest one with a known value.
    scorer = make_scorer(mean_absolute_error, cells="latest")
    latest = known.filter(pl.col("dev") == pl.col("dev").max().over("lob", "origin"))
    assert latest.height < frame.select("lob", "origin").n_unique()
    assert_allclose(
        scorer(cl, X_test, y_null),
        -(latest["actual"] - latest["predicted"]).abs().mean(),
    )
    # With the weights of the remaining cells.
    weight = np.arange(1.0, X_test.height + 1)
    scorer = make_scorer(mean_absolute_error, weighted=True)
    assert_allclose(
        scorer(cl, X_test, y_null, sample_weight=weight),
        -np.average(error, weights=weight[~unknown.to_numpy()]),
    )
    scorer = make_scorer(mean_absolute_error)
    nothing = pl.Series([None] * X_test.height, dtype=pl.Float64)
    for scale in ("cumulative", "incremental"):
        scorer = make_scorer(mean_absolute_error, scale=scale)
        with pytest.raises(ValueError, match="No cell of X has a known actual value"):
            scorer(cl, X_test, nothing)
    with pytest.raises(ValueError, match="y must not contain NaN or infinite"):
        scorer(cl, X_test, y_null.fill_null(float("nan")))


def test_scorer_incremental_needs_both_values(raa):
    """An increment is unknown if its value or the previous one is unknown."""
    X, y = raa
    is_cell = lambda origin, dev: (pl.col("origin") == origin) & (pl.col("dev") == dev)
    # An unknown latest training value, an unknown value in the test set, and
    # one within the training set.
    y_null = _with_null(y, X, is_cell(1984, 5) | is_cell(1985, 5) | is_cell(1982, 3))
    # The test set without regard to the values.
    train, test = next(iter(DiagonalSplit(1, test_size=2).split(X)))
    with pytest.warns(UserWarning, match="y contains null"):
        cl = ChainLadder().fit(X[train], y_null[train])
    X_test, y_test = X[test], y_null[test]

    scorer = make_scorer(mean_absolute_error, scale="incremental")
    actual = to_incremental(X.with_columns(actual=y_null), "actual")
    predicted = cl.predict_development().select(
        "origin", "dev", predicted="incremental"
    )
    compared = (
        X_test.join(actual, on=["origin", "dev"], how="left")
        .join(predicted, on=["origin", "dev"], how="left")
        .filter(pl.col("actual").is_not_null())
    )
    # Left out: (1984, 6) after the training cell, (1985, 5) and (1985, 6).
    left_out = X_test.join(compared, on=["origin", "dev"], how="anti")
    assert left_out.sort("origin", "dev").rows() == [(1984, 6), (1985, 5), (1985, 6)]
    assert compared["predicted"].null_count() == 0
    assert_allclose(
        scorer(cl, X_test, y_test),
        -(compared["actual"] - compared["predicted"]).abs().mean(),
    )
    # On the cumulative scale, only the cell itself is left out.
    count = make_scorer(lambda y_true, y_pred: len(y_true), greater_is_better=True)
    assert count(cl, X_test, y_test) == X_test.height - 1
    # A previous cell that is no row at all is still an error.
    second = X_test["origin"] + X_test["dev"] == 1991
    with pytest.raises(ValueError, match="previous cell is neither in X nor in the"):
        scorer(cl, X_test.filter(second), y_test.filter(second))

    # On the training cells, the increments around an unknown value are left
    # out: 3 unknown cells, of which the latest one has no cell after it.
    X_train, y_train = X[train], y_null[train]
    count = make_scorer(
        lambda y_true, y_pred: len(y_true), scale="incremental", greater_is_better=True
    )
    assert count(cl, X_train, y_train) == X_train.height - 3
    assert scorer(cl, X_train, y_train) == 0
    assert make_scorer(mean_absolute_error)(cl, X_train, y_train) == 0
    # A value where the training data has none cannot be compared with anything.
    for scale in ("incremental", "cumulative"):
        with pytest.raises(ValueError, match="whose value is unknown") as e:
            make_scorer(mean_absolute_error, scale=scale)(cl, X_train, y[train])
        assert "{'origin': 1982, 'dev': 3}" in str(e.value)


@pytest.mark.parametrize("scale", ["cumulative", "incremental"])
def test_grid_search_on_a_triangle_with_unknown_values(raa, scale):
    X, y = raa
    position = X["origin"] + X["dev"]
    is_cell = lambda origin, dev: (pl.col("origin") == origin) & (pl.col("dev") == dev)
    # Within the triangle, in a test set, and for the cumulative scale a whole
    # diagonal: the increments of the next one are unknown.
    unknown = is_cell(1984, 3) | is_cell(1985, 5)
    if scale == "cumulative":
        unknown = unknown | (position == 1988)
    y_null = _with_null(y, X, unknown)
    search = GridSearchCV(
        ChainLadder(),
        {"alpha": [0, 1, 2]},
        cv=DiagonalSplit(n_splits=3),
        scoring=make_scorer(mean_gamma_deviance, cells="latest")
        if scale == "cumulative"
        else make_scorer(mean_squared_error, scale=scale),
        return_train_score=True,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        search.fit(X, y_null)
    # One warning per fit with a null in its training set, none of them fails.
    assert {str(w.message)[:18] for w in caught} == {"y contains null, i"}
    assert np.isfinite(search.cv_results_["mean_test_score"]).all()
    assert_allclose(search.cv_results_["mean_train_score"], 0, atol=1e-12)
    with pytest.warns(UserWarning, match="y contains null"):
        expected = ChainLadder(**search.best_params_).fit(X, y_null)
    assert_frame_equal(search.best_estimator_.factors_, expected.factors_)
    # The default score leaves out the cells without value as well.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        scores = cross_val_score(ChainLadder(), X, y_null, cv=DiagonalSplit(n_splits=3))
    assert ((scores > 0) & (scores < 1)).all()
