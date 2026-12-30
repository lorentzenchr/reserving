import pickle
import warnings
from decimal import Decimal

import numpy as np
import polars as pl
import pytest
from numpy.testing import assert_allclose
from polars.testing import assert_frame_equal
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, cross_val_score

from reserving import (
    BornhuetterFerguson,
    CapeCod,
    ChainLadder,
    DiagonalSplit,
    LossRatio,
    Tail,
    WhittakerHenderson,
    make_scorer,
)
from reserving.datasets import load_wuthrich_merz

RTOL = 1e-12


@pytest.fixture
def wuthrich_merz():
    """X with premium, y and the priors of the example of Wüthrich and Merz."""
    df = load_wuthrich_merz()
    prior = df.select("origin", "prior").unique().sort("origin")
    return df.select("origin", "dev", "premium"), df["claims"], prior


def shares(factors, latest_dev):
    """Share developed at the lags `latest_dev` by the formula, from `factors_`."""
    f = dict(zip(factors["dev"].to_list(), factors["f"].to_list(), strict=True))
    return np.array([1.0 / np.prod([f[k] for k in f if k > dev]) for dev in latest_dev])


# ----------------------------------------------------------------------------
# Reference values
# ----------------------------------------------------------------------------
# The book rounds to whole numbers and has evidently computed with unrounded
# claims: recomputing its tables from the printed triangle agrees within 1 per
# accident year and within 4 for a total.
BOOK = {"rtol": 0, "atol": 1}
BOOK_TOTAL = {"rtol": 0, "atol": 4}


def test_wuthrich_merz_2008_table_2_4(wuthrich_merz):
    """Bornhuetter-Ferguson, Example 2.11 of Wüthrich and Merz (2008)."""
    X, y, prior = wuthrich_merz
    bf = BornhuetterFerguson(ChainLadder(), prior=prior).fit(X, y)
    # beta^(CL) of the latest lag in percent.
    developed = [100.0, 99.9, 99.8, 99.6, 99.1, 98.4, 97.0, 94.8, 88.0, 59.0]
    ultimate = [
        11148124, 10664316, 10662749, 9761643, 9882350,
        10113777, 9623328, 8830301, 8967375, 10443953,
    ]  # fmt: skip
    reserve = [0, 16124, 26998, 37575, 95434, 178024, 341305, 574089, 1318646, 4768384]
    assert_allclose((100 * bf.prior_["developed"]).round(1), developed, rtol=RTOL)
    result = bf.predict_ultimate()
    assert_allclose(result["ultimate"], ultimate, **BOOK)
    assert_allclose(result["reserve"], reserve, **BOOK)
    total = bf.predict_ultimate(total=True)
    assert_allclose(total["reserve"], 7356580, **BOOK_TOTAL)
    # The chain ladder reserves of Table 2.3 come with the same fit.
    chain_ladder = bf.estimator_.predict_ultimate(total=True)
    assert_allclose(chain_ladder["reserve"], 6047061, **BOOK_TOTAL)


def test_wuthrich_merz_2008_table_4_1(wuthrich_merz):
    """Benktander-Hovinen, Example 4.4 of Wüthrich and Merz (2008)."""
    X, y, prior = wuthrich_merz
    bh = BornhuetterFerguson(ChainLadder(), prior=prior, n_iter=2).fit(X, y)
    ultimate = [
        11148124, 10663319, 10662010, 9758617, 9872305,
        10092581, 9569793, 8711824, 8725026, 9961926,
    ]  # fmt: skip
    assert_allclose(bh.predict_ultimate()["ultimate"], ultimate, **BOOK)
    total = bh.predict_ultimate(total=True)
    assert_allclose(total["reserve"], 6424190, **BOOK_TOTAL)


@pytest.mark.parametrize(
    ("n_iter", "ultimate"),
    [
        (3, [11148124, 10663318, 10662008, 9758606, 9872218,
             10092252, 9568192, 8705711, 8695938, 9764095]),
        (4, [11148124, 10663318, 10662008, 9758606, 9872218,
             10092247, 9568144, 8705395, 8692447, 9682902]),
        (5, [11148124, 10663318, 10662008, 9758606, 9872218,
             10092247, 9568143, 8705379, 8692028, 9649579]),
    ],
)  # fmt: skip
def test_wuthrich_merz_2008_table_4_2(wuthrich_merz, n_iter, ultimate):
    """Iteration of Bornhuetter-Ferguson, Table 4.2 of Wüthrich and Merz (2008)."""
    X, y, prior = wuthrich_merz
    bf = BornhuetterFerguson(ChainLadder(), prior=prior, n_iter=n_iter).fit(X, y)
    assert_allclose(bf.predict_ultimate()["ultimate"], ultimate, **BOOK)


def test_wuthrich_merz_2008_table_4_3(wuthrich_merz):
    """Cape Cod, Example 4.10 of Wüthrich and Merz (2008)."""
    X, y, _ = wuthrich_merz
    cc = BornhuetterFerguson(ChainLadder(), prior=CapeCod(exposure="premium"))
    cc.fit(X, y)
    ultimate = [
        11148124, 10662396, 10659704, 9757538, 9871362,
        10092522, 9580464, 8761342, 8816611, 9875801,
    ]  # fmt: skip
    # kappa^CC in percent.
    assert (100 * cc.prior_["loss_ratio"]).round(1).to_list() == [67.3] * 10
    assert_allclose(cc.predict_ultimate()["ultimate"], ultimate, **BOOK)
    total = cc.predict_ultimate(total=True)
    assert_allclose(total["reserve"], 6484530, **BOOK_TOTAL)


# Reference values of the Python package chainladder, version 0.10.1, on the
# RAA triangle with a premium of 30000 for every accident year:
#
#     import chainladder as cl
#     tri = cl.load_sample("raa")
#     prem = tri.latest_diagonal * 0 + 30000.0
#     dev = cl.Development().fit_transform(tri)
#     def ultimate(model):
#         return model.fit(dev, sample_weight=prem).ultimate_.to_frame().round(6)
CHAINLADDER = {"rtol": 0, "atol": 1e-6}


@pytest.mark.parametrize(
    ("decay", "ultimate", "loss_ratio"),
    [
        # m = cl.CapeCod(decay=1.0, trend=0.0); ultimate(m); m.apriori_
        (1.0,
         [18834.0, 16905.007207, 24030.228014, 28321.634837, 28269.985554,
          19970.629362, 19054.128573, 23106.94303, 20004.502125, 21605.832631],
         [0.7336763] * 10),
        # m = cl.CapeCod(decay=0.75, trend=0.0); ultimate(m); m.apriori_
        (0.75,
         [18834.0, 16902.143313, 24046.537575, 28396.437905, 28392.862217,
          20069.799242, 19061.291237, 23075.016369, 19690.786439, 21114.631663],
         [0.71096869, 0.72322309, 0.75488393, 0.7774191, 0.77681139,
          0.75134203, 0.73445597, 0.73133274, 0.71792178, 0.71523566]),
        # m = cl.CapeCod(decay=0.3, trend=0.0); ultimate(m); m.apriori_
        (0.3,
         [18834.0, 16879.570234, 24067.930124, 28586.408458, 28694.39975,
          19915.526097, 18395.274902, 22924.4333, 17836.762832, 18599.498948],
         [0.63248245, 0.64083135, 0.78270107, 0.88850871, 0.88266424,
          0.72386043, 0.66195878, 0.72027922, 0.62481435, 0.62081264]),
    ],
)  # fmt: skip
def test_cape_cod_agrees_with_python_chainladder(raa, decay, ultimate, loss_ratio):
    X, y = raa
    X = X.with_columns(premium=pl.lit(30000.0))
    prior = CapeCod(exposure="premium", decay=decay)
    cc = BornhuetterFerguson(ChainLadder(), prior=prior).fit(X, y)
    assert_allclose(cc.predict_ultimate()["ultimate"], ultimate, **CHAINLADDER)
    assert_allclose(cc.prior_["loss_ratio"], loss_ratio, rtol=0, atol=1e-8)


@pytest.mark.parametrize(
    ("n_iter", "ultimate"),
    [
        # ultimate(cl.BornhuetterFerguson(apriori=0.65))
        (1, [18834.0, 16882.082192, 23965.877407, 28178.542841, 28031.621215,
             19500.896753, 18285.412114, 21967.012668, 18338.278015, 19376.958667]),
        # ultimate(cl.Benktander(apriori=0.65, n_iters=2))
        (2, [18834.0, 16858.174267, 24080.359008, 28673.23885, 28841.740745,
             19501.064556, 17913.473406, 23087.291048, 17567.175932, 19267.710843]),
    ],
)  # fmt: skip
def test_loss_ratio_agrees_with_python_chainladder(raa, n_iter, ultimate):
    X, y = raa
    X = X.with_columns(premium=pl.lit(30000.0))
    prior = LossRatio(0.65, exposure="premium")
    bf = BornhuetterFerguson(ChainLadder(), prior=prior, n_iter=n_iter).fit(X, y)
    assert_allclose(bf.predict_ultimate()["ultimate"], ultimate, **CHAINLADDER)


# ----------------------------------------------------------------------------
# The method
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("tail", [None, 1.05])
def test_ultimate_is_latest_plus_undeveloped_share_of_prior(wuthrich_merz, tail):
    X, y, prior = wuthrich_merz
    estimator = ChainLadder(smoother=WhittakerHenderson(lamb=10.0), tail=tail)
    bf = BornhuetterFerguson(estimator, prior=prior).fit(X, y)
    latest = bf.latest_
    z = shares(bf.estimator_.factors_, latest["latest_dev"])
    assert_allclose(bf.prior_["developed"], z, rtol=RTOL)
    # Without tail, the oldest origin period is fully developed.
    assert bf.prior_["developed"][0] == (1.0 if tail is None else 1 / 1.05)
    result = bf.predict_ultimate()
    expected = latest["latest"] + (1 - z) * prior["prior"]
    assert_allclose(result["ultimate"], expected, rtol=RTOL)
    assert_allclose(result["reserve"], (1 - z) * prior["prior"], rtol=1e-9)
    assert result.columns == ["origin", "latest_dev", "latest", "ultimate", "reserve"]
    assert_frame_equal(result.select(latest.columns), latest)


def test_future_cells_follow_the_pattern(wuthrich_merz):
    """C_j = latest + (z_j - z_latest) * prior."""
    X, y, prior = wuthrich_merz
    bf = BornhuetterFerguson(ChainLadder(tail=1.02), prior=prior).fit(X, y)
    development = bf.predict_development()
    assert development.columns == [
        "origin", "dev", "calendar", "observed", "cumulative", "incremental",
    ]  # fmt: skip
    chain_ladder = bf.estimator_.predict_development()
    assert_frame_equal(
        development.select("origin", "dev", "calendar", "observed"),
        chain_ladder.select("origin", "dev", "calendar", "observed"),
    )
    assert_frame_equal(development.filter("observed"), chain_ladder.filter("observed"))
    frame = development.join(bf.latest_, on="origin").join(prior, on="origin")
    z = shares(bf.estimator_.factors_, frame["dev"])
    z_latest = shares(bf.estimator_.factors_, frame["latest_dev"])
    expected = frame["latest"] + (z - z_latest) * frame["prior"]
    future = (~frame["observed"]).to_numpy()
    assert_allclose(
        frame["cumulative"].to_numpy()[future], expected.to_numpy()[future], rtol=RTOL
    )
    # Increments, ultimates and cash flows add up.
    ultimate = bf.predict_ultimate()
    last = development.group_by("origin", maintain_order=True).last()
    assert_allclose(last["cumulative"], ultimate["ultimate"], rtol=RTOL)
    sums = development.group_by("origin", maintain_order=True).agg(
        pl.col("incremental").sum()
    )
    assert_allclose(sums["incremental"], ultimate["ultimate"], rtol=RTOL)
    cashflow = bf.predict_cashflow()
    assert cashflow.columns == ["calendar", "incremental"]
    assert cashflow["calendar"].to_list() == list(range(10, 20))
    assert_allclose(cashflow["incremental"].sum(), ultimate["reserve"].sum(), rtol=1e-9)
    # Other than for chain ladder, the increments of the future do not depend
    # on the latest value: they are a share of the prior.
    increment = development.filter(origin=9, dev=1)["incremental"].item()
    z = shares(bf.estimator_.factors_, [0, 1])
    assert increment == pytest.approx((z[1] - z[0]) * prior["prior"][9], rel=RTOL)


def test_predict_is_consistent_with_predict_development(two_lobs):
    X, y, prior = two_lobs
    bf = BornhuetterFerguson(ChainLadder(group_by="lob"), prior=prior).fit(X, y)
    development = bf.predict_development()
    y_pred = bf.predict(development.select("lob", "origin", "dev"))
    assert_allclose(y_pred, development["cumulative"], rtol=RTOL)
    # Training cells are returned as observed.
    assert_allclose(bf.predict(X), y, rtol=0)
    assert isinstance(y_pred, np.ndarray)


@pytest.mark.parametrize("n_iter", [1, 2, 3, 7])
def test_iterations_are_a_credibility_mixture(wuthrich_merz, n_iter):
    """U(n) = (1 - (1 - z)^n) * chain ladder + (1 - z)^n * prior."""
    X, y, prior = wuthrich_merz
    bf = BornhuetterFerguson(ChainLadder(), prior=prior, n_iter=n_iter).fit(X, y)
    z = bf.prior_["developed"].to_numpy()
    chain_ladder = bf.estimator_.predict_ultimate()["ultimate"].to_numpy()
    expected = (1 - (1 - z) ** n_iter) * chain_ladder + (1 - z) ** n_iter * prior[
        "prior"
    ].to_numpy()
    assert_allclose(bf.predict_ultimate()["ultimate"], expected, rtol=RTOL)
    # The prior that is reported does not depend on the iterations.
    assert_frame_equal(bf.prior_.select("origin", "prior"), prior)
    # Applied by hand: the previous ultimate takes the place of the prior.
    ultimate = prior["prior"].to_numpy()
    for _ in range(n_iter):
        ultimate = bf.latest_["latest"].to_numpy() + (1 - z) * ultimate
    assert_allclose(bf.predict_ultimate()["ultimate"], ultimate, rtol=RTOL)


def test_iterations_are_those_of_fit(wuthrich_merz):
    X, y, prior = wuthrich_merz
    bf = BornhuetterFerguson(ChainLadder(), prior=prior).fit(X, y)
    expected = bf.predict_development()
    # As for every parameter, a change has no effect before the next fit.
    for n_iter in (3, 0, "two"):
        bf.set_params(n_iter=n_iter)
        assert_frame_equal(bf.predict_development(), expected)
    bf.set_params(n_iter=3).fit(X, y)
    assert (bf.predict_ultimate()["ultimate"] != expected.filter(dev=9)["cumulative"])[
        1:
    ].all()


def test_many_iterations_approach_chain_ladder(wuthrich_merz):
    X, y, prior = wuthrich_merz
    bf = BornhuetterFerguson(ChainLadder(), prior=prior, n_iter=200).fit(X, y)
    assert_frame_equal(
        bf.predict_development(), bf.estimator_.predict_development(), rel_tol=1e-9
    )


@pytest.mark.parametrize("n_iter", [1, 2])
def test_chain_ladder_ultimate_as_prior_gives_chain_ladder(two_lobs, n_iter):
    """Chain ladder is the fixed point of the iteration."""
    X, y, _ = two_lobs
    estimator = ChainLadder(group_by="lob", tail=1.03)
    chain_ladder = clone(estimator).fit(X, y)
    prior = chain_ladder.predict_ultimate().select("lob", "origin", prior="ultimate")
    bf = BornhuetterFerguson(estimator, prior=prior, n_iter=n_iter).fit(X, y)
    assert_frame_equal(
        bf.predict_development(), chain_ladder.predict_development(), rel_tol=1e-10
    )
    assert_frame_equal(
        bf.predict_cashflow(), chain_ladder.predict_cashflow(), rel_tol=1e-9
    )
    assert_frame_equal(
        bf.predict_ultimate(total=True),
        chain_ladder.predict_ultimate(total=True),
        rel_tol=1e-10,
    )


def test_fit_fits_a_copy_of_the_estimator(taylor_ashe):
    X, y = taylor_ashe
    weight = X.select(pl.when(origin=4, dev=4).then(0.0).otherwise(1.0)).to_series()
    estimator = ChainLadder(last_n=6, smoother=WhittakerHenderson(), tail=1.02)
    prior = pl.DataFrame({"origin": [10], "prior": [5e6]})
    bf = BornhuetterFerguson(estimator, prior=prior)
    assert bf.fit(X, y, sample_weight=weight) is bf
    # The estimator given as parameter stays as it is.
    assert bf.estimator is estimator
    assert not hasattr(estimator, "factors_")
    expected = clone(estimator).fit(X, y, sample_weight=weight)
    assert_frame_equal(bf.estimator_.factors_, expected.factors_)
    assert_frame_equal(bf.estimator_.links_, expected.links_)
    assert bf.estimator_.links_.filter(origin=4, dev=4)["weight"].item() == 0
    assert bf.cells_ is bf.estimator_.cells_
    assert bf.latest_ is bf.estimator_.latest_


def test_share_developed_may_exceed_one(taylor_ashe):
    """Incurred claims often come down: factors below 1 give a negative reserve."""
    X, y = taylor_ashe
    factors = pl.DataFrame({"dev": [9, 10], "f": [0.9, 0.95]})
    prior = pl.DataFrame({"origin": [2, 3], "prior": [5e6, 6e6]})
    bf = BornhuetterFerguson(ChainLadder(factors=factors), prior=prior).fit(X, y)
    assert_allclose(bf.prior_["developed"][1:3], [1 / 0.95, 1 / (0.9 * 0.95)])
    reserve = bf.predict_ultimate()["reserve"]
    assert_allclose(reserve, [(1 - 1 / 0.95) * 5e6, (1 - 1 / (0.9 * 0.95)) * 6e6])
    assert (reserve < 0).all()


def test_latest_value_of_zero_is_developed(taylor_ashe):
    """The method adds to the latest value, where chain ladder multiplies it."""
    X, y = taylor_ashe
    y = y.scatter(X.height - 1, 0.0)
    prior = pl.DataFrame({"origin": [9, 10], "prior": [5e6, 6e6]})
    bf = BornhuetterFerguson(ChainLadder(), prior=prior)
    with warnings.catch_warnings():
        # Chain ladder warns that it cannot develop this origin period.
        warnings.simplefilter("error")
        bf.fit(X, y)
    with pytest.warns(UserWarning, match="latest observed value of 1 origin period"):
        chain_ladder = ChainLadder().fit(X, y)
    assert chain_ladder.predict_ultimate()["ultimate"][-1] == 0
    result = bf.predict_ultimate().filter(origin=10)
    z = bf.prior_.filter(origin=10)["developed"].item()
    assert result["latest"].item() == 0
    assert result["ultimate"].item() == pytest.approx((1 - z) * 6e6, rel=RTOL)
    # With more iterations it stays away from the zero of chain ladder.
    bf.set_params(n_iter=2).fit(X, y)
    assert bf.predict_ultimate().filter(origin=10)["ultimate"].item() == (
        pytest.approx((1 - z) ** 2 * 6e6, rel=RTOL)
    )


def test_other_warnings_of_the_estimator_are_passed_on(raa):
    X, y = raa
    y = y.scatter(X.with_row_index().filter(origin=1984, dev=1)["index"], 0.0)
    prior = pl.DataFrame({"origin": [1990], "prior": [20000.0]})
    bf = BornhuetterFerguson(ChainLadder(), prior=prior)
    with pytest.warns(
        UserWarning, match="link.s. start from a value of zero"
    ) as record:
        bf.fit(X, y)
    # The warning points to the call of fit, here and for chain ladder.
    assert [w.filename for w in record] == [__file__]
    with pytest.warns(
        UserWarning, match="link.s. start from a value of zero"
    ) as record:
        ChainLadder().fit(X, y)
    assert [w.filename for w in record] == [__file__]


def test_fit_leaves_the_warning_filters_alone(taylor_ashe):
    X, y = taylor_ashe
    y = y.scatter(X.height - 1, 0.0)
    bf = BornhuetterFerguson(ChainLadder(), prior=PRIOR)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        before = list(warnings.filters)
        bf.fit(X, y)
        assert warnings.filters == before
    # The estimator itself still warns.
    with pytest.warns(UserWarning, match="latest observed value of 1 origin period"):
        bf.estimator_.fit(X, y)


def test_fully_developed_origin_period(taylor_ashe):
    X, y = taylor_ashe
    prior = pl.DataFrame({"origin": [1, 2], "prior": [1e9, 5e6]})
    bf = BornhuetterFerguson(ChainLadder(), prior=prior).fit(X, y)
    result = bf.predict_ultimate()
    assert result["origin"].to_list() == [1, 2]
    # The prior of an origin period without future cells does not matter.
    assert result["reserve"][0] == 0
    assert result["ultimate"][0] == result["latest"][0]
    development = bf.predict_development()
    assert development.filter(origin=1)["observed"].all()
    assert development.filter(~pl.col("observed"))["origin"].to_list() == [2]


# ----------------------------------------------------------------------------
# Origin periods without a prior
# ----------------------------------------------------------------------------
def test_only_origin_periods_with_a_prior_are_predicted(wuthrich_merz):
    X, y, prior = wuthrich_merz
    complete = BornhuetterFerguson(ChainLadder(), prior=prior).fit(X, y)
    # A missing row and a null are the same.
    partial = prior.with_columns(
        prior=pl.when(pl.col("origin") >= 8).then("prior")
    ).filter(pl.col("origin") != 3)
    bf = BornhuetterFerguson(ChainLadder(), prior=partial).fit(X, y)
    assert bf.prior_["origin"].to_list() == list(range(10))
    assert bf.prior_["prior"].is_null().to_list() == [True] * 8 + [False] * 2
    assert bf.prior_["developed"].null_count() == 0
    # The pattern is estimated from all origin periods.
    assert_frame_equal(bf.estimator_.factors_, complete.estimator_.factors_)

    latest = pl.col("origin") >= 8
    assert_frame_equal(
        bf.predict_ultimate(), complete.predict_ultimate().filter(latest)
    )
    assert_frame_equal(
        bf.predict_development(), complete.predict_development().filter(latest)
    )
    cells = X.filter(latest).select("origin", pl.col("dev") + 2)
    assert_allclose(bf.predict(cells), complete.predict(cells), rtol=RTOL)

    hint = "only predicts the origin periods with a prior"
    for predict in (lambda: bf.predict_ultimate(total=True), bf.predict_cashflow):
        with pytest.raises(ValueError, match=hint) as error:
            predict()
        assert "sum over all origin periods" in str(error.value)
        assert "{'origin': 1}" in str(error.value)
        assert "{'origin': 9}" not in str(error.value)
    # Also for a training cell: the origin period is not predicted at all.
    for dev in (1, 5):
        cells = pl.DataFrame({"origin": [7, 8], "dev": [dev, dev]})
        with pytest.raises(ValueError, match=hint) as error:
            bf.predict(cells)
        assert "X contains cells of origin periods without a prior" in str(error.value)
        assert "{'origin': 7}" in str(error.value)
        assert "{'origin': 8}" not in str(error.value)
    with pytest.raises(ValueError, match="not in the training data"):
        bf.predict(pl.DataFrame({"origin": [11], "dev": [1]}))


def test_prior_of_other_origin_periods_is_ignored(taylor_ashe):
    X, y = taylor_ashe
    prior = pl.DataFrame({"origin": [10, 11, 2030], "prior": [5e6, 6e6, 7e6]})
    bf = BornhuetterFerguson(ChainLadder(), prior=prior).fit(X, y)
    assert bf.predict_ultimate()["origin"].to_list() == [10]
    # A backtest trains on triangles that end before the latest origin period.
    early = (X["origin"] + X["dev"] <= 9).to_numpy()
    with pytest.raises(ValueError, match="No origin period of the training data"):
        bf.fit(X.filter(early), y.filter(early))


# ----------------------------------------------------------------------------
# Priors
# ----------------------------------------------------------------------------
def test_loss_ratio(wuthrich_merz):
    X, y, _ = wuthrich_merz
    bf = BornhuetterFerguson(ChainLadder(), prior=LossRatio(0.7, exposure="premium"))
    bf.fit(X, y)
    premium = X.select("origin", "premium").unique().sort("origin")
    assert bf.prior_.columns == [
        "origin",
        "exposure",
        "loss_ratio",
        "prior",
        "developed",
    ]
    assert_frame_equal(bf.prior_.select("origin", premium="exposure"), premium)
    assert bf.prior_["loss_ratio"].to_list() == [0.7] * 10
    assert_allclose(bf.prior_["prior"], 0.7 * premium["premium"], rtol=RTOL)
    given = premium.select("origin", prior=0.7 * pl.col("premium"))
    direct = BornhuetterFerguson(ChainLadder(), prior=given).fit(X, y)
    assert_frame_equal(bf.predict_development(), direct.predict_development())
    # A prior that is given directly has neither exposure nor loss ratio.
    assert direct.prior_["exposure"].null_count() == 10
    assert direct.prior_["loss_ratio"].null_count() == 10
    assert direct.prior_.schema == bf.prior_.schema


def test_loss_ratio_per_origin_period(wuthrich_merz):
    X, y, _ = wuthrich_merz
    loss_ratio = pl.DataFrame(
        {"origin": [9, 8, 7, 99], "loss_ratio": [0.75, None, 0.8, 0.5]},
        schema_overrides={"origin": pl.Int32},
    )
    prior = LossRatio(loss_ratio, exposure="premium")
    bf = BornhuetterFerguson(ChainLadder(), prior=prior).fit(X, y)
    assert bf.prior_["loss_ratio"].to_list() == [None] * 7 + [0.8, None, 0.75]
    assert bf.prior_["exposure"].null_count() == 0
    assert bf.predict_ultimate()["origin"].to_list() == [7, 9]
    expected = 0.75 * X.filter(origin=9)["premium"][0]
    assert bf.prior_["prior"][-1] == pytest.approx(expected, rel=RTOL)


def test_origin_period_without_exposure_has_no_prior(wuthrich_merz):
    X, y, _ = wuthrich_merz
    X = X.with_columns(premium=pl.when(pl.col("origin") > 1).then("premium"))
    bf = BornhuetterFerguson(ChainLadder(), prior=LossRatio(0.7, exposure="premium"))
    bf.fit(X, y)
    assert bf.prior_["prior"].is_null().to_list() == [True] * 2 + [False] * 8
    # Cape Cod leaves such origin periods out of its estimate.
    cc = BornhuetterFerguson(ChainLadder(), prior=CapeCod(exposure="premium"))
    cc.fit(X, y)
    used = cc.prior_.join(cc.latest_, on="origin").filter(pl.col("origin") > 1)
    expected = used["latest"].sum() / (used["developed"] * used["exposure"]).sum()
    assert cc.prior_["loss_ratio"].to_list() == (
        [None] * 2 + [pytest.approx(expected, rel=RTOL)] * 8
    )


@pytest.mark.parametrize("decay", [1.0, 0.6, 0.0, 1, 0])
def test_cape_cod_is_a_weighted_loss_ratio(two_lobs, decay):
    X, y, _ = two_lobs
    prior = CapeCod(exposure="premium", decay=decay)
    estimator = ChainLadder(group_by="lob", tail=1.02)
    cc = BornhuetterFerguson(estimator, prior=prior).fit(X, y)
    origins = cc.prior_.join(cc.latest_, on=["lob", "origin"])
    for lob in ("motor", "mortgage"):
        group = origins.filter(lob=lob)
        expected = []
        for i in group["origin"]:
            weight = float(decay) ** (group["origin"] - i).abs()
            claims = (weight * group["latest"]).sum()
            used_up = (weight * group["developed"] * group["exposure"]).sum()
            expected.append(claims / used_up)
        assert_allclose(group["loss_ratio"], expected, rtol=RTOL)
        assert (group["loss_ratio"].n_unique() == 1) == (decay == 1)
    assert_allclose(
        cc.prior_["prior"], cc.prior_["exposure"] * cc.prior_["loss_ratio"], rtol=RTOL
    )
    if decay == 0:
        # Every origin period on its own: the prior is its chain ladder ultimate.
        assert_frame_equal(
            cc.predict_development(), cc.estimator_.predict_development(), rel_tol=1e-10
        )


def test_cape_cod_does_not_depend_on_the_scale_of_the_exposure(wuthrich_merz):
    X, y, _ = wuthrich_merz
    prior = CapeCod(exposure="premium", decay=0.5)
    cc = BornhuetterFerguson(ChainLadder(), prior=prior).fit(X, y)
    scaled = clone(cc).fit(X.with_columns(pl.col("premium") * 1000), y)
    assert_frame_equal(scaled.predict_ultimate(), cc.predict_ultimate(), rel_tol=RTOL)
    assert_allclose(
        scaled.prior_["loss_ratio"], cc.prior_["loss_ratio"] / 1000, rtol=RTOL
    )


# ----------------------------------------------------------------------------
# Groups, keys and granularity
# ----------------------------------------------------------------------------
def test_groups(two_lobs):
    X, y, prior = two_lobs
    estimator = ChainLadder(group_by="lob", tail=1.02)
    bf = BornhuetterFerguson(estimator, prior=prior).fit(X, y)
    cc = BornhuetterFerguson(estimator, prior=CapeCod(exposure="premium")).fit(X, y)
    assert bf.prior_.columns[:2] == ["lob", "origin"]
    assert bf.prior_.select("lob", "origin").equals(bf.latest_.select("lob", "origin"))
    total = bf.predict_ultimate(total=True)
    assert total.columns == ["lob", "latest", "ultimate", "reserve"]
    assert total["lob"].to_list() == ["mortgage", "motor"]
    assert bf.predict_cashflow().columns == ["lob", "calendar", "incremental"]
    # Every group is fitted and predicted on its own.
    for lob in ("motor", "mortgage"):
        rows = (X["lob"] == lob).to_numpy()
        single = clone(bf).set_params(
            estimator__group_by=None, prior=prior.filter(lob=lob).drop("lob")
        )
        single.fit(X.filter(rows).drop("lob"), y.filter(rows))
        assert_frame_equal(
            bf.predict_development().filter(lob=lob).drop("lob"),
            single.predict_development(),
            rel_tol=RTOL,
        )
        single.set_params(prior=CapeCod(exposure="premium"))
        single.fit(X.filter(rows).drop("lob"), y.filter(rows))
        assert_frame_equal(
            cc.prior_.filter(lob=lob).drop("lob"), single.prior_, rel_tol=RTOL
        )


def test_prior_without_group_columns_applies_to_all_groups(two_lobs):
    X, y, _ = two_lobs
    X = X.with_columns(pl.col("origin") % 100)
    prior = pl.DataFrame({"origin": [8, 9, 10], "prior": [4e6, 5e6, 6e6]})
    bf = BornhuetterFerguson(ChainLadder(group_by="lob"), prior=prior).fit(X, y)
    with_prior = bf.prior_.filter(pl.col("prior").is_not_null())
    assert with_prior.select("lob", "origin", "prior").rows() == [
        ("mortgage", 8, 4e6), ("mortgage", 9, 5e6),
        ("motor", 8, 4e6), ("motor", 9, 5e6), ("motor", 10, 6e6),
    ]  # fmt: skip


def test_group_without_any_prior_is_left_out(two_lobs):
    X, y, prior = two_lobs
    estimator = ChainLadder(group_by="lob")
    complete = BornhuetterFerguson(estimator, prior=prior).fit(X, y)
    motor = pl.col("lob") == "motor"
    bf = BornhuetterFerguson(estimator, prior=prior.filter(motor)).fit(X, y)
    assert bf.prior_.filter(~motor)["prior"].null_count() == 9
    assert_frame_equal(bf.predict_ultimate(), complete.predict_ultimate().filter(motor))
    assert_frame_equal(
        bf.predict_ultimate(total=True),
        complete.predict_ultimate(total=True).filter(motor),
    )
    assert_frame_equal(bf.predict_cashflow(), complete.predict_cashflow().filter(motor))
    with pytest.raises(ValueError, match="'lob': 'mortgage', 'origin': 2001"):
        bf.predict(X.head(0).vstack(X.filter(~motor).head(1)))

    # A group with a prior for some of its origin periods has no total. The
    # group without any prior is not what is missing.
    some = prior.filter(motor & (pl.col("origin") >= 8))
    bf.set_params(prior=some).fit(X, y)
    assert bf.predict_ultimate().height == 3
    for predict in (lambda: bf.predict_ultimate(total=True), bf.predict_cashflow):
        with pytest.raises(ValueError, match="'lob': 'motor', 'origin': 1") as error:
            predict()
        assert "mortgage" not in str(error.value)


def test_missing_factor_is_reported_by_predict(two_lobs):
    X, y, prior = two_lobs
    # Without the links into lag 4 of motor, this lag has no factor.
    weight = X.select(pl.when(lob="motor", dev=4).then(0.0).otherwise(1.0)).to_series()
    bf = BornhuetterFerguson(ChainLadder(group_by="lob"), prior=prior)
    bf.fit(X, y, sample_weight=weight)
    developed = bf.prior_.filter(lob="motor")["developed"]
    assert developed.is_null().to_list() == [False] * 7 + [True] * 3
    assert bf.prior_.filter(lob="mortgage")["developed"].null_count() == 0

    match = (
        "needs a positive development factor for every lag after the latest "
        r"observed lag.*\n.*'lob': 'motor', 'dev': 4"
    )
    for predict in (
        bf.predict_ultimate, bf.predict_development, bf.predict_cashflow,
        lambda: bf.predict_ultimate(total=True),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            predict()
    # Unlike chain ladder, the method needs all later factors for the
    # next cell already.
    cell = pl.DataFrame({"lob": ["motor"], "origin": [9], "dev": [3]})
    assert np.isfinite(bf.estimator_.predict(cell)).all()
    with pytest.raises(ValueError, match=match):
        bf.predict(cell)
    # Cells that do not need the factor are predicted.
    cells = pl.DataFrame(
        {"lob": ["motor", "mortgage"], "origin": [7, 2009], "dev": [10, 9]}
    )
    assert np.isfinite(bf.predict(cells)).all()
    # Cape Cod needs the share developed of all origin periods.
    cc = BornhuetterFerguson(bf.estimator, prior=CapeCod(exposure="premium"))
    with pytest.raises(ValueError, match="Cape Cod .*\n.*'lob': 'motor', 'origin': 8"):
        cc.fit(X, y, sample_weight=weight)


@pytest.mark.parametrize("n_iter", [1, 2])
@pytest.mark.parametrize("origins", [[2], [9, 10], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
def test_missing_last_factor_with_a_prior_for_some_origin_periods(
    taylor_ashe, origins, n_iter
):
    """The end of development is that of all origin periods of the triangle."""
    X, y = taylor_ashe
    # The only link into the last lag is that of the first origin period.
    weight = X.select(pl.when(dev=10).then(0.0).otherwise(1.0)).to_series()
    prior = pl.DataFrame({"origin": origins, "prior": [5e6] * len(origins)})
    bf = BornhuetterFerguson(ChainLadder(), prior=prior, n_iter=n_iter)
    bf.fit(X, y, sample_weight=weight)
    assert bf.estimator_.factors_.filter(dev=10)["f"].item() is None
    # Only the first origin period has reached the end of development.
    assert bf.prior_["developed"].to_list() == [1.0] + [None] * 9
    match = r"The following lag \(and possibly later ones\) has none:\n  {'dev': 10}"
    for predict in (bf.predict_ultimate, bf.predict_development):
        with pytest.raises(ValueError, match=match):
            predict()
    cell = pl.DataFrame({"origin": origins[-1:], "dev": [10]})
    with pytest.raises(ValueError, match=match):
        bf.predict(cell)
    # A factor for the last lag makes it predictable.
    bf.set_params(estimator__factors=pl.DataFrame({"dev": [10], "f": [1.02]}))
    bf.fit(X, y, sample_weight=weight)
    full = BornhuetterFerguson(bf.estimator, prior=PRIOR_ALL, n_iter=n_iter)
    full.fit(X, y, sample_weight=weight)
    assert_frame_equal(
        bf.predict_ultimate(),
        full.predict_ultimate().filter(pl.col("origin").is_in(origins)),
    )


def test_first_missing_lag_is_reported(taylor_ashe):
    X, y = taylor_ashe
    weight = X.select(
        pl.when(pl.col("dev").is_in([6, 8])).then(0.0).otherwise(1.0)
    ).to_series()
    bf = BornhuetterFerguson(ChainLadder(), prior=PRIOR).fit(X, y, sample_weight=weight)
    # Origin periods that are beyond both lags are not affected.
    assert bf.prior_["developed"].is_null().to_list() == [False] * 3 + [True] * 7
    with pytest.raises(ValueError, match="has none:\n  {'dev': 6}\nFactors can be"):
        bf.predict_ultimate()
    # Of the lags that the requested cells need, it is the first.
    prior = pl.DataFrame({"origin": [4, 5], "prior": [5e6, 6e6]})
    bf.set_params(prior=prior).fit(X, y, sample_weight=weight)
    with pytest.raises(ValueError, match="has none:\n  {'dev': 8}\nFactors can be"):
        bf.predict(pl.DataFrame({"origin": [4], "dev": [9]}))


@pytest.mark.parametrize("value", [0.0, -3e6])
def test_factor_that_is_not_positive_gives_no_share(taylor_ashe, value):
    X, y = taylor_ashe
    # The last cell of the first origin period gives the last factor.
    y = y.scatter(X.with_row_index().filter(origin=1, dev=10)["index"], value)
    bf = BornhuetterFerguson(ChainLadder(), prior=PRIOR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        bf.fit(X, y)
    assert bf.estimator_.factors_.filter(dev=10)["f"].item() <= 0
    assert bf.prior_["developed"].to_list() == [1.0] + [None] * 9
    with pytest.raises(ValueError, match="needs a positive development factor"):
        bf.predict_ultimate()


def test_factors_beyond_the_range_of_numbers_give_no_share(taylor_ashe):
    X, y = taylor_ashe
    factors = pl.DataFrame({"dev": [8, 9, 10], "f": [1e200, 1e200, 1.5]})
    bf = BornhuetterFerguson(ChainLadder(factors=factors), prior=PRIOR)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bf.fit(X, y)
    assert bf.prior_["developed"].tail(2).to_list() == [None, None]
    with pytest.raises(ValueError, match="product is not a positive finite number"):
        bf.predict_ultimate()


def test_key_columns_are_those_of_the_fit(taylor_ashe):
    X, y = taylor_ashe
    bf = BornhuetterFerguson(ChainLadder(), prior=PRIOR).fit(X, y)
    expected = bf.predict_ultimate()
    # A parameter that is changed after fit has no effect before the next fit.
    bf.set_params(estimator__origin="accident", estimator__origin_length=4)
    assert_frame_equal(bf.predict_ultimate(), expected)
    assert bf.predict_cashflow.__self__._keys().origin == "origin"
    assert bf._origin_length() == 1
    assert bf.predict(X.filter(origin=10)).shape == (1,)


def test_row_order_does_not_matter(two_lobs):
    X, y, prior = two_lobs
    order = np.random.default_rng(0).permutation(X.height)
    prior_cc = CapeCod(exposure="premium", decay=0.5)
    for p in (prior, prior.sample(fraction=1.0, shuffle=True, seed=1), prior_cc):
        bf = BornhuetterFerguson(ChainLadder(group_by="lob"), prior=p)
        expected = clone(bf).fit(X, y).predict_development()
        assert_frame_equal(bf.fit(X[order], y[order]).predict_development(), expected)


def test_key_columns_and_origin_length():
    """Annual origin periods with quarterly development, lags counted from 0."""
    rng = np.random.default_rng(1)
    rows = [
        (year, quarter, float(c))
        for year in range(2020, 2024)
        for quarter, c in enumerate(np.cumsum(rng.uniform(1, 2, 4 * (2024 - year))))
    ]
    df = pl.DataFrame(rows, schema=["uw_year", "lag", "claims"], orient="row")
    df = df.with_columns(pl.col("uw_year").cast(pl.Int16), pl.col("lag").cast(pl.UInt8))
    X, y = df.drop("claims"), df["claims"]
    estimator = ChainLadder(origin="uw_year", dev="lag", origin_length=4)
    prior = pl.DataFrame({"uw_year": [2020, 2021, 2022, 2023], "prior": [30.0] * 4})
    bf = BornhuetterFerguson(estimator, prior=prior).fit(X, y)
    result = bf.predict_ultimate()
    assert result.schema["uw_year"] == pl.Int16
    assert result.schema["latest_dev"] == pl.UInt8
    assert result["latest_dev"].to_list() == [15, 11, 7, 3]
    development = bf.predict_development()
    expected = bf.estimator_.predict_development()
    assert_frame_equal(
        development.drop("cumulative", "incremental"),
        expected.drop("cumulative", "incremental"),
    )
    # The first future diagonal is the same quarter for both years.
    first = development.filter(~pl.col("observed")).group_by("uw_year").first()
    assert first["calendar"].n_unique() == 1
    assert bf.predict_cashflow().height == 12


@pytest.mark.parametrize("factor", [7.0, 1e-3, 1e6])
def test_scale_equivariance(wuthrich_merz, factor):
    X, y, prior = wuthrich_merz
    for p, scaled_prior in (
        (prior, prior.with_columns(pl.col("prior") * factor)),
        (CapeCod(exposure="premium"), CapeCod(exposure="premium")),
    ):
        bf = BornhuetterFerguson(ChainLadder(), prior=p, n_iter=2).fit(X, y)
        scaled = clone(bf).set_params(prior=scaled_prior).fit(X, y * factor)
        assert_allclose(
            scaled.predict_development()["cumulative"],
            bf.predict_development()["cumulative"] * factor,
            rtol=1e-10,
        )


def test_decimal_claims(wuthrich_merz):
    X, y, prior = wuthrich_merz
    exact = pl.Series([Decimal(int(v)) for v in y], dtype=pl.Decimal(scale=2))
    for p in (prior, CapeCod(exposure="premium")):
        expected = BornhuetterFerguson(ChainLadder(), prior=p).fit(X, y)
        bf = clone(expected).fit(X, exact)
        result = bf.predict_ultimate()
        assert result.schema["latest"].is_decimal()
        assert result.schema["ultimate"] == pl.Float64
        assert_allclose(result["ultimate"], expected.predict_ultimate()["ultimate"])
        assert_frame_equal(bf.prior_, expected.prior_)


# ----------------------------------------------------------------------------
# Standard errors
# ----------------------------------------------------------------------------
def test_standard_errors_are_not_available(wuthrich_merz):
    X, y, prior = wuthrich_merz
    bf = BornhuetterFerguson(ChainLadder(), prior=prior).fit(X, y)
    for predict in (
        lambda: bf.predict(X, return_std=True),
        lambda: bf.predict_development(return_std=True),
        lambda: bf.predict_ultimate(return_std=True),
        lambda: bf.predict_ultimate(total=True, return_std=True),
    ):
        with pytest.raises(NotImplementedError, match="Standard errors are not avail"):
            predict()
    with pytest.raises(TypeError, match="return_std must be True or False"):
        bf.predict_ultimate(return_std="no")


# ----------------------------------------------------------------------------
# Model selection
# ----------------------------------------------------------------------------
def test_backtest_and_grid_search(two_lobs):
    X, y, _ = two_lobs
    cv = DiagonalSplit(n_splits=3, group_by="lob", diagonals="group")
    scorer = make_scorer(mean_squared_error, scale="incremental")
    bf = BornhuetterFerguson(
        ChainLadder(group_by="lob"), prior=CapeCod(exposure="premium")
    )
    scores = cross_val_score(bf, X, y, cv=cv, scoring=scorer)
    assert scores.shape == (3,)
    assert np.isfinite(scores).all()
    grid = {
        "prior__decay": [0.0, 0.5, 1.0],
        "estimator__last_n": [None, 4],
        "n_iter": [1, 2],
    }
    search = GridSearchCV(bf, grid, cv=cv, scoring=scorer).fit(X, y)
    results = search.cv_results_
    assert np.isfinite(results["mean_test_score"]).all()
    assert len(set(results["mean_test_score"].round(3))) > 6
    best = search.best_estimator_
    assert best.prior.decay == search.best_params_["prior__decay"]
    assert best.predict_ultimate().height == 19
    # With a decay of 0, the number of iterations makes no difference: both are
    # chain ladder, and score like it.
    chain_ladder = cross_val_score(
        ChainLadder(group_by="lob"), X, y, cv=cv, scoring=scorer
    )
    for n_iter in (1, 2):
        is_candidate = [
            p == {"prior__decay": 0.0, "estimator__last_n": None, "n_iter": n_iter}
            for p in results["params"]
        ]
        assert_allclose(results["mean_test_score"][is_candidate], chain_ladder.mean())


def test_backtest_needs_a_prior_for_the_tested_origin_periods(taylor_ashe):
    X, y = taylor_ashe
    cv = DiagonalSplit(n_splits=2)
    scorer = make_scorer(mean_squared_error, scale="incremental")
    bf = BornhuetterFerguson(ChainLadder(), prior=PRIOR_ALL)
    assert np.isfinite(cross_val_score(bf, X, y, cv=cv, scoring=scorer)).all()
    # The test cells of a split belong to all but the first origin periods.
    bf.set_params(prior=PRIOR_ALL.filter(pl.col("origin") >= 5))
    with pytest.warns(UserWarning, match="Scoring failed"):
        scores = cross_val_score(bf, X, y, cv=cv, scoring=scorer)
    assert np.isnan(scores).all()
    for scale in ("incremental", "cumulative"):
        scorer = make_scorer(mean_squared_error, scale=scale)
        with pytest.raises(ValueError, match="cells of origin periods without a prior"):
            cross_val_score(bf, X, y, cv=cv, scoring=scorer, error_score="raise")


def test_scorer_takes_the_key_columns_from_the_wrapped_estimator(two_lobs):
    X, y, prior = two_lobs
    bf = BornhuetterFerguson(ChainLadder(group_by="lob"), prior=prior).fit(X, y)
    future = bf.predict_development().filter(~pl.col("observed"))
    X_test, y_test = future.select("lob", "origin", "dev"), future["cumulative"]
    assert make_scorer(mean_squared_error)(bf, X_test, y_test) == 0
    scorer = make_scorer(mean_squared_error, scale="incremental")
    assert scorer(bf, X_test, y_test) == pytest.approx(0, abs=1e-12)
    with pytest.raises(ValueError, match="made with group_by='dev2', but the estima"):
        make_scorer(mean_squared_error, group_by="dev2")(bf, X_test, y_test)


# ----------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------
PRIOR = pl.DataFrame({"origin": [9, 10], "prior": [5e6, 6e6]})
PRIOR_ALL = pl.DataFrame({"origin": range(1, 11), "prior": [5e6] * 10})


@pytest.mark.parametrize(
    ("params", "error", "match"),
    [
        ({"estimator": ChainLadder}, TypeError, "estimator must be an estimator of"),
        ({"estimator": "chain ladder"}, TypeError, "estimator must be an estimator"),
        ({"estimator": WhittakerHenderson()}, TypeError, "estimator must be an est"),
        ({"prior": 5e6}, TypeError, "prior must be a polars.DataFrame or a prior"),
        ({"prior": LossRatio}, TypeError, "prior must be a polars.DataFrame or a pr"),
        ({"prior": None}, TypeError, "prior must be a polars.DataFrame or a prior"),
        ({"n_iter": 0}, ValueError, "n_iter must be a positive integer, got 0"),
        ({"n_iter": 1.0}, ValueError, "n_iter must be a positive integer, got 1.0"),
        ({"n_iter": True}, ValueError, "n_iter must be a positive integer, got True"),
        ({"n_iter": None}, ValueError, "n_iter must be a positive integer"),
        ({"prior": PRIOR.rename({"prior": "ultimate"})}, ValueError,
         r"prior is missing the columns \['prior'\]. It needs the origin column"),
        ({"prior": PRIOR.rename({"origin": "year"})}, ValueError,
         r"prior is missing the columns \['origin'\]"),
        ({"prior": pl.concat([PRIOR, PRIOR])}, ValueError,
         r"prior has several rows for the same \['origin'\]"),
        ({"prior": PRIOR.with_columns(prior=-pl.col("prior"))}, ValueError,
         "The frame prior must have non-negative finite values or null in the column 'prior'"),
        ({"prior": PRIOR.with_columns(prior=pl.lit(float("nan")))}, ValueError,
         "The frame prior must have non-negative finite values or null in the column 'prior'"),
        ({"prior": PRIOR.with_columns(prior=pl.lit(float("inf")))}, ValueError,
         "The frame prior must have non-negative finite values or null in the column 'prior'"),
        ({"prior": PRIOR.with_columns(origin=pl.lit(None, dtype=pl.Int64))}, ValueError,
         "and no null in the key columns"),
        ({"prior": PRIOR.with_columns(pl.col("prior").cast(pl.String))}, TypeError,
         "The column 'prior' of the frame prior must be numeric, got dtype String"),
        ({"prior": PRIOR.with_columns(pl.col("origin").cast(pl.Float64))}, TypeError,
         "Column 'origin' of the frame prior has dtype Float64, but the training data has"),
        ({"prior": PRIOR.with_columns(pl.col("origin") + 100)}, ValueError,
         "No origin period of the training data has a prior"),
        ({"prior": PRIOR.with_columns(prior=pl.lit(None, dtype=pl.Float64))},
         ValueError, "No origin period of the training data has a prior"),
        ({"prior": LossRatio(0.7, exposure="volume")}, ValueError,
         "X is missing the exposure column 'volume' that the prior names"),
        ({"prior": LossRatio(0.7, exposure="dev")}, ValueError,
         "The exposure column 'dev' is a key column of the estimator"),
        ({"prior": LossRatio(0.7, exposure="text")}, TypeError,
         "The exposure column 'text' must be numeric, got dtype String"),
        ({"prior": LossRatio(0.7, exposure="varying")}, ValueError,
         "'varying' must have the same value in all rows of an origin period"),
        ({"prior": LossRatio(0.7, exposure="partly_null")}, ValueError,
         "'partly_null' must have the same value in all rows of an origin period"),
        ({"prior": LossRatio(0.7, exposure="zero")}, ValueError,
         "The exposure column 'zero' must be positive and finite, or null"),
        ({"prior": CapeCod(exposure="negative")}, ValueError,
         "The exposure column 'negative' must be positive and finite, or null"),
        ({"prior": LossRatio(0.7, exposure="premium"), "prior__exposure": None}, TypeError,
         "exposure must be a column name"),
        ({"prior": LossRatio(0.7, exposure="premium"), "prior__loss_ratio": "high"},
         TypeError,
         "loss_ratio must be a number or a polars.DataFrame, got 'high'"),
        ({"prior": LossRatio(-0.1, exposure="premium")}, ValueError,
         "loss_ratio must be a non-negative finite number, got -0.1"),
        ({"prior": LossRatio(float("nan"), exposure="premium")}, ValueError,
         "loss_ratio must be a non-negative finite number"),
        ({"prior": LossRatio(PRIOR, exposure="premium")}, ValueError,
         r"loss_ratio is missing the columns \['loss_ratio'\]"),
        ({"prior": CapeCod(exposure="premium", decay=1.5)}, ValueError,
         "decay must be a number between 0 and 1, got 1.5"),
        ({"prior": CapeCod(exposure="premium", decay=-0.5)}, ValueError,
         "decay must be a number between 0 and 1"),
        ({"prior": CapeCod(exposure="premium"), "prior__decay": None}, ValueError,
         "decay must be a number between 0 and 1"),
        ({"prior": CapeCod(exposure="premium"), "prior__exposure": 3}, TypeError,
         "exposure must be a column name"),
    ],
)  # fmt: skip
def test_invalid_parameters(taylor_ashe, params, error, match):
    X, y = taylor_ashe
    X = X.with_columns(
        premium=pl.lit(5e6),
        text=pl.lit("a"),
        varying=pl.col("dev") * 1.0,
        partly_null=pl.when(pl.col("dev") > 1).then(1.0),
        zero=pl.lit(0.0),
        negative=pl.lit(-1.0),
    )
    bf = BornhuetterFerguson(ChainLadder(), prior=PRIOR).set_params(**params)
    with pytest.raises(error, match=match):
        bf.fit(X, y)
    assert not hasattr(bf, "estimator_")


def test_estimator_must_provide_factors(taylor_ashe):
    X, y = taylor_ashe
    inner = BornhuetterFerguson(ChainLadder(), prior=PRIOR)
    bf = BornhuetterFerguson(inner, prior=PRIOR)
    match = "BornhuetterFerguson has no development factors that another"
    with pytest.raises(TypeError, match=match):
        bf.fit(X, y)


def test_invalid_input_is_reported_by_the_estimator(taylor_ashe):
    X, y = taylor_ashe
    bf = BornhuetterFerguson(ChainLadder(), prior=PRIOR)
    with pytest.raises(ValueError, match="X is missing the columns"):
        bf.fit(X.rename({"dev": "lag"}), y)
    with pytest.raises(ValueError, match="sample_weight must not be negative"):
        bf.fit(X, y, sample_weight=-np.ones(X.height))
    bf.fit(X, y)
    with pytest.raises(ValueError, match="X is missing the columns"):
        bf.predict(X.rename({"dev": "lag"}))


# ----------------------------------------------------------------------------
# Conventions of scikit-learn
# ----------------------------------------------------------------------------
def test_not_fitted():
    bf = BornhuetterFerguson(ChainLadder(), prior=PRIOR)
    for predict in (bf.predict_ultimate, bf.predict_development, bf.predict_cashflow):
        with pytest.raises(NotFittedError):
            predict()
    with pytest.raises(NotFittedError):
        bf.predict(PRIOR)


def test_get_and_set_params():
    prior = CapeCod(exposure="premium")
    bf = BornhuetterFerguson(ChainLadder(tail=Tail(1.1)), prior=prior, n_iter=2)
    params = bf.get_params()
    assert params["n_iter"] == 2
    assert params["prior"] is prior
    assert params["prior__decay"] == 1.0
    assert params["prior__exposure"] == "premium"
    assert params["estimator__tail__factor"] == 1.1
    assert set(bf.get_params(deep=False)) == {"estimator", "prior", "n_iter"}
    bf.set_params(prior__decay=0.5, estimator__last_n=4, estimator__group_by="lob")
    assert prior.decay == 0.5
    assert bf.estimator.last_n == 4
    assert bf._keys().groups == ["lob"]
    assert repr(bf) == (
        "BornhuetterFerguson(estimator=ChainLadder(group_by='lob', last_n=4,\n"
        "                                          tail=Tail(factor=1.1)),\n"
        "                    n_iter=2, prior=CapeCod(decay=0.5, exposure='premium'))"
    )
    assert repr(LossRatio(0.7, exposure="premium")) == (
        "LossRatio(exposure='premium', loss_ratio=0.7)"
    )


def test_prior_and_loss_ratio_of_zero(wuthrich_merz):
    X, y, prior = wuthrich_merz
    zero = prior.with_columns(prior=pl.lit(0.0))
    for p in (
        zero,
        LossRatio(0, exposure="premium"),
        LossRatio(zero.rename({"prior": "loss_ratio"}), exposure="premium"),
    ):
        bf = BornhuetterFerguson(ChainLadder(), prior=p).fit(X, y)
        assert (bf.prior_["prior"] == 0).all()
        # Nothing is expected to come, so nothing is reserved.
        assert (bf.predict_ultimate()["reserve"] == 0).all()


@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan, 0.0, -1.0])
def test_exposure_must_be_positive_and_finite(wuthrich_merz, value):
    X, y, _ = wuthrich_merz
    X = X.with_columns(
        premium=pl.when(origin=4).then(value).otherwise("premium").cast(pl.Float64)
    )
    for prior in (LossRatio(0.7, exposure="premium"), CapeCod(exposure="premium")):
        bf = BornhuetterFerguson(ChainLadder(), prior=prior)
        with pytest.raises(ValueError, match="'origin': 4"):
            bf.fit(X, y)


def test_priors_have_no_state(wuthrich_merz):
    X, y, _ = wuthrich_merz
    for prior in (LossRatio(0.7, exposure="premium"), CapeCod(exposure="premium")):
        before = dict(vars(prior))
        bf = BornhuetterFerguson(ChainLadder(), prior=prior).fit(X, y)
        assert vars(prior) == before
        assert bf.prior is prior
        # What is estimated is an attribute of the estimator.
        assert bf.prior_["loss_ratio"].null_count() == 0


def test_fit_does_not_change_parameters(wuthrich_merz):
    X, y, prior = wuthrich_merz
    for p in (
        prior,
        LossRatio(prior.rename({"prior": "loss_ratio"}), exposure="premium"),
    ):
        bf = BornhuetterFerguson(ChainLadder(tail=1.05), prior=p, n_iter=1)
        before = bf.get_params()
        bf.fit(X, y)
        after = bf.get_params()
        assert all(after[name] is before[name] for name in before)


def test_clone_refit_and_pickle(two_lobs, wuthrich_merz):
    X, y, prior = two_lobs
    estimator = ChainLadder(group_by="lob")
    bf = BornhuetterFerguson(estimator, prior=prior, n_iter=2).fit(X, y)
    cloned = clone(bf)
    assert not hasattr(cloned, "estimator_")
    assert cloned.estimator is not bf.estimator
    assert cloned.prior is not bf.prior
    assert_frame_equal(cloned.prior, bf.prior)
    assert_frame_equal(cloned.fit(X, y).predict_ultimate(), bf.predict_ultimate())
    assert "BornhuetterFerguson" in bf._repr_html_()

    restored = pickle.loads(pickle.dumps(bf))
    assert_frame_equal(restored.predict_development(), bf.predict_development())
    assert_frame_equal(restored.prior_, bf.prior_)
    assert_frame_equal(restored.estimator_.factors_, bf.estimator_.factors_)

    # A second fit replaces everything, here with other key columns.
    X, y, prior = wuthrich_merz
    bf.set_params(estimator__group_by=None, prior=CapeCod(exposure="premium"))
    bf.fit(X, y)
    assert bf.prior_.columns[0] == "origin"
    assert bf.predict_ultimate().height == 10
    assert bf.score(X, y) == 1.0


def test_values_that_are_unknown(taylor_ashe):
    """The pattern leaves out their links, an origin period starts at its latest known value."""
    X, y = taylor_ashe
    is_cell = lambda origin, dev: (pl.col("origin") == origin) & (pl.col("dev") == dev)
    # A value within the triangle and one on the latest diagonal.
    unknown = is_cell(3, 4) | is_cell(6, 5)
    y_null = X.select(y=pl.when(unknown).then(None).otherwise(y))["y"]
    prior = pl.DataFrame({"origin": range(1, 11), "prior": [5e6] * 10})
    bf = BornhuetterFerguson(ChainLadder(), prior=prior)
    with pytest.warns(UserWarning, match="y contains null") as record:
        bf.fit(X, y_null)
    assert len(record) == 1
    assert "{'origin': 6, 'latest_dev': 4}" in str(record[0].message)

    with pytest.warns(UserWarning, match="y contains null"):
        chain_ladder = ChainLadder().fit(X, y_null)
    assert_frame_equal(bf.estimator_.factors_, chain_ladder.factors_)
    assert_frame_equal(bf.latest_, chain_ladder.latest_)
    assert bf.latest_.filter(origin=6).row(0) == (
        6,
        4,
        y.filter(X.select(is_cell(6, 4)).to_series()).item(),
    )
    developed = shares(bf.estimator_.factors_, bf.latest_["latest_dev"])
    assert_allclose(bf.prior_["developed"], developed, rtol=RTOL)
    result = bf.predict_ultimate()
    assert_allclose(
        result["ultimate"], result["latest"] + (1 - developed) * 5e6, rtol=RTOL
    )
    # The cell on the latest diagonal is predicted, the other one is not.
    development = bf.predict_development()
    cell = development.filter(origin=6, dev=5).row(0, named=True)
    assert cell["observed"] is False
    assert cell["cumulative"] > result.filter(origin=6)["latest"].item()
    assert development.filter(origin=3, dev=4)["cumulative"].to_list() == [None]
    cashflow = bf.predict_cashflow()
    assert (
        cashflow["calendar"].min()
        == development.filter(origin=6, dev=5)["calendar"].item()
    )
    assert_allclose(cashflow["incremental"].sum(), result["reserve"].sum(), rtol=RTOL)
    with pytest.raises(ValueError, match="whose value is unknown"):
        bf.predict(pl.DataFrame({"origin": [3], "dev": [4]}))
