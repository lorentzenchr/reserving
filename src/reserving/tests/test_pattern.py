"""Overrides of factors and tail factors."""

import numpy as np
import polars as pl
import pytest
from numpy.testing import assert_allclose
from polars.testing import assert_frame_equal

from reserving import ChainLadder, ExponentialDecay, Tail, WhittakerHenderson
from reserving.datasets import load_mortgage, load_taylor_ashe

from ._helpers import stack

RTOL = 1e-12


@pytest.fixture
def two_lobs():
    df = stack(motor=load_taylor_ashe(), mortgage=load_mortgage())
    return df.drop("claims"), df["claims"]


# ----------------------------------------------------------------------------
# Overrides
# ----------------------------------------------------------------------------
def test_override_replaces_single_factors(taylor_ashe):
    reference = ChainLadder().fit(*taylor_ashe)
    overrides = pl.DataFrame({"dev": [3, 10], "f": [1.8, 1.0]})
    cl = ChainLadder(factors=overrides).fit(*taylor_ashe)

    assert cl.factors_["dev"].to_list() == list(range(2, 11))
    expected_f = reference.factors_["f"].to_list()
    expected_f[1], expected_f[8] = 1.8, 1.0
    assert cl.factors_["f"].to_list() == expected_f
    assert cl.factors_["source"].to_list() == [
        *["estimated", "override"],
        *["estimated"] * 6,
        "override",
    ]
    # The estimate stays visible.
    for column in ("n_links", "volume", "f_raw"):
        assert cl.factors_[column].equals(reference.factors_[column])
    assert_frame_equal(cl.links_, reference.links_)
    # sigma and the standard error describe the estimated factor, not the one
    # that replaces it.
    is_override = pl.col("source") == "override"
    for column in ("sigma", "se"):
        assert cl.factors_.filter(is_override)[column].null_count() == 2
        assert cl.factors_.filter(~is_override)[column].equals(
            reference.factors_.filter(~pl.col("dev").is_in([3, 10]))[column]
        )

    # Prediction uses the final factors.
    ultimate = cl.predict_ultimate()
    assert ultimate.filter(origin=2)["reserve"].item() == 0
    youngest = ultimate.filter(origin=10)
    assert_allclose(
        youngest["ultimate"], youngest["latest"] * np.prod(expected_f), rtol=RTOL
    )


def test_override_of_sigma_and_se(taylor_ashe):
    overrides = pl.DataFrame(
        {
            "dev": [8, 9, 10],
            "f": [1.06, 1.05, 1.02],
            "sigma": [None, 40.0, 50.0],
            "se": [0.02, None, 0.01],
        }
    )
    cl = ChainLadder(factors=overrides).fit(*taylor_ashe)
    last = cl.factors_.tail(3)
    assert last["f"].to_list() == [1.06, 1.05, 1.02]
    # A missing value is not filled with the one of the estimated factor.
    assert last["sigma"].to_list() == [None, 40.0, 50.0]
    assert last["se"].to_list() == [0.02, None, 0.01]
    # Origin 2 only needs the last factor: C * sqrt(sigma^2 / C + se^2).
    origin_2 = pl.DataFrame({"origin": [2], "dev": [10]})
    latest = cl.latest_.filter(origin=2)["latest"].item()
    assert_allclose(
        cl.predict(origin_2, return_std=True)[1],
        latest * np.sqrt(50.0**2 / latest + 0.01**2),
    )
    # The others need a sigma or a standard error that was not given.
    with pytest.raises(ValueError, match="needs 'sigma' and 'se'") as excinfo:
        cl.predict_ultimate(return_std=True)
    assert "{'dev': 8}" in str(excinfo.value)
    assert cl.predict_ultimate().height == 10


def test_override_keeps_the_uncertainty_if_it_is_restated(taylor_ashe):
    """The recipe for a factor by judgement with the estimated uncertainty."""
    reference = ChainLadder().fit(*taylor_ashe)
    selected = reference.factors_.with_columns(
        f=pl.when(pl.col("dev") == 9).then(1.06).otherwise("f")
    )
    cl = ChainLadder(factors=selected).fit(*taylor_ashe)
    for column in ("sigma", "se"):
        assert cl.factors_[column].equals(reference.factors_[column])
    assert cl.predict_ultimate(return_std=True)["std"].is_not_null().all()


def test_override_with_own_factors_changes_nothing(two_lobs):
    reference = ChainLadder(group_by="lob").fit(*two_lobs)
    cl = ChainLadder(group_by="lob", factors=reference.factors_).fit(*two_lobs)
    assert_frame_equal(
        cl.factors_.drop("source"), reference.factors_.drop("source"), check_exact=True
    )
    assert cl.factors_["source"].unique().to_list() == ["override"]
    assert_frame_equal(
        cl.predict_ultimate(return_std=True),
        reference.predict_ultimate(return_std=True),
        check_exact=True,
    )


def test_pattern_of_one_fit_applied_to_other_data(taylor_ashe):
    """E.g. a market pattern, or one fitted on a longer history."""
    X, y = taylor_ashe
    pattern = ChainLadder().fit(X, y).factors_
    # A young portfolio with only 3 diagonals of its own.
    young = X.with_columns(y=y).filter(pl.col("origin") >= 8)
    own = ChainLadder().fit(young, young["y"])
    assert own.factors_["dev"].to_list() == [2, 3]

    cl = ChainLadder(factors=pattern).fit(young, young["y"])
    assert cl.factors_["dev"].to_list() == list(range(2, 11))
    assert_allclose(cl.factors_["f"], pattern["f"], rtol=0)
    assert_allclose(cl.factors_["sigma"], pattern["sigma"], rtol=0)
    assert cl.factors_["source"].unique().to_list() == ["override"]
    # Own estimates are kept for comparison, where there are any.
    assert_allclose(cl.factors_["f_raw"][:2], own.factors_["f"], rtol=0)
    assert cl.factors_["f_raw"][2:].null_count() == 7
    assert cl.factors_["n_links"].to_list() == [2, 1, 0, 0, 0, 0, 0, 0, 0]
    # All origin periods are developed to lag 10.
    result = cl.predict_ultimate(return_std=True)
    cumulative_factor = pattern["f"].reverse().cum_prod().reverse()
    assert_allclose(
        result["ultimate"],
        result["latest"] * cumulative_factor[:3].reverse(),
        rtol=RTOL,
    )
    assert (result["std"] > 0).all()


def test_override_extends_the_development(taylor_ashe):
    """A factor beyond the last observed lag acts like a tail factor."""
    overrides = pl.DataFrame({"dev": [11], "f": [1.05], "sigma": [10.0], "se": [0.01]})
    cl = ChainLadder(factors=overrides).fit(*taylor_ashe)
    tail = ChainLadder(tail=Tail(1.05, sigma=10.0, se=0.01)).fit(*taylor_ashe)
    assert cl.factors_["dev"].to_list() == list(range(2, 12))
    assert_frame_equal(cl.factors_.drop("source"), tail.factors_.drop("source"))
    assert_frame_equal(
        cl.predict_ultimate(return_std=True), tail.predict_ultimate(return_std=True)
    )
    # A tail comes after the last factor.
    both = ChainLadder(factors=overrides, tail=1.01).fit(*taylor_ashe)
    assert both.factors_["dev"].to_list() == list(range(2, 13))
    assert both.factors_["source"].to_list()[-2:] == ["override", "tail"]


def test_override_must_extend_the_development_without_gap(taylor_ashe, two_lobs):
    """A lag far beyond the data, e.g. a typing error, is refused."""
    for lags in ([12], [11, 13], [1_000_000_000]):
        overrides = pl.DataFrame({"dev": lags, "f": [1.01] * len(lags)})
        with pytest.raises(ValueError, match="not without a gap") as excinfo:
            ChainLadder(factors=overrides).fit(*taylor_ashe)
        expected = 12 if lags == [11, 13] else 11
        assert f"'expected_dev': {expected}" in str(excinfo.value)
    # The end of development is the one of each group: mortgage ends at lag 9.
    overrides = pl.DataFrame({"dev": [11], "f": [1.01]})
    with pytest.raises(ValueError, match="not without a gap") as excinfo:
        ChainLadder(group_by="lob", factors=overrides).fit(*two_lobs)
    assert "{'lob': 'mortgage', 'last_dev': 9, 'expected_dev': 10, 'dev': 11}" in str(
        excinfo.value
    )
    overrides = pl.DataFrame({"lob": ["motor"], "dev": [11], "f": [1.01]})
    cl = ChainLadder(group_by="lob", factors=overrides).fit(*two_lobs)
    assert cl.factors_.filter(lob="motor")["dev"].max() == 11


def test_tail_of_a_borrowed_pattern_is_not_applied_twice(taylor_ashe):
    pattern = ChainLadder(tail=1.05).fit(*taylor_ashe).factors_
    assert pattern.filter(source="tail").height == 1
    # Without a tail of its own, the borrowed one is used.
    cl = ChainLadder(factors=pattern).fit(*taylor_ashe)
    assert cl.factors_.filter(dev=11)["f"].item() == 1.05
    with pytest.raises(ValueError, match="factors already contains a tail factor"):
        ChainLadder(factors=pattern, tail=1.05).fit(*taylor_ashe)
    # The message says how to resolve it.
    without_tail = pattern.filter(pl.col("source") != "tail")
    cl = ChainLadder(factors=without_tail, tail=1.02).fit(*taylor_ashe)
    assert cl.factors_.tail(1).select("dev", "f", "source").row(0) == (11, 1.02, "tail")
    # A column `source` of another kind does not matter.
    other = pl.DataFrame({"dev": [10], "f": [1.02], "source": [3]})
    assert ChainLadder(factors=other, tail=1.02).fit(*taylor_ashe).factors_.height == 10


def test_override_per_group(two_lobs):
    reference = ChainLadder(group_by="lob").fit(*two_lobs)
    f = {
        (lob, dev): value
        for lob, dev, value in reference.factors_.select("lob", "dev", "f").rows()
    }

    # Without group column, a factor applies to all groups.
    overrides = pl.DataFrame({"dev": [2], "f": [5.0]})
    cl = ChainLadder(group_by="lob", factors=overrides).fit(*two_lobs)
    assert cl.factors_.filter(dev=2)["f"].to_list() == [5.0, 5.0]
    assert cl.factors_.filter(source="override").height == 2

    # With group column, to the named group. Unknown groups are ignored.
    overrides = pl.DataFrame(
        {"lob": ["motor", "liability"], "dev": [2, 2], "f": [5.0, 6.0]}
    )
    cl = ChainLadder(group_by="lob", factors=overrides).fit(*two_lobs)
    changed = cl.factors_.filter(source="override")
    assert changed.select("lob", "dev", "f").rows() == [("motor", 2, 5.0)]
    assert cl.factors_.filter(lob="mortgage", dev=2)["f"].item() == f[("mortgage", 2)]
    assert cl.factors_["lob"].unique().sort().to_list() == ["mortgage", "motor"]


def test_override_after_smoothing(taylor_ashe):
    """Order of the steps: estimate, smooth, override."""
    overrides = pl.DataFrame({"dev": [5], "f": [1.2]})
    cl = ChainLadder(smoother=WhittakerHenderson(lamb=1.0), factors=overrides)
    row = cl.fit(*taylor_ashe).factors_.filter(dev=5).row(0, named=True)
    assert row["source"] == "override"
    assert row["f"] == 1.2
    assert row["f_smooth"] is not None
    assert row["f_smooth"] != row["f_raw"]


@pytest.mark.parametrize(
    ("overrides", "error", "match"),
    [
        ({"dev": [2]}, ValueError, r"factors is missing the columns \['f'\]"),
        ({"lag": [2], "f": [1.5]}, ValueError, r"missing the columns \['dev'\]"),
        ({"dev": [2], "f": [0.0]}, ValueError, "positive finite values in 'f'"),
        ({"dev": [2], "f": [-1.5]}, ValueError, "positive finite values in 'f'"),
        ({"dev": [2], "f": [float("inf")]}, ValueError, "positive finite values"),
        ({"dev": [2], "f": [float("nan")]}, ValueError, "positive finite values"),
        ({"dev": [2], "f": [1.5], "se": [-0.1]}, ValueError, "non-negative values"),
        ({"dev": [2], "f": [1.5], "sigma": [-1.0]}, ValueError, "non-negative"),
        ({"dev": [None, 3], "f": [1.5, 1.2]}, ValueError, "no null in the key col"),
        ({"dev": [2, 2], "f": [1.5, 1.6]}, ValueError, "several rows for the same"),
        ({"dev": ["a"], "f": [1.5]}, TypeError, "'dev' of factors has dtype String"),
        ({"dev": [None], "f": [1.5]}, TypeError, "'dev' of factors has dtype Null"),
        # A lag of 2.5 is not the lag 2, and 2.0 has to be an integer as well.
        ({"dev": [2.5], "f": [1.5]}, TypeError, "'dev' of factors has dtype Float64"),
        ({"dev": [2.0], "f": [1.5]}, TypeError, "'dev' of factors has dtype Float64"),
        ({"dev": [2], "f": ["a"]}, TypeError, "'f', 'sigma' and 'se' of factors"),
    ],
)
def test_invalid_overrides(taylor_ashe, overrides, error, match):
    with pytest.raises(error, match=match):
        ChainLadder(factors=pl.DataFrame(overrides)).fit(*taylor_ashe)


# ----------------------------------------------------------------------------
# Tail
# ----------------------------------------------------------------------------
def test_tail_factor(taylor_ashe):
    reference = ChainLadder().fit(*taylor_ashe)
    cl = ChainLadder(tail=1.05).fit(*taylor_ashe)
    assert cl.factors_.height == reference.factors_.height + 1
    assert_frame_equal(cl.factors_.head(9), reference.factors_)
    assert cl.factors_.row(-1, named=True) == {
        "dev": 11,
        "n_links": 0,
        "volume": None,
        "f_raw": None,
        "f_smooth": None,
        "f": 1.05,
        "sigma": None,
        "se": None,
        "source": "tail",
    }
    assert_allclose(
        cl.predict_ultimate()["ultimate"],
        reference.predict_ultimate()["ultimate"] * 1.05,
        rtol=RTOL,
    )
    assert cl.predict_development().height == 10 * 11
    # A number is a Tail without uncertainty.
    assert_frame_equal(
        ChainLadder(tail=Tail(1.05)).fit(*taylor_ashe).factors_, cl.factors_
    )


def test_standard_errors_need_the_uncertainty_of_the_tail(taylor_ashe):
    for tail in (1.05, Tail(1.05, se=0.01), Tail(1.05, sigma=10.0)):
        cl = ChainLadder(tail=tail).fit(*taylor_ashe)
        with pytest.raises(ValueError, match="needs 'sigma' and 'se'") as excinfo:
            cl.predict_ultimate(return_std=True)
        assert "{'dev': 11}" in str(excinfo.value)
        X = taylor_ashe[0]
        # Only cells that are developed by the tail need its uncertainty.
        after_tail = pl.DataFrame({"origin": [3], "dev": [11]})
        with pytest.raises(ValueError, match="needs 'sigma' and 'se'"):
            cl.predict(after_tail, return_std=True)
        before_tail = pl.DataFrame({"origin": [3], "dev": [10]})
        assert cl.predict(before_tail, return_std=True)[1] > 0
        assert_allclose(cl.predict(X, return_std=True)[1], 0)
        assert cl.predict_ultimate().height == 10


def test_tail_without_uncertainty_equals_no_tail(taylor_ashe):
    reference = ChainLadder().fit(*taylor_ashe)
    cl = ChainLadder(tail=Tail(1.0, se=0, sigma=0)).fit(*taylor_ashe)
    assert_frame_equal(
        cl.predict_ultimate(return_std=True),
        reference.predict_ultimate(return_std=True),
        rel_tol=RTOL,
    )
    assert_frame_equal(
        cl.predict_ultimate(total=True, return_std=True),
        reference.predict_ultimate(total=True, return_std=True),
        rel_tol=RTOL,
    )


def test_tail_per_group(two_lobs):
    cl = ChainLadder(group_by="lob", tail=Tail(1.05, se=0.02, sigma=71.0))
    tails = cl.fit(*two_lobs).factors_.filter(source="tail")
    # Each group gets the tail after its own last lag.
    assert tails.select("lob", "dev", "f").rows() == [
        ("mortgage", 10, 1.05),
        ("motor", 11, 1.05),
    ]


def test_tail_from_curve(two_lobs):
    X, y = two_lobs
    curve = ExponentialDecay(start_dev=4)
    cl = ChainLadder(group_by="lob", tail=Tail(curve, se=0.01, sigma=5.0)).fit(X, y)
    tails = cl.factors_.filter(source="tail")
    assert tails["dev"].to_list() == [10, 11]
    assert tails["se"].to_list() == [0.01, 0.01]
    for lob, estimated in tails.select("lob", "f").rows():
        factors = cl.factors_.filter(lob=lob, source="estimated")
        expected = curve.tail_factor(factors["dev"].to_numpy(), factors["f"].to_numpy())
        assert estimated == expected
        assert 1 < estimated < 1.2
    assert cl.predict_ultimate(return_std=True)["std"].is_not_null().all()


def test_tail_from_curve_uses_final_factors(taylor_ashe):
    """The curve extrapolates the factors after smoothing and overrides."""
    curve = ExponentialDecay(start_dev=4)
    overrides = pl.DataFrame({"dev": [10], "f": [1.04]})
    cl = ChainLadder(factors=overrides, tail=Tail(curve)).fit(*taylor_ashe)
    final = cl.factors_.filter(pl.col("source") != "tail")
    expected = curve.tail_factor(final["dev"].to_numpy(), final["f"].to_numpy())
    assert cl.factors_.filter(source="tail")["f"].item() == expected
    reference = ChainLadder(tail=Tail(curve)).fit(*taylor_ashe)
    assert reference.factors_.filter(source="tail")["f"].item() != expected


def test_tail_from_curve_failure_names_the_group(two_lobs):
    X, y = two_lobs
    # Mortgage factors beyond lag 9 do not exist, so nothing to extrapolate.
    cl = ChainLadder(group_by="lob", tail=Tail(ExponentialDecay(start_dev=10)))
    with pytest.raises(
        ValueError, match="Estimating the tail factor failed"
    ) as excinfo:
        cl.fit(X, y)
    assert "for group {'lob': 'mortgage'}" in str(excinfo.value)
    assert "needs at least 2 development factors" in str(excinfo.value)


@pytest.mark.parametrize(
    ("tail", "error", "match"),
    [
        (Tail(-1.0), ValueError, "tail factor must be positive"),
        (Tail(float("nan")), ValueError, "tail factor must be positive"),
        (Tail("1.05"), TypeError, "positive number or a curve"),  # type: ignore[arg-type]
        (Tail(WhittakerHenderson()), TypeError, "positive number or a curve"),
        (Tail(float("inf")), ValueError, "tail factor must be positive and finite"),
        (Tail(True), TypeError, "positive number or a curve"),
        # The class instead of an instance.
        (Tail(ExponentialDecay), TypeError, "positive number or a curve"),  # type: ignore[arg-type]
        (Tail(1.05, se=-0.1), ValueError, "se must be a non-negative finite number"),
        (Tail(1.05, se=float("inf")), ValueError, "se must be a non-negative finite"),
        (Tail(1.05, se=True), ValueError, "se must be a non-negative finite number"),
        (Tail(1.05, sigma="a"), ValueError, "sigma must be a non-negative finite"),  # type: ignore[arg-type]
    ],
)
def test_invalid_tail(taylor_ashe, tail, error, match):
    with pytest.raises(error, match=match):
        ChainLadder(tail=tail).fit(*taylor_ashe)


def test_tail_is_a_parameter_object():
    tail = Tail(1.05, se=0.02, sigma=71.0)
    assert tail.get_params() == {"factor": 1.05, "se": 0.02, "sigma": 71.0}
    assert repr(tail) == "Tail(factor=1.05, se=0.02, sigma=71.0)"
    nested = Tail(ExponentialDecay(start_dev=3))
    assert nested.get_params()["factor__start_dev"] == 3
