import numpy as np
import polars as pl
import pytest
from numpy.testing import assert_allclose
from polars.testing import assert_frame_equal
from scipy.signal import whittaker_henderson

from reserving import ChainLadder, ExponentialDecay, WhittakerHenderson
from reserving.datasets import load_mortgage, load_taylor_ashe

from ._helpers import stack


@pytest.fixture
def raw(taylor_ashe):
    """Estimated factors of the triangle of Taylor and Ashe."""
    return ChainLadder().fit(*taylor_ashe).factors_


# ----------------------------------------------------------------------------
# Whittaker-Henderson
# ----------------------------------------------------------------------------
def test_whittaker_henderson_in_factors(taylor_ashe, raw):
    cl = ChainLadder(smoother=WhittakerHenderson(lamb=10, start_dev=None)).fit(
        *taylor_ashe
    )
    factors = cl.factors_
    assert factors["source"].unique().to_list() == ["smoothed"]
    assert factors["f"].equals(factors["f_smooth"].alias("f"))
    assert not factors["f"].equals(raw["f"])
    # Everything else is as estimated.
    for column in ("dev", "n_links", "volume", "f_raw", "sigma", "se"):
        assert factors[column].equals(raw[column])
    assert_frame_equal(cl.links_, ChainLadder().fit(*taylor_ashe).links_)
    # Prediction uses the smoothed factors.
    youngest = cl.predict_ultimate().filter(origin=10)
    assert_allclose(youngest["ultimate"], youngest["latest"] * factors["f"].product())


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("lamb", [1e-3, 1, 1e3, "reml"])
def test_whittaker_henderson_preserves_the_weighted_sum(raw, lamb, order):
    """With volume weights, moments below `order` of the factors are kept."""
    smoother = WhittakerHenderson(lamb=lamb, order=order, start_dev=None)
    dev, f, volume = (raw[c].to_numpy() for c in ("dev", "f", "volume"))
    smoothed = smoother.smooth(dev, f, volume)
    for power in range(order):
        assert_allclose(
            np.sum(volume * dev**power * smoothed),
            np.sum(volume * dev**power * f),
            rtol=1e-8,
        )


def test_whittaker_henderson_limits(raw):
    dev, f, volume = (raw[c].to_numpy() for c in ("dev", "f", "volume"))
    # No penalty returns the estimated factors.
    assert_allclose(
        WhittakerHenderson(lamb=0, start_dev=None).smooth(dev, f, volume), f, rtol=1e-12
    )
    # A large penalty of order 2 gives the weighted regression line.
    smoothed = WhittakerHenderson(lamb=1e9, start_dev=None).smooth(dev, f, volume)
    line = np.polynomial.Polynomial.fit(dev, f, deg=1, w=np.sqrt(volume))(dev)
    assert_allclose(smoothed, line, rtol=1e-5)
    # ... and of order 1 the weighted mean.
    smoothed = WhittakerHenderson(lamb=1e9, order=1, start_dev=None).smooth(
        dev, f, volume
    )
    assert_allclose(smoothed, np.average(f, weights=volume), rtol=1e-5)


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("lamb", [0.5, "reml"])
def test_whittaker_henderson_does_not_depend_on_the_scale_of_the_volume(
    raw, lamb, order
):
    """E.g. claims in units or in thousands, a small or a large portfolio."""
    dev, f, volume = (raw[c].to_numpy() for c in ("dev", "f", "volume"))
    smoother = WhittakerHenderson(lamb=lamb, order=order, start_dev=None)
    expected = smoother.smooth(dev, f, volume / volume.mean())
    for scale in (1e-6, 1.0, 1e6):
        assert_allclose(smoother.smooth(dev, f, scale * volume), expected, rtol=1e-6)
    # The estimated factors are not smoothed away.
    assert np.ptp(expected) > 0.5


@pytest.mark.parametrize("lamb", [5.0, "reml"])
def test_whittaker_henderson_is_scipy(raw, lamb):
    dev, f, volume = (raw[c].to_numpy() for c in ("dev", "f", "volume"))
    weighted = WhittakerHenderson(lamb=lamb, start_dev=None).smooth(dev, f, volume)
    # The weights are scaled to a mean of 1. Scaled in another way, they may
    # differ in the last bit. The optimiser of REML amplifies such a difference,
    # depending on the build of numpy and scipy.
    expected = whittaker_henderson(
        f, lamb=lamb, order=2, weights=volume / volume.mean()
    )
    assert_allclose(weighted, expected.x, rtol=1e-6 if lamb == "reml" else 1e-12)
    smoother = WhittakerHenderson(lamb=lamb, weights=None, start_dev=None)
    unweighted = smoother.smooth(dev, f, volume)
    expected = whittaker_henderson(f, lamb=lamb, order=2)
    assert_allclose(unweighted, expected.x, rtol=1e-12)
    assert not np.allclose(weighted, unweighted)


def test_start_dev(taylor_ashe, raw):
    smoother = WhittakerHenderson(lamb=2.0, start_dev=5)
    factors = ChainLadder(smoother=smoother).fit(*taylor_ashe).factors_
    early, late = factors.filter(pl.col("dev") < 5), factors.filter(pl.col("dev") >= 5)
    assert early["source"].unique().to_list() == ["estimated"]
    assert early["f_smooth"].null_count() == 3
    assert early["f"].equals(raw["f"][:3])
    assert late["source"].unique().to_list() == ["smoothed"]
    # The later factors are smoothed on their own.
    f, volume = (raw[c].to_numpy()[3:] for c in ("f", "volume"))
    expected = whittaker_henderson(f, lamb=2.0, weights=volume / volume.mean()).x
    assert_allclose(late["f"], expected, rtol=1e-12)
    # A start beyond the last lag smooths nothing.
    factors = (
        ChainLadder(smoother=WhittakerHenderson(start_dev=11))
        .fit(*taylor_ashe)
        .factors_
    )
    assert_frame_equal(factors, raw)


def test_defaults_smooth_little_and_not_the_first_factors(taylor_ashe, raw):
    """The defaults are a small penalty and a start after two origin periods."""
    smoother = WhittakerHenderson()
    assert (smoother.lamb, smoother.start_dev) == (0.03, "auto")
    cl = ChainLadder(smoother=smoother).fit(*taylor_ashe)
    factors = cl.factors_
    # Yearly origin periods and yearly lags from 1 on: smoothing starts at lag 3.
    assert factors.filter(source="estimated")["dev"].to_list() == [2]
    assert factors.filter(source="smoothed")["dev"].to_list() == list(range(3, 11))
    explicit = WhittakerHenderson(lamb=0.03, start_dev=3)
    assert_frame_equal(
        ChainLadder(smoother=explicit).fit(*taylor_ashe).factors_, factors
    )
    assert cl.smoothing_["lamb"].to_list() == [0.03]
    # The smoothed factors stay close to the estimated ones.
    late = factors.filter(source="smoothed")
    assert not late["f"].equals(late["f_raw"].alias("f"))
    assert_allclose(late["f"], late["f_raw"], rtol=0.02)
    reserve = cl.predict_ultimate(total=True)["reserve"].item()
    expected = ChainLadder().fit(*taylor_ashe).predict_ultimate(total=True)
    assert_allclose(reserve, expected["reserve"].item(), rtol=0.01)


@pytest.mark.parametrize(
    ("origin_length", "first_dev", "expected"),
    [(1, 1, 3), (1, 0, 2), (4, 1, 9), (4, 0, 8), (2, 1, 5), (12, 1, 25)],
)
def test_automatic_start_is_after_two_origin_periods(
    origin_length, first_dev, expected
):
    """E.g. lag 3 for yearly and lag 9 for quarterly lags of yearly origins."""
    n_origins = 30 // origin_length + 3
    rng = np.random.default_rng(0)
    rows = []
    for origin in range(n_origins):
        n_lags = origin_length * (n_origins - origin)
        value = 100.0 * rng.uniform(0.9, 1.1)
        for lag in range(n_lags):
            value *= 1 + rng.uniform(0.9, 1.1) / (lag + 1) ** 1.5
            rows.append((origin, first_dev + lag, value))
    df = pl.DataFrame(rows, schema=["origin", "dev", "claims"], orient="row")
    cl = ChainLadder(origin_length=origin_length, smoother=WhittakerHenderson())
    factors = cl.fit(df.select("origin", "dev"), df["claims"]).factors_
    assert factors.filter(source="smoothed")["dev"].min() == expected
    assert factors.filter(source="estimated")["dev"].max() == expected - 1
    # The same as the start given as a number.
    explicit = WhittakerHenderson(start_dev=expected)
    cl = ChainLadder(origin_length=origin_length, smoother=explicit)
    assert_frame_equal(
        cl.fit(df.select("origin", "dev"), df["claims"]).factors_, factors
    )


def test_automatic_start_per_group():
    """Every group starts after two origin periods from its own first lag."""
    motor = load_taylor_ashe()
    late = load_mortgage().with_columns(pl.col("dev") + 3)
    df = stack(motor=motor, late=late)
    cl = ChainLadder(group_by="lob", smoother=WhittakerHenderson())
    factors = cl.fit(df, df["claims"]).factors_.filter(source="smoothed")
    assert factors.filter(lob="motor")["dev"].min() == 3
    assert factors.filter(lob="late")["dev"].min() == 6


def test_automatic_start_of_a_direct_call():
    """Without an estimator, the first lag is the one before the first factor."""
    dev = np.arange(2, 12)
    f = 1 + 1 / dev**2.0
    volume = np.ones(10)
    smoothed = WhittakerHenderson().smooth(dev, f, volume)
    assert np.isnan(smoothed[:1]).all()
    assert np.isfinite(smoothed[1:]).all()
    quarterly = WhittakerHenderson().smooth(dev, f, volume, origin_length=4)
    assert np.isnan(quarterly[:7]).all()
    assert np.isfinite(quarterly[7:]).all()
    told = WhittakerHenderson().smooth(dev, f, volume, first_dev=0)
    assert np.isfinite(told).all()


def test_smoothing_per_group():
    df = stack(motor=load_taylor_ashe(), mortgage=load_mortgage())
    smoother = WhittakerHenderson()
    together = ChainLadder(group_by="lob", smoother=smoother).fit(df, df["claims"])
    for lob in ("motor", "mortgage"):
        part = df.filter(lob=lob)
        alone = ChainLadder(smoother=smoother).fit(part, part["claims"])
        assert_allclose(
            together.factors_.filter(lob=lob)["f_smooth"], alone.factors_["f_smooth"]
        )


def test_fitted_model_tells_what_the_smoother_estimated(taylor_ashe, raw):
    """In particular the penalty that REML chose, per group."""
    assert ChainLadder().fit(*taylor_ashe).smoothing_ is None

    smoother = WhittakerHenderson(lamb="reml", start_dev=4)
    cl = ChainLadder(smoother=smoother).fit(*taylor_ashe)
    assert cl.smoothing_.schema == {"lamb": pl.Float64}
    f, volume = (raw[c].to_numpy()[2:] for c in ("f", "volume"))
    expected = whittaker_henderson(f, lamb="reml", weights=volume / volume.mean())
    assert cl.smoothing_["lamb"].to_list() == [expected.lamb]
    # Refitting with the stored penalty gives the same factors.
    fixed = WhittakerHenderson(lamb=cl.smoothing_["lamb"].item(), start_dev=4)
    again = ChainLadder(smoother=fixed).fit(*taylor_ashe)
    assert_allclose(again.factors_["f"], cl.factors_["f"], rtol=1e-12)
    assert again.smoothing_["lamb"].to_list() == [expected.lamb]

    # One row per group, also for a group of which nothing is smoothed.
    df = stack(motor=load_taylor_ashe(), mortgage=load_mortgage())
    smoother = WhittakerHenderson(start_dev=10)
    with pytest.raises(ValueError, match="needs more than 2 development factors"):
        ChainLadder(group_by="lob", smoother=smoother).fit(df, df["claims"])
    smoother = WhittakerHenderson(order=1, start_dev=8)
    grouped = ChainLadder(group_by="lob", smoother=smoother).fit(df, df["claims"])
    assert grouped.smoothing_.columns == ["lob", "lamb"]
    assert grouped.smoothing_["lob"].to_list() == ["mortgage", "motor"]
    assert grouped.smoothing_["lamb"].is_null().to_list() == [False, False]
    young = df.filter((pl.col("lob") == "motor") | (pl.col("dev") <= 7))
    grouped = ChainLadder(group_by="lob", smoother=smoother).fit(young, young["claims"])
    assert grouped.smoothing_["lamb"].is_null().to_list() == [True, False]

    # The parameters of a curve.
    cl = ChainLadder(smoother=ExponentialDecay(start_dev=4)).fit(*taylor_ashe)
    assert cl.smoothing_.columns == ["intercept", "slope"]
    intercept, slope = cl.smoothing_.row(0)
    late = cl.factors_.filter(pl.col("dev") >= 4)
    assert_allclose(late["f"], 1 + np.exp(intercept + slope * late["dev"]), rtol=1e-12)


def test_reml_is_refused_with_a_lag_without_factor(taylor_ashe):
    """REML of scipy fails with a weight of zero and would smooth nothing."""
    X, y = taylor_ashe
    weight = X.select(w=pl.when(pl.col("dev") == 5).then(0.0).otherwise(1.0))["w"]
    cl = ChainLadder(smoother=WhittakerHenderson(lamb="reml"))
    with pytest.raises(ValueError, match="lamb='reml' cannot be used") as excinfo:
        cl.fit(X, y, sample_weight=weight)
    assert "here the lags [5]" in str(excinfo.value)
    # A number works, and so does a range without the lag.
    cl = ChainLadder(smoother=WhittakerHenderson(lamb=1.0))
    assert cl.fit(X, y, sample_weight=weight).factors_["f"].null_count() == 1
    cl = ChainLadder(smoother=WhittakerHenderson(lamb="reml", start_dev=6))
    factors = cl.fit(X, y, sample_weight=weight).factors_
    assert factors.filter(source="smoothed")["dev"].to_list() == [6, 7, 8, 9, 10]


def test_smoothed_factors_must_be_positive(taylor_ashe):
    class Negative:
        def smooth(self, dev, f, volume):
            return np.where(dev == 4, -0.5, np.nan)

    with pytest.raises(ValueError, match="factors that are not positive and finite"):
        ChainLadder(smoother=Negative()).fit(*taylor_ashe)

    class Infinite(Negative):
        def smooth(self, dev, f, volume):
            return np.where(dev == 4, np.inf, f)

    df = stack(motor=load_taylor_ashe(), mortgage=load_mortgage())
    with pytest.raises(ValueError, match=r"for group \{'lob': 'mortgage'\}"):
        ChainLadder(group_by="lob", smoother=Infinite()).fit(df, df["claims"])


def test_smoother_that_only_has_the_method_smooth(taylor_ashe, raw):
    """The minimal protocol of a smoother."""

    class Halfway:
        def smooth(self, dev, f, volume):
            return (f + 1) / 2

    cl = ChainLadder(smoother=Halfway()).fit(*taylor_ashe)
    assert_allclose(cl.factors_["f"], (raw["f"] + 1) / 2, rtol=1e-12)
    assert cl.factors_["source"].unique().to_list() == ["smoothed"]
    assert cl.smoothing_.shape == (1, 0)


def test_smoother_bridges_a_lag_without_factor(taylor_ashe, raw):
    X, y = taylor_ashe
    weight = X.select(w=pl.when(pl.col("dev") == 6).then(0.0).otherwise(1.0))["w"]
    cl = ChainLadder(smoother=WhittakerHenderson(lamb=2.0, start_dev=None))
    factors = cl.fit(X, y, sample_weight=weight).factors_
    row = factors.filter(dev=6).row(0, named=True)
    # A missing factor stays missing, it is not invented by the smoother.
    assert (row["f_raw"], row["f_smooth"], row["f"]) == (None, None, None)
    assert row["source"] == "estimated"
    others = factors.filter(pl.col("dev") != 6)
    assert others["source"].unique().to_list() == ["smoothed"]
    assert others["f"].is_finite().all()
    # The other factors are smoothed across the gap, with weight zero in it.
    f, volume = (raw[c].to_numpy().copy() for c in ("f", "volume"))
    f[4], volume[4] = 0.0, 0.0
    expected = whittaker_henderson(f, lamb=2.0, weights=volume / volume.sum() * 8).x
    assert_allclose(others["f"], np.delete(expected, 4), rtol=1e-12)


def test_whittaker_henderson_too_few_factors():
    X = pl.DataFrame({"origin": [1, 1, 1, 2, 2, 3], "dev": [1, 2, 3, 1, 2, 1]})
    cl = ChainLadder(smoother=WhittakerHenderson(start_dev=None))
    with pytest.raises(
        ValueError, match="Smoothing the development factors failed"
    ) as excinfo:
        cl.fit(X, [100.0, 150.0, 165.0, 80.0, 130.0, 50.0])
    assert "needs more than 2 development factors, got 2" in str(excinfo.value)
    # The message says where smoothing started.
    cl = ChainLadder(smoother=WhittakerHenderson())
    with pytest.raises(ValueError, match="got 1 from development lag 3 on") as excinfo:
        cl.fit(X, [100.0, 150.0, 165.0, 80.0, 130.0, 50.0])
    assert "start_dev decides where smoothing starts" in str(excinfo.value)
    grouped = X.with_columns(lob=pl.lit("a"))
    cl = ChainLadder(group_by="lob", smoother=WhittakerHenderson())
    with pytest.raises(ValueError, match=r"failed for group \{'lob': 'a'\}"):
        cl.fit(grouped, [100.0, 150.0, 165.0, 80.0, 130.0, 50.0])


@pytest.mark.parametrize(
    ("params", "error", "match"),
    [
        ({"lamb": -1.0}, ValueError, "lamb must be a non-negative finite number"),
        ({"lamb": "gcv"}, ValueError, "lamb must be a non-negative finite number"),
        ({"lamb": None}, ValueError, "lamb must be a non-negative finite number"),
        ({"lamb": float("inf")}, ValueError, "lamb must be a non-negative finite"),
        ({"lamb": True}, ValueError, "lamb must be a non-negative finite number"),
        ({"order": 0}, ValueError, "order must be a positive integer"),
        ({"order": 1.5}, ValueError, "order must be a positive integer"),
        ({"order": True}, ValueError, "order must be a positive integer"),
        ({"weights": "equal"}, ValueError, "weights must be 'volume' or None"),
        ({"start_dev": 2.5}, TypeError, "start_dev must be an integer, 'auto' or"),
        ({"start_dev": True}, TypeError, "start_dev must be an integer, 'auto' or"),
        ({"start_dev": "4"}, ValueError, "start_dev must be an integer, 'auto' or"),
        ({"start_dev": "Auto"}, ValueError, "start_dev must be an integer, 'auto'"),
    ],
)
def test_invalid_whittaker_henderson(taylor_ashe, params, error, match):
    with pytest.raises(error, match=match):
        ChainLadder(smoother=WhittakerHenderson(**params)).fit(*taylor_ashe)


def test_smoothers_are_parameter_objects():
    smoother = WhittakerHenderson(1e3, start_dev=1)
    assert smoother.get_params() == {
        "lamb": 1e3,
        "order": 2,
        "weights": "volume",
        "start_dev": 1,
    }
    assert repr(smoother) == "WhittakerHenderson(lamb=1000.0, start_dev=1)"
    assert repr(ExponentialDecay(start_dev=3)) == "ExponentialDecay(start_dev=3)"
    # Smoothing leaves no state behind.
    before = dict(vars(smoother))
    smoother.smooth(np.arange(5), np.linspace(2, 1, 5), np.ones(5))
    assert vars(smoother) == before


# ----------------------------------------------------------------------------
# Exponential decay
# ----------------------------------------------------------------------------
def test_exponential_decay_recovers_an_exact_curve():
    dev = np.arange(2, 12)
    f = 1 + np.exp(0.5 - 0.6 * dev)
    curve = ExponentialDecay()
    assert_allclose(curve.smooth(dev, f, np.ones_like(f)), f, rtol=1e-12)
    # The tail factor is the infinite product of the extrapolated factors.
    beyond = np.arange(12, 500)
    expected = np.prod(1 + np.exp(0.5 - 0.6 * beyond))
    assert_allclose(curve.tail_factor(dev, f), expected, rtol=1e-12)
    assert curve.tail_factor(dev, f) > 1


def test_exponential_decay_as_smoother(taylor_ashe, raw):
    cl = ChainLadder(smoother=ExponentialDecay(start_dev=4)).fit(*taylor_ashe)
    factors = cl.factors_
    assert factors["source"].to_list() == ["estimated"] * 2 + ["smoothed"] * 7
    late = factors.filter(pl.col("dev") >= 4)
    # log(f - 1) is linear in the lag, with a negative slope.
    log_excess = (late["f"] - 1).log().to_numpy()
    assert_allclose(np.diff(log_excess, n=2), 0, atol=1e-12)
    assert np.all(np.diff(log_excess) < 0)
    slope, intercept = np.polyfit(
        raw["dev"].to_numpy()[2:], np.log(raw["f"].to_numpy()[2:] - 1), deg=1
    )
    assert_allclose(log_excess, intercept + slope * late["dev"].to_numpy(), rtol=1e-10)


def test_exponential_decay_ignores_factors_not_above_one():
    dev = np.arange(2, 9)
    f = 1 + np.exp(1.0 - 0.5 * dev)
    expected = ExponentialDecay().tail_factor(dev, f)
    f_with_noise = f.copy()
    f_with_noise[3] = 0.98
    # The curve is fitted to the other factors and replaces this one, too. As
    # this turns a decrease into an increase, the smoother warns.
    with pytest.warns(UserWarning, match=r"replaces 1 development factor.*\[5\]"):
        smoothed = ExponentialDecay().smooth(dev, f_with_noise, np.ones_like(f))
    assert_allclose(smoothed, f, rtol=1e-10)
    # For a tail factor, leaving such factors out is the common practice.
    assert_allclose(ExponentialDecay().tail_factor(dev, f_with_noise), expected)


def test_exponential_decay_warns_once_for_all_groups():
    """Claims that develop downwards cannot be smoothed by a decay towards 1."""
    pattern = np.cumprod([1.0, 1.40, 1.10, 0.975, 0.945, 0.975, 1.0, 0.995])
    rows = [
        (lob, origin, dev + 1, scale * pattern[dev] * (1 + 0.001 * (origin % 3 - 1)))
        for lob, scale in (("a", 1000.0), ("b", 50.0))
        for origin in range(8)
        for dev in range(8 - origin)
    ]
    df = pl.DataFrame(rows, schema=["lob", "origin", "dev", "claims"], orient="row")
    X, y = df.drop("claims"), df["claims"]
    raw = ChainLadder(group_by="lob").fit(X, y)
    assert (raw.factors_.filter(lob="a")["f"] < 1).sum() >= 3
    with pytest.warns(UserWarning) as record:
        cl = ChainLadder(group_by="lob", smoother=ExponentialDecay()).fit(X, y)
    assert len(record) == 1
    message = str(record[0].message)
    assert "ExponentialDecay replaces" in message
    assert "For group {'lob': 'a'}." in message
    assert "There are 1 more warnings of this kind" in message
    # The warning is about a change of direction: from lag 3 on, the claims
    # decrease, but the smoothed factors let them increase.
    late = pl.col("latest_dev").is_between(3, 5)
    assert raw.predict_ultimate().filter(late)["reserve"].max() < 0
    assert cl.predict_ultimate().filter(late)["reserve"].min() > 0
    # Without groups, the message has no group.
    one = df.filter(lob="a").drop("lob")
    with pytest.warns(UserWarning) as record:
        ChainLadder(smoother=ExponentialDecay()).fit(one.drop("claims"), one["claims"])
    assert len(record) == 1
    assert "For group" not in str(record[0].message)
    assert "more warnings" not in str(record[0].message)


def test_exponential_decay_errors():
    dev = np.arange(2, 7)
    growing = np.array([1.01, 1.02, 1.03, 1.05, 1.08])
    with pytest.raises(ValueError, match="do not decay towards 1"):
        ExponentialDecay().tail_factor(dev, growing)
    below = np.array([0.99, 0.98, 1.0, 0.97, 1.01])
    with pytest.raises(
        ValueError, match="at least 2 development factors greater than 1"
    ):
        ExponentialDecay().tail_factor(dev, below)
    with pytest.raises(
        ValueError, match="at least 2 development factors greater than 1"
    ):
        ExponentialDecay().smooth(dev, below, np.ones(5))
    with pytest.raises(TypeError, match="start_dev must be an integer or None"):
        ExponentialDecay(start_dev="4").tail_factor(dev, growing[::-1])
    # The automatic start is a parameter of WhittakerHenderson only.
    with pytest.raises(TypeError, match="start_dev must be an integer or None"):
        ExponentialDecay(start_dev="auto").smooth(dev, growing[::-1], np.ones(5))


def test_smooth_called_directly():
    f = np.array([2.0, 1.5, 1.2, 1.1])
    with pytest.raises(ValueError, match="consecutive development lags"):
        WhittakerHenderson(lamb=1.0).smooth(np.array([2, 3, 5, 6]), f, np.ones(4))
    with pytest.raises(ValueError, match="needs a positive volume"):
        WhittakerHenderson(lamb=1.0).smooth(np.arange(4), f, np.zeros(4))
    # Without any factor, there is nothing to smooth.
    nothing = WhittakerHenderson().smooth(np.arange(3), np.full(3, np.nan), np.ones(3))
    assert np.isnan(nothing).all()
