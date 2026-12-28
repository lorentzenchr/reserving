"""Smoothers of development factors."""

from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from typing import Literal, Protocol

import numpy as np
from scipy.signal import whittaker_henderson
from sklearn.base import BaseEstimator

from reserving._utils import is_integer, is_real


class Smoother(Protocol):
    """What an estimator needs from a smoother of development factors."""

    def smooth(self, dev: np.ndarray, f: np.ndarray, volume: np.ndarray) -> np.ndarray:
        """Smoothed factors, see `BaseSmoother.smooth`."""
        ...


# With start_dev="auto", smoothing starts this many origin periods after the
# first development lag, see `BaseSmoother._first_lag_to_smooth`.
AUTO_START_PERIODS = 2


class BaseSmoother(BaseEstimator, ABC):
    """Base class of all smoothers of development factors.

    A smoother is a parameter object of an estimator such as `ChainLadder`. It
    holds no fitted state: what it estimates is returned by
    `smooth_with_details` and stored by the estimator. Subclasses implement
    `_smooth`, list the names of its details in `_details` and store the
    parameter `start_dev`.
    """

    start_dev: int | Literal["auto"] | None
    # Names of what `_smooth` estimates, e.g. a penalty or curve parameters.
    _details: tuple[str, ...] = ()
    # Whether the subclass accepts start_dev="auto".
    _auto_start = False

    def smooth(
        self,
        dev: np.ndarray,
        f: np.ndarray,
        volume: np.ndarray,
        *,
        first_dev: int | None = None,
        origin_length: int = 1,
    ) -> np.ndarray:
        """Smooth the development factors of one triangle.

        Parameters
        ----------
        dev : ndarray of shape (n_lags,)
            Development lags in increasing order.
        f : ndarray of shape (n_lags,)
            Estimated development factors. NaN marks a lag without factor.
        volume : ndarray of shape (n_lags,)
            Volume of every lag, i.e. the sum of weight * exposure^alpha over
            its links.
        first_dev : int or None, default=None
            First development lag of the triangle. Only used by
            ``start_dev="auto"``. None takes the lag before the first one of
            `dev`. An estimator passes the first lag of its training data.
        origin_length : int, default=1
            Number of development periods per origin period. Only used by
            ``start_dev="auto"``. An estimator passes its own parameter.

        Returns
        -------
        ndarray of shape (n_lags,)
            Smoothed factors. NaN where a factor is not smoothed, i.e. before
            `start_dev` and where `f` is NaN.
        """
        return self.smooth_with_details(
            dev, f, volume, first_dev=first_dev, origin_length=origin_length
        )[0]

    def smooth_with_details(
        self,
        dev: np.ndarray,
        f: np.ndarray,
        volume: np.ndarray,
        *,
        first_dev: int | None = None,
        origin_length: int = 1,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Smooth the development factors of one triangle and say how.

        Parameters
        ----------
        dev, f, volume : ndarray of shape (n_lags,)
            As for `smooth`.
        first_dev, origin_length : int
            As for `smooth`.

        Returns
        -------
        smoothed : ndarray of shape (n_lags,)
            As for `smooth`.
        details : dict
            What the smoother estimated for this triangle, e.g. the penalty
            chosen by REML. NaN if nothing was smoothed.
        """
        self._check_params()
        dev = np.asarray(dev)
        f = np.asarray(f, dtype=np.float64)
        volume = np.asarray(volume, dtype=np.float64)
        smoothed = np.full(f.shape, np.nan)
        selected = np.isfinite(f)
        start = self._first_lag_to_smooth(dev, first_dev, origin_length)
        if start is not None:
            selected &= dev >= start
        if not selected.any():
            return smoothed, dict.fromkeys(self._details, np.nan)
        # Smoothers need equidistant lags, so the whole range from the first to
        # the last selected lag is passed on, including lags without factor.
        first, last = np.flatnonzero(selected)[[0, -1]]
        part = slice(first, last + 1)
        if np.any(np.diff(dev[part]) != 1):
            msg = "Smoothing needs consecutive development lags."
            raise ValueError(msg)
        result, details = self._smooth(dev[part], f[part], volume[part])
        smoothed[part] = np.where(np.isfinite(f[part]), result, np.nan)
        return smoothed, details

    @abstractmethod
    def _smooth(
        self, dev: np.ndarray, f: np.ndarray, volume: np.ndarray
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Smooth the factors of a range of consecutive lags.

        `f` may contain NaN for lags without factor. The return value at these
        positions is ignored. The second return value has the keys `_details`.
        """

    def _first_lag_to_smooth(
        self, dev: np.ndarray, first_dev: int | None, origin_length: int
    ) -> int | None:
        """Resolve `start_dev`. None means that all lags are smoothed.

        ``"auto"`` leaves the factors of the first `AUTO_START_PERIODS` origin
        periods as estimated. With the first lag 1, these are the factors up to
        lag 2 for yearly origin periods with yearly lags (smoothing starts at
        lag 3), and up to lag 8 with quarterly lags (it starts at lag 9).
        """
        if not isinstance(self.start_dev, str):
            return self.start_dev
        if first_dev is None:
            if dev.size == 0:
                return None
            first_dev = int(dev[0]) - 1
        return int(first_dev) + AUTO_START_PERIODS * int(origin_length)

    def _check_params(self) -> None:
        if self.start_dev is None or is_integer(self.start_dev):
            return
        allowed = (
            "an integer, 'auto' or None" if self._auto_start else ("an integer or None")
        )
        msg = f"start_dev must be {allowed}, got {self.start_dev!r}."
        if self._auto_start and isinstance(self.start_dev, str):
            if self.start_dev == "auto":
                return
            raise ValueError(msg)
        raise TypeError(msg)


class WhittakerHenderson(BaseSmoother):
    r"""Whittaker-Henderson smoothing of development factors.

    Whittaker-Henderson smoothing is a non-parametric, penalised smoother. It
    trades off the fit to the estimated factors against the roughness of the
    smoothed factors and assumes no functional form. It therefore also handles
    patterns that are not monotone, e.g. factors that drop below 1 and rise
    again. This class wraps `scipy.signal.whittaker_henderson`.

    Smoothing gives a regular pattern of factors. It mainly improves what
    depends on single factors: the timing of the cash flow and the factors of
    late lags with few links. Ultimates gain little, because the product of
    many factors already averages their noise, see the Notes.

    Parameters
    ----------
    lamb : float or "reml", default=0.03
        Penalty strength. A larger value gives smoother factors, zero returns
        the estimated factors. A number is relative to a mean weight of 1, see
        the Notes.

        - The default is a cautious value: it smooths little. In simulations
          with yearly and with quarterly lags, the total ultimate was not
          worse than without smoothing. The suitable strength depends on the
          unit of the lags. Quarterly lags tolerate values up to about 1,
          yearly lags do not.
        - ``"reml"`` chooses the value per triangle by restricted maximum
          likelihood. This needs a long sequence of factors, about 20 or more
          that are smoothed. With few factors, it mostly chooses no smoothing
          or smooths real features of the pattern away. The chosen value is in
          the attribute `smoothing_` of the fitted estimator.
    order : int, default=2
        Order of the difference penalty. With 2, curvature is penalised and the
        factors approach a straight line as `lamb` grows.
    weights : {"volume", None}, default="volume"
        Weights of the factors in the fit.

        - ``"volume"``: the volume of every lag, i.e. the column `volume` of
          `factors_`. Factors that are estimated from more volume are followed
          more closely. The smoothed factors preserve the volume-weighted sum
          of the estimated factors. For ``alpha=1`` and weights of 0 and 1,
          this is the total of the one-step predictions of the training
          cells, which therefore still equals the total of their observed
          values. It does not hold per origin period or per lag.
        - ``None``: every lag has the same weight.
    start_dev : int, "auto" or None, default="auto"
        First development lag to smooth. Factors of earlier lags are left as
        estimated.

        - ``"auto"``: the first lag of the third origin period, i.e. the
          first development lag plus ``2 * origin_length``. If the lags start
          at 1, this is lag 3 for yearly origin periods with yearly lags, and
          lag 9 for yearly origin periods with quarterly lags.
          `origin_length` is the parameter of the estimator.
        - An integer: this lag.
        - None: all lags are smoothed.

    Notes
    -----
    **Where smoothing starts.** The first factors do not follow the pattern of
    the later ones. While an origin period is still running, its claims grow
    with the exposure, and the factors drop sharply after its end. A smoother
    cannot follow such a kink and distorts the factors around it. In
    simulations, smoothing all lags was clearly worse than no smoothing, and
    starting after two origin periods was not. An earlier start is an option
    for origin periods that are short compared to the development.

    **What to expect.** In the same simulations, smoothing reduced the mean
    squared error of the total ultimate by a few percent, more for noisy
    triangles and hardly at all for stable ones. The gain was much larger for
    the cash flow per development period and for the factors of late lags.
    A pattern that repeats within the origin period, e.g. more development in
    the last quarter of every year, is no noise. Smoothing removes it and is
    not suitable then.

    **Penalty.** The smoothed factors $x_j$ minimise

    $$
    \sum_j w_j (f_j - x_j)^2 + \lambda \sum_j (\Delta^p x_j)^2
    $$

    with the penalty strength $\lambda$ = `lamb`, the weights
    $w_j$ and the difference operator $\Delta^p$ of order
    $p$ = `order`.

    Only the ratio of $\lambda$ and the weights matters. The weights are
    therefore scaled to a mean of 1 before smoothing. This way, a value of
    `lamb` has the same effect for a small and for a large portfolio, and a
    similar meaning with and without volume weights. It also avoids numerical
    problems with volumes of many digits.

    Examples
    --------
    >>> import reserving as rs
    >>> from reserving.datasets import load_taylor_ashe
    >>> df = load_taylor_ashe()
    >>> cl = rs.ChainLadder(smoother=rs.WhittakerHenderson(lamb=1, start_dev=4))
    >>> cl = cl.fit(df.select("origin", "dev"), df["claims"])
    >>> cl.factors_.select("dev", "f_raw", "f_smooth", "source").tail(3)
    shape: (3, 4)
    ┌─────┬──────────┬──────────┬──────────┐
    │ dev ┆ f_raw    ┆ f_smooth ┆ source   │
    │ --- ┆ ---      ┆ ---      ┆ ---      │
    │ i64 ┆ f64      ┆ f64      ┆ str      │
    ╞═════╪══════════╪══════════╪══════════╡
    │ 8   ┆ 1.053874 ┆ 1.053755 ┆ smoothed │
    │ 9   ┆ 1.076555 ┆ 1.045335 ┆ smoothed │
    │ 10  ┆ 1.017725 ┆ 1.0326   ┆ smoothed │
    └─────┴──────────┴──────────┴──────────┘
    """

    def __init__(
        self,
        lamb: float | Literal["reml"] = 0.03,
        *,
        order: int = 2,
        weights: Literal["volume"] | None = "volume",
        start_dev: int | Literal["auto"] | None = "auto",
    ) -> None:
        self.lamb = lamb
        self.order = order
        self.weights = weights
        self.start_dev = start_dev

    def _check_params(self) -> None:
        super()._check_params()
        is_reml = isinstance(self.lamb, str) and self.lamb == "reml"
        is_number = is_real(self.lamb) and 0 <= float(self.lamb) < math.inf
        if not (is_reml or is_number):
            msg = (
                "lamb must be a non-negative finite number or 'reml', got "
                f"{self.lamb!r}."
            )
            raise ValueError(msg)
        if not is_integer(self.order) or self.order < 1:
            msg = f"order must be a positive integer, got {self.order!r}."
            raise ValueError(msg)
        if self.weights is not None and not (
            isinstance(self.weights, str) and self.weights == "volume"
        ):
            msg = f"weights must be 'volume' or None, got {self.weights!r}."
            raise ValueError(msg)

    _details = ("lamb",)
    _auto_start = True

    def _smooth(
        self, dev: np.ndarray, f: np.ndarray, volume: np.ndarray
    ) -> tuple[np.ndarray, dict[str, float]]:
        has_factor = np.isfinite(f)
        if has_factor.sum() <= self.order:
            msg = (
                f"Whittaker-Henderson smoothing of order {self.order} needs more "
                f"than {self.order} development factors, got {has_factor.sum()} "
                f"from development lag {int(dev[0])} on. The parameter start_dev "
                "decides where smoothing starts."
            )
            raise ValueError(msg)
        if isinstance(self.lamb, str) and not has_factor.all():
            lags = [int(lag) for lag in dev[~has_factor]]
            msg = (
                "lamb='reml' cannot be used if a development lag within the "
                f"smoothed range has no factor, here the lags {lags}: the "
                "choice of lamb by REML fails with a weight of zero. Give lamb "
                "as a number, or start smoothing after these lags with "
                "start_dev."
            )
            raise ValueError(msg)
        weights = volume if self.weights == "volume" else np.ones_like(f)
        # A weight of zero lets the smoother bridge a lag without factor.
        weights = np.where(has_factor & np.isfinite(weights), weights, 0.0)
        if not weights.sum() > 0:
            msg = "Whittaker-Henderson smoothing needs a positive volume."
            raise ValueError(msg)
        # Scale to a mean weight of 1, see the Notes of the class.
        weights = weights * (has_factor.sum() / weights.sum())
        signal = np.where(has_factor, f, 0.0)
        result = whittaker_henderson(
            signal, lamb=self.lamb, order=self.order, weights=weights
        )
        if not np.isfinite(result.x[has_factor]).all():
            msg = (
                "Whittaker-Henderson smoothing failed numerically and returned "
                f"values that are not finite, with lamb={result.lamb!r}."
            )
            raise ValueError(msg)
        return result.x, {"lamb": float(result.lamb)}


class ExponentialDecay(BaseSmoother):
    r"""Exponential decay curve for development factors.

    The curve assumes that the development factors approach 1 exponentially,

    $$
    f_j = 1 + \exp(a + b \cdot j) \quad \text{with} \quad b < 0,
    $$

    for the development lag $j$. The parameters are estimated by ordinary
    least squares of $\log(f_j - 1)$ on $j$. Only factors greater
    than 1 can be used for that.

    The curve can be used in two ways:

    - As `smoother`, it replaces the estimated factors by the curve. This
      includes factors that are not greater than 1, which then become greater
      than 1. A warning is issued in that case.
    - As `factor` of a [`Tail`][reserving.Tail], it extrapolates beyond the last
      development lag and gives a tail factor.

    Parameters
    ----------
    start_dev : int or None, default=None
        First development lag used for the fit, and first lag to smooth. The
        first factors often do not follow the decay of the later ones. None
        uses all lags.

    Examples
    --------
    >>> import reserving as rs
    >>> from reserving.datasets import load_taylor_ashe
    >>> df = load_taylor_ashe()
    >>> cl = rs.ChainLadder(tail=rs.Tail(rs.ExponentialDecay(start_dev=4)))
    >>> cl = cl.fit(df.select("origin", "dev"), df["claims"])
    >>> cl.factors_.select("dev", "f", "source").tail(2)
    shape: (2, 3)
    ┌─────┬──────────┬───────────┐
    │ dev ┆ f        ┆ source    │
    │ --- ┆ ---      ┆ ---       │
    │ i64 ┆ f64      ┆ str       │
    ╞═════╪══════════╪═══════════╡
    │ 10  ┆ 1.017725 ┆ estimated │
    │ 11  ┆ 1.047458 ┆ tail      │
    └─────┴──────────┴───────────┘
    """

    def __init__(self, *, start_dev: int | None = None) -> None:
        self.start_dev = start_dev

    def _fit(self, dev: np.ndarray, f: np.ndarray) -> tuple[float, float]:
        """Return intercept a and slope b of log(f - 1) = a + b * dev."""
        usable = np.isfinite(f) & (f > 1)
        if usable.sum() < 2:
            msg = (
                "The exponential decay curve needs at least 2 development factors "
                f"greater than 1, got {usable.sum()}."
            )
            raise ValueError(msg)
        slope, intercept = np.polyfit(dev[usable], np.log(f[usable] - 1.0), deg=1)
        return float(intercept), float(slope)

    _details = ("intercept", "slope")

    def _smooth(
        self, dev: np.ndarray, f: np.ndarray, volume: np.ndarray
    ) -> tuple[np.ndarray, dict[str, float]]:
        intercept, slope = self._fit(dev, f)
        not_above_one = np.isfinite(f) & (f <= 1)
        if not_above_one.any():
            lags = [int(lag) for lag in dev[not_above_one]]
            msg = (
                f"ExponentialDecay replaces {len(lags)} development factor(s) "
                "that are not greater than 1 by its curve, which is always "
                "greater than 1. These factors were not used to fit the curve. "
                f"Their development lags are {lags}. If the claims really "
                "decrease there, this smoother is not suitable."
            )
            warnings.warn(msg, UserWarning, stacklevel=2)
        curve = 1.0 + np.exp(intercept + slope * dev)
        return curve, {"intercept": intercept, "slope": slope}

    def tail_factor(self, dev: np.ndarray, f: np.ndarray) -> float:
        """Product of the extrapolated factors beyond the last development lag.

        Parameters
        ----------
        dev : ndarray of shape (n_lags,)
            Development lags in increasing order.
        f : ndarray of shape (n_lags,)
            Development factors. NaN marks a lag without factor.

        Returns
        -------
        float
            The tail factor.
        """
        self._check_params()
        dev = np.asarray(dev)
        f = np.asarray(f, dtype=np.float64)
        selected = np.isfinite(f)
        if self.start_dev is not None:
            selected &= dev >= self.start_dev
        intercept, slope = self._fit(dev[selected], f[selected])
        if not slope < 0:
            msg = (
                "The development factors do not decay towards 1 (estimated slope "
                f"{slope:.4g} >= 0), so the tail factor is not finite. Consider "
                "another start_dev."
            )
            raise ValueError(msg)
        # log(f_j - 1) decreases linearly, so the terms beyond this many lags are
        # below the floating point resolution of the product.
        first = int(dev[-1]) + 1
        negligible = np.log(np.finfo(np.float64).eps) - 5.0
        n_terms = int(np.ceil((negligible - (intercept + slope * first)) / slope))
        lags = first + np.arange(max(n_terms, 1))
        return float(np.exp(np.sum(np.log1p(np.exp(intercept + slope * lags)))))
