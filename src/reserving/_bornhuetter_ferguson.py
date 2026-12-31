"""The Bornhuetter-Ferguson method."""

from __future__ import annotations

from typing import Self

import polars as pl
from numpy.typing import ArrayLike
from sklearn.base import clone

from reserving._base import BaseDevelopmentEstimator, Start
from reserving._keys import Keys
from reserving._prior import (
    BasePrior,
    check_given_values,
    check_origin_values,
    exposure_per_origin,
)
from reserving._projection import Projection, project_direct, share_developed
from reserving._utils import aggregate, describe_rows, is_integer, join


class BornhuetterFerguson(BaseDevelopmentEstimator):
    r"""Bornhuetter-Ferguson with the development pattern of another estimator.

    The method of Bornhuetter and Ferguson (1972) takes the level of the
    ultimate claims of an origin period from a prior $\mu_i$, e.g. from
    pricing, and only the development pattern from the triangle. With the
    share $z_i$ of the ultimate that origin period $i$ has developed up to its
    latest observed value $C_{i,\text{latest}}$, the ultimate is

    $$
    \hat U_i = C_{i,\text{latest}} + (1 - z_i) \, \mu_i .
    $$

    The share developed follows from the development factors $f_j$ of the
    wrapped estimator, including smoothing, given factors and a tail,

    $$
    z_j = \prod_{k > j} \frac{1}{f_k} ,
    $$

    and a future cell is
    $\hat C_{i,j} = C_{i,\text{latest}} + (z_j - z_i) \, \mu_i$. Unlike
    chain ladder, the method adds to the latest observed value instead of
    multiplying it. An origin period with few or no claims so far is therefore
    no problem, and a single large claim is not multiplied.

    `fit` fits a copy of the wrapped estimator, which is available as
    `estimator_`. One fit therefore gives the chain ladder and the
    Bornhuetter-Ferguson prediction of the same development pattern.

    Parameters
    ----------
    estimator : estimator
        Estimator of the development pattern, e.g.
        [`ChainLadder`][reserving.ChainLadder]. It defines the key columns and
        everything about the development factors.
    prior : polars.DataFrame or prior
        Prior of the ultimate claims of the origin periods.

        - A frame gives it directly. It needs the origin column and the column
          `prior` with values that are not negative. If it has group columns, a
          value applies to these groups, otherwise to all. Rows of origin
          periods that are not in the training data are ignored, but have to
          be valid. The prior of a new origin period is given together with
          its cell, see the Notes.
        - [`LossRatio`][reserving.LossRatio] is an exposure column of `X`, e.g.
          the premium, times a given loss ratio.
        - [`CapeCod`][reserving.CapeCod] is an exposure column of `X` times a
          loss ratio that is estimated from the triangle.

        Only origin periods with a prior are predicted, see the Notes.
    n_iter : int, default=1
        Number of iterations. `fit` applies the method `n_iter` times, each
        time with the previous ultimate in place of the prior.

        - 1: Bornhuetter-Ferguson.
        - 2: the method of Benktander and Hovinen.

        More iterations approach chain ladder, see the Notes.

    Attributes
    ----------
    estimator_ : estimator
        The fitted copy of `estimator`, with `factors_` and its own
        predictions.
    prior_ : polars.DataFrame
        One row per origin period of the training data, sorted, with the
        columns

        - the group columns and the origin column,
        - `exposure`: exposure of the origin period, null if the prior is
          given as a frame,
        - `loss_ratio`: given or estimated loss ratio, null if the prior is
          given as a frame,
        - `prior`: prior of the ultimate claims, null if there is none,
        - `developed`: share $z_i$ of the ultimate that is developed at the
          latest observed lag. It is null if a later lag has no positive
          development factor.
    cells_ : polars.DataFrame
        The training cells with the key columns and `value`.
    latest_ : polars.DataFrame
        The latest observed cell of every origin period, with the columns
        `latest_dev` and `latest`.

    See Also
    --------
    ChainLadder : Estimator of the development pattern.
    LossRatio : Prior as an exposure times a given loss ratio.
    CapeCod : Prior with a loss ratio estimated from the triangle.

    Notes
    -----
    **Origin periods without a prior** are not predicted, and there is no
    fallback to chain ladder for them: `predict_ultimate()` and
    `predict_development()` return the origin periods with a prior, and
    `predict(X)` raises for a cell of another one. The total and the cash flow
    are sums over a triangle. `predict_ultimate(total=True)` and
    `predict_cashflow()` therefore raise if an origin period of a group lacks
    a prior, also one at the end of development, whose prior has no effect. A
    group without any prior is left out as a whole. The chain ladder
    prediction of all origin periods is `estimator_.predict_ultimate()`.

    **The prior is the ultimate of the whole origin period.** With annual
    origin periods and a valuation during the year, the development pattern
    leads to the ultimate of the full year, including the claims that have not
    occurred yet. The prior, or the exposure of
    [`LossRatio`][reserving.LossRatio] and [`CapeCod`][reserving.CapeCod], has
    to be the one of the full year as well, not the part earned so far.

    **Iterations.** The prediction is a weighted mean of the chain ladder
    ultimate and the prior,

    $$
    \hat U_i^{(n)} = \bigl(1 - (1 - z_i)^n\bigr) \, \hat U_i^{\text{CL}}
    + (1 - z_i)^n \, \mu_i
    $$

    for a positive latest value. The weight of chain ladder is $z_i$ for
    Bornhuetter-Ferguson and $1 - (1 - z_i)^2$ for Benktander-Hovinen, and it
    tends to 1 with more iterations if $0 < z_i < 2$.

    **Share developed.** It needs the factors of all lags after the latest
    observed lag of an origin period, up to the end of development, see
    [`ChainLadder`][reserving.ChainLadder]. It may exceed 1, e.g. for incurred
    claims with factors below 1, which gives a negative reserve.

    **Standard errors** are not available yet, `return_std=True` raises.

    **Another start.** With `as_of` or `latest`, the `predict` methods start
    from other cells than the latest ones. The factors, the priors and the
    loss ratio of [`CapeCod`][reserving.CapeCod] stay as fitted. The latest
    value and the share developed are those of the cells to start from, and
    the iterations are applied to them.

    The frame `latest` may bring what `fit` took from the prior, in one more
    column: `prior` if the prior is a frame, or the exposure column if it is
    a [`LossRatio`][reserving.LossRatio] or a [`CapeCod`][reserving.CapeCod].
    Where the column has a value, it takes the place of the prior or of the
    exposure of `fit`, also for an origin period of the training data. Null
    keeps what `fit` has determined. This is how an origin period that is not
    in the training data gets its prior, e.g. the new year in a valuation
    during the year. With an exposure, its prior is the exposure times the
    loss ratio of `fit`: the given number, the row of the frame, or the
    estimate of Cape Cod for this origin period. Without the column, or with
    null, a new origin period has no prior and is not predicted.

    **Backtesting** with [`DiagonalSplit`][reserving.DiagonalSplit] needs a
    prior for every origin period that is tested, so a prior for the latest
    origin periods only does not work. It also truncates the triangle: the
    development pattern then ends at an earlier lag, while a given prior
    still is the ultimate, so the share developed is overstated.
    [`CapeCod`][reserving.CapeCod] has neither problem, because its loss ratio
    is estimated for all origin periods and with the same pattern.

    References
    ----------
    Benktander, G. (1976). An approach to credibility in calculating IBNR for
    casualty excess reinsurance. The Actuarial Review, April 1976, 7.

    Bornhuetter, R. L., Ferguson, R. E. (1972). The actuary and IBNR.
    Proceedings of the Casualty Actuarial Society 59, 181-195.

    Mack, T. (2000). Credible claims reserves: the Benktander method. ASTIN
    Bulletin 30(2), 333-347.

    Wüthrich, M. V., Merz, M. (2008). Stochastic claims reserving methods in
    insurance. Wiley.

    Examples
    --------
    The priors of the two latest accident years of the example of Wüthrich
    and Merz (2008), which gives their Table 2.4 up to rounding:

    >>> import polars as pl
    >>> import reserving as rs
    >>> from reserving.datasets import load_wuthrich_merz
    >>> df = load_wuthrich_merz()
    >>> X, y = df.select("origin", "dev"), df["claims"]
    >>> prior = df.select("origin", "prior").unique().filter(pl.col("origin") >= 8)
    >>> bf = rs.BornhuetterFerguson(rs.ChainLadder(), prior=prior).fit(X, y)
    >>> whole = pl.col("ultimate", "reserve").round().cast(pl.Int64)
    >>> bf.predict_ultimate().select("origin", whole)
    shape: (2, 3)
    ┌────────┬──────────┬─────────┐
    │ origin ┆ ultimate ┆ reserve │
    │ ---    ┆ ---      ┆ ---     │
    │ i64    ┆ i64      ┆ i64     │
    ╞════════╪══════════╪═════════╡
    │ 8      ┆ 8967375  ┆ 1318646 │
    │ 9      ┆ 10443953 ┆ 4768385 │
    └────────┴──────────┴─────────┘

    The chain ladder prediction of the same development pattern:

    >>> bf.estimator_.predict_ultimate().select("origin", whole).tail(2)
    shape: (2, 3)
    ┌────────┬──────────┬─────────┐
    │ origin ┆ ultimate ┆ reserve │
    │ ---    ┆ ---      ┆ ---     │
    │ i64    ┆ i64      ┆ i64     │
    ╞════════╪══════════╪═════════╡
    │ 8      ┆ 8691971  ┆ 1043242 │
    │ 9      ┆ 9626383  ┆ 3950815 │
    └────────┴──────────┴─────────┘
    """

    def __init__(
        self,
        estimator: BaseDevelopmentEstimator,
        *,
        prior: pl.DataFrame | BasePrior,
        n_iter: int = 1,
    ) -> None:
        self.estimator = estimator
        self.prior = prior
        self.n_iter = n_iter

    def fit(
        self, X: pl.DataFrame, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        """Fit the wrapped estimator and determine the priors.

        Parameters
        ----------
        X : polars.DataFrame
            Triangle in long format, as for the wrapped estimator, with the
            exposure column if the prior names one.
        y : array-like of shape (n_rows,)
            Cumulative claims of the cells. A value that is unknown is given
            as null. An origin period then starts from its latest known value,
            see [`ChainLadder`][reserving.ChainLadder].
        sample_weight : array-like of shape (n_rows,) or None, default=None
            Passed on to the wrapped estimator. With the metadata routing of
            scikit-learn, request it on this estimator, i.e.
            `set_fit_request(sample_weight=True)`.

        Returns
        -------
        self : BornhuetterFerguson
            The fitted estimator.

        Raises
        ------
        ValueError
            If the wrapped estimator raises, if the prior or the exposure is
            not valid, or if no origin period of the training data has a
            prior.

        Warns
        -----
        UserWarning
            What the wrapped estimator warns about its development pattern.
            Its warning about origin periods with a latest value that is not
            positive is left out: this method adds to the latest value instead
            of multiplying it.
        """
        n_iter = self._check_params()
        # Without the warning about latest values that are not positive.
        estimator = clone(self.estimator)._fit_pattern(X, y, sample_weight)
        keys = estimator._keys()
        origins = self._with_share_developed(estimator, estimator.latest_)
        prior = None
        if isinstance(self.prior, pl.DataFrame):
            given = check_origin_values(self.prior, keys, origins, column="prior")
            origins = join(origins, given, on=keys.series).with_columns(
                exposure=pl.lit(None, dtype=pl.Float64),
                loss_ratio=pl.lit(None, dtype=pl.Float64),
            )
        else:
            # A prediction from given cells asks it for further loss ratios.
            prior = clone(self.prior)
            exposure = exposure_per_origin(X, prior.exposure, keys)
            origins = join(origins, exposure, on=keys.series)
            loss_ratio = prior._loss_ratio(origins, origins, keys)
            origins = join(origins, loss_ratio, on=keys.series).with_columns(
                prior=pl.col("exposure") * pl.col("loss_ratio")
            )
        if origins["prior"].null_count() == origins.height:
            msg = (
                "No origin period of the training data has a prior, so there is "
                "nothing to predict: the prior has no value for them, or they "
                "have no exposure or no loss ratio. The origin periods are, "
                f"e.g.:{describe_rows(origins.select(keys.series), limit=3)}"
            )
            raise ValueError(msg)

        self.estimator_ = estimator
        self.prior_ = origins.select(
            *keys.series, "exposure", "loss_ratio", "prior", "developed"
        )
        # The predict methods apply the prior and the iterations, because
        # they may start from other cells than the latest ones.
        self._prior_ = prior
        self._n_iter_ = n_iter
        self.cells_ = estimator.cells_
        self.latest_ = estimator.latest_
        return self

    @staticmethod
    def _with_share_developed(
        estimator: BaseDevelopmentEstimator, latest: pl.DataFrame
    ) -> pl.DataFrame:
        """Cells to start from with their share developed.

        Returns
        -------
        polars.DataFrame
            The rows of `latest`, sorted, with `latest` in Float64 and the
            columns `developed` and `_missing_dev` of `share_developed`.
        """
        keys = estimator._keys()
        latest = latest.sort(keys.series)
        shares = share_developed(
            latest, estimator._pattern(), keys, training_end=estimator._training_end()
        )
        return join(
            latest.with_columns(pl.col("latest").cast(pl.Float64)),
            shares,
            on=keys.series,
        )

    def _check_params(self) -> int:
        """Validate the parameters and return the number of iterations."""
        if not isinstance(self.estimator, BaseDevelopmentEstimator):
            msg = (
                "estimator must be an estimator of this package with "
                f"development factors, e.g. ChainLadder(), got {self.estimator!r}."
            )
            raise TypeError(msg)
        if isinstance(self.prior, BasePrior):
            self.prior._check_params()
        elif not isinstance(self.prior, pl.DataFrame):
            msg = (
                "prior must be a polars.DataFrame or a prior such as "
                f"LossRatio or CapeCod, got {self.prior!r}."
            )
            raise TypeError(msg)
        if not is_integer(self.n_iter) or self.n_iter < 1:
            msg = f"n_iter must be a positive integer, got {self.n_iter!r}."
            raise ValueError(msg)
        return int(self.n_iter)

    # ------------------------------------------------------------------
    # The key columns are those of the wrapped estimator.
    # ------------------------------------------------------------------
    def _wrapped(self) -> BaseDevelopmentEstimator:
        """The fitted estimator, or the given one before `fit`."""
        fitted: BaseDevelopmentEstimator | None = getattr(self, "estimator_", None)
        return self.estimator if fitted is None else fitted

    def _keys(self) -> Keys:
        return self._wrapped()._keys()

    def _origin_length(self) -> int:
        return self._wrapped()._origin_length()

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def _last_lags(self) -> pl.DataFrame:
        return self.estimator_._last_lags()

    def _given(self) -> tuple[str, str]:
        """The column of given cells with the prior or with the exposure.

        Returns
        -------
        tuple of str
            The name of the column in the argument `latest` and its name in
            `Start.latest`.
        """
        if self._prior_ is None:
            return "prior", "_prior"
        return self._prior_.exposure, "_exposure"

    def _latest_extra(self, latest: pl.DataFrame) -> pl.DataFrame | None:
        keys = self._keys()
        column, name = self._given()
        if column not in latest.columns or column in ("latest_dev", "latest"):
            # The exposure column of fit may have any name but that of a key.
            return None
        values = check_given_values(
            latest.select(*keys.series, column),
            column,
            positive=self._prior_ is not None,
        )
        return values.rename(name).to_frame()

    def _priors(self, start: Start) -> pl.DataFrame:
        """The prior of the origin periods of `start`.

        The priors of `fit`, unless given cells bring their own prior or
        exposure. The loss ratio is the one of `fit`. An origin period that
        got none there, e.g. a new one, gets it from the prior of `fit`,
        which estimates it from the training data.

        Returns
        -------
        polars.DataFrame
            The group columns, the origin column and `prior`, null if there
            is none, in the order of `start.latest`.
        """
        keys = self._keys()
        name = self._given()[1]
        fitted = self.prior_.select(*keys.series, "exposure", "loss_ratio", "prior")
        if name not in start.latest.columns:
            origins = join(start.latest.select(keys.series), fitted, on=keys.series)
            return origins.select(*keys.series, "prior")
        origins = join(start.latest.select(*keys.series, name), fitted, on=keys.series)
        if self._prior_ is None:
            return origins.select(*keys.series, prior=pl.coalesce(name, "prior"))
        origins = origins.with_columns(exposure=pl.coalesce(name, "exposure"))
        targets = origins.filter(
            pl.col("exposure").is_not_null() & pl.col("loss_ratio").is_null()
        )
        if targets.height > 0:
            training = join(
                self.latest_.select(
                    *keys.series, pl.col("latest").cast(pl.Float64)
                ).sort(keys.series),
                self.prior_.select(*keys.series, "exposure", "developed"),
                on=keys.series,
            )
            further = self._prior_._loss_ratio(
                targets.select(*keys.series, "exposure"), training, keys
            ).rename({"loss_ratio": "_loss_ratio"})
            origins = join(origins, further, on=keys.series).with_columns(
                loss_ratio=pl.coalesce("loss_ratio", "_loss_ratio")
            )
        return origins.select(
            *keys.series, prior=pl.col("exposure") * pl.col("loss_ratio")
        )

    def _origins(self, start: Start) -> pl.DataFrame:
        """What the projection needs per origin period of `start`.

        Returns
        -------
        polars.DataFrame
            The rows of `start.latest`, with `latest` in Float64, and

            - `_missing_dev`: the first lag without a usable factor after the
              cell to start from, see `share_developed`,
            - `_level`: the amount that is spread over the future lags. It is
              the prior, or the ultimate of the previous iteration. It is
              null without a prior or without a share developed.
        """
        keys = self._keys()
        origins = self._with_share_developed(self.estimator_, start.latest)
        origins = join(origins, self._priors(start), on=keys.series)
        # Every further iteration takes the previous ultimate as its level.
        # A null, i.e. no prior or no share developed, is NaN in the arrays.
        claims = origins["latest"].to_numpy()
        developed = origins["developed"].to_numpy()
        level = origins["prior"].to_numpy()
        for _ in range(self._n_iter_ - 1):
            level = claims + (1.0 - developed) * level
        return origins.select(
            *keys.series,
            "latest_dev",
            "latest",
            "_missing_dev",
            _level=pl.Series(level, dtype=pl.Float64).fill_nan(None),
        )

    def _with_prior(self, start: Start) -> pl.DataFrame:
        """The origin periods of `start` that have a prior."""
        keys = self._keys()
        priors = self._priors(start)
        return priors.filter(pl.col("prior").is_not_null()).select(keys.series)

    def _predicted(self, start: Start) -> pl.DataFrame:
        keys = self._keys()
        return start.latest.join(self._with_prior(start), on=keys.series, how="semi")

    def _check_predicted(
        self, start: Start, series: pl.DataFrame | None = None
    ) -> None:
        keys = self._keys()
        # Also an origin period that is not in the training data may have none.
        without = start.latest.select(keys.series).join(
            self._with_prior(start), on=keys.series, how="anti"
        )
        if series is not None:
            without = without.join(series, on=keys.series, how="semi")
            what = "X contains cells of origin periods without a prior"
        else:
            groups = self._predicted(start).select(keys.groups).unique()
            if keys.groups and groups.height > 0:
                # A group without any prior is left out as a whole, unless
                # nothing is left then.
                without = without.join(groups, on=keys.groups, how="semi")
            what = (
                "This prediction is a sum over all origin periods of a "
                "triangle, but the following have no prior"
            )
        if without.height == 0:
            return
        msg = (
            f"{what}:{describe_rows(without.sort(keys.series))}\n"
            "Bornhuetter-Ferguson only predicts the origin periods with a "
            "prior. predict_ultimate() and predict_development() return these. "
            "The chain ladder prediction of all origin periods is available "
            "from the attribute estimator_."
        )
        if not start.history:
            column = self._given()[0]
            msg += (
                " An origin period that is not in the training data gets its "
                f"prior from the column {column!r} of latest."
            )
        raise ValueError(msg)

    def _check_complete(
        self,
        cells: pl.DataFrame,
        start: Start,
        *,
        return_std: bool,
        requested: pl.DataFrame | None = None,
    ) -> None:
        keys = self._keys()
        missing = cells.filter(pl.col("cumulative").is_null())
        if requested is not None:
            missing = missing.join(requested, on=keys.cell, how="semi")
        if missing.height == 0:
            return
        affected = self._origins(start).join(missing, on=keys.series, how="semi")
        lags = aggregate(
            affected.filter(pl.col("_missing_dev").is_not_null()),
            keys.groups,
            pl.col("_missing_dev").min().alias(keys.dev),
        )
        if lags.height > 0 and lags[keys.dev].null_count() == 0:
            where = (
                "The following lag (and possibly later ones) has none:"
                f"{describe_rows(lags.sort(keys.lag))}"
            )
        else:
            # Factors far out of any range of development factors.
            where = (
                "Their product is not a positive finite number for:"
                f"{describe_rows(affected.select(keys.series))}"
            )
        msg = (
            "Bornhuetter-Ferguson needs a positive development factor for every "
            "lag after the latest observed lag of an origin period, up to the "
            "end of development: the share developed depends on all of them. "
            f"{where}\n"
            "Factors can be supplied with the parameter `factors` of the "
            "estimator."
        )
        raise ValueError(msg)

    def _project(self, start: Start, *, return_std: bool) -> Projection:
        if return_std:
            msg = (
                "Standard errors are not available for Bornhuetter-Ferguson "
                "yet. Use return_std=False."
            )
            raise NotImplementedError(msg)
        keys = self._keys()
        projection = project_direct(
            self._origins(start),
            self.estimator_._pattern(),
            keys,
            training_end=self._training_end(),
        )
        # An origin period without a prior has no level and is not predicted.
        cells = projection.cells.join(
            self._predicted(start), on=keys.series, how="semi"
        )
        return Projection(cells=cells, totals=None)
