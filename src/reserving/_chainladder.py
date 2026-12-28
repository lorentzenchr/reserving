"""The chain ladder method."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Self

import polars as pl
from numpy.typing import ArrayLike

from reserving._base import BaseDevelopmentEstimator
from reserving._factors import (
    build_links,
    check_exposure,
    check_finite,
    estimate_rates,
    restrict_to_last_diagonals,
    standardised_residuals,
)
from reserving._pattern import (
    append_tail,
    apply_overrides,
    apply_smoother,
    check_no_second_tail,
)
from reserving._projection import Projection, project
from reserving._smoothing import Smoother
from reserving._tail import Tail
from reserving._utils import describe_rows, is_integer, is_real


class ChainLadder(BaseDevelopmentEstimator):
    r"""Chain ladder with the standard errors of Mack.

    Chain ladder predicts the cumulative claims $C_{i,j}$ of origin period
    $i$ at development lag $j$ from the previous lag,

    $$
    E[C_{i,j} \mid C_{i,j-1}] = f_j \, C_{i,j-1}, \qquad
    \operatorname{Var}[C_{i,j} \mid C_{i,j-1}]
    = \frac{\sigma_j^2 \, C_{i,j-1}^{2-\alpha}}{w_{i,j}} .
    $$

    The development factors $f_j$ are estimated by weighted least squares
    from the link ratios $F_{i,j} = C_{i,j} / C_{i,j-1}$,

    $$
    \hat f_j = \frac{\sum_i w_{i,j} \, C_{i,j-1}^{\alpha} \, F_{i,j}}
    {\sum_i w_{i,j} \, C_{i,j-1}^{\alpha}} .
    $$

    Future cells are predicted by applying the factors recursively to the
    latest observed cell of every origin period. Standard errors of prediction
    follow Mack (1993, 1999).

    Note that the factor $f_j$ develops lag $j-1$ *to* lag
    $j$. Everything on a row of the data refers to the step into that
    cell.

    Parameters
    ----------
    origin : str, default="origin"
        Column of `X` with the origin period, e.g. the accident year, as
        integer.
    dev : str, default="dev"
        Column of `X` with the development lag as integer. The lags of an
        origin period must be consecutive. The first lag is taken from the
        data: it may be 1, as in the data sets of this package, 0 or any
        other integer.
    group_by : str, list of str or None, default=None
        Columns of `X` that identify independent triangles, e.g. the line of
        business. Every group gets its own factors.
    origin_length : int, default=1
        Number of development periods per origin period. It is 1 if both have
        the same length, and e.g. 4 for annual origin periods with quarterly
        development. It defines which cells are on the same diagonal and is
        used for `last_n` and for the calendar position in the predictions.
    alpha : float, default=1.0
        Variance exponent, see the formulas above.

        - 1: volume-weighted average of the link ratios, the classical chain
          ladder.
        - 0: simple average of the link ratios.
        - 2: ordinary least squares regression through the origin.
    last_n : int or None, default=None
        Number of latest diagonals used to estimate the factors, counted in
        development periods. None uses all. The latest diagonal is determined
        per group.
    smoother : smoother or None, default=None
        Smoother of the estimated factors, e.g.
        [`WhittakerHenderson`][reserving.WhittakerHenderson].
    factors : polars.DataFrame or None, default=None
        Factors that replace the estimated or smoothed ones, e.g. selected by
        judgement or estimated on other data. The frame needs the development
        lag column and the column `f`, and optionally the columns `sigma` and
        `se`, see the Notes. If the frame has group columns, the factors apply
        to these groups, otherwise to all. Rows of groups that are not in the
        training data are ignored. Lags beyond the last observed lag extend the
        development, they have to follow it without a gap. The attribute
        `factors_` of a fitted estimator has the required format.
    tail : float, Tail or None, default=None
        Tail factor for the development beyond the last lag, either as number
        or as [`Tail`][reserving.Tail], which can also carry its uncertainty.

    Attributes
    ----------
    factors_ : polars.DataFrame
        The development pattern with one row per group and development lag and
        the columns

        - the group columns and the lag column,
        - `n_links`: number of links with positive weight,
        - `volume`: $\sum_i w_{i,j} C_{i,j-1}^{\alpha}$,
        - `f_raw`: estimated factor,
        - `f_smooth`: smoothed factor, null if not smoothed,
        - `f`: final factor used for prediction,
        - `sigma`: estimate of $\sigma_j$,
        - `se`: standard error of the factor,
        - `source`: where `f` comes from, one of "estimated", "smoothed",
          "override", "tail".
    smoothing_ : polars.DataFrame or None
        What the smoother estimated, with one row per group: the group columns
        and e.g. the penalty `lamb` that
        [`WhittakerHenderson`][reserving.WhittakerHenderson] chose by REML, or
        `intercept` and `slope` of
        [`ExponentialDecay`][reserving.ExponentialDecay]. A value is null if
        no factor of the group was smoothed. None without smoother.
    links_ : polars.DataFrame
        One row per link, i.e. per training cell with a previous cell, with the
        key columns and

        - `previous`: cumulative value of the previous lag,
        - `link_ratio`: value divided by `previous`,
        - `weight`: weight of the link in the estimation, after `last_n`,
        - `residual`: standardised residual
          $(F_{i,j} - \hat f_j) \sqrt{w_{i,j} C_{i,j-1}^{\alpha}} /
          \hat\sigma_j$ with respect to the estimated factor `f_raw`.
    cells_ : polars.DataFrame
        The training cells with the key columns and `value`.
    latest_ : polars.DataFrame
        The latest observed cell of every origin period, with the columns
        `latest_dev` and `latest`.

    See Also
    --------
    WhittakerHenderson : Smoother of development factors.
    Tail : Tail factor with its uncertainty.
    DiagonalSplit : Cross-validation splitter for triangles.

    Notes
    -----
    Standard errors need $\sigma_j$ and the standard error of
    $\hat f_j$ for every lag. Where the data cannot provide them, the
    following holds:

    - For a lag with a single link, $\sigma_j$ is extrapolated from the two
      preceding lags by the rule of Mack (1993).
    - A smoothed factor keeps `sigma` and `se` of the estimated factor. This is
      an approximation.
    - For a factor given by `factors` and for the tail, they have to be
      supplied. Otherwise standard errors are refused for the cells that need
      this factor. The estimated `sigma` and `se` are not used, because they
      describe the estimated factor, not the one that replaces it. To change
      a factor and keep them, pass the `factors_` of a fit without `factors`
      with a changed column `f`.
    - `sigma` and `se` of another estimator, i.e. `factors=other.factors_`, are
      only meaningful if the other data has the same unit, e.g. the same
      currency, and the same `alpha`. The package cannot check this.

    The standard errors are those of Mack: the root of the mean squared error
    of prediction of the ultimate, over the whole remaining development. They
    are not the uncertainty of the result of the next year. Future cells have
    a weight of 1, so with a `sample_weight` other than 0 and 1 the standard
    errors depend on the scale of the weights, see `fit`.

    References
    ----------
    Mack, T. (1993). Distribution-free calculation of the standard error of chain
    ladder reserve estimates. ASTIN Bulletin 23(2), 213-225.

    Mack, T. (1999). The standard error of chain ladder reserve estimates:
    recursive calculation and inclusion of a tail factor. ASTIN Bulletin 29(2),
    361-366.

    Examples
    --------
    >>> import reserving as rs
    >>> from reserving.datasets import load_taylor_ashe
    >>> df = load_taylor_ashe()
    >>> X, y = df.select("origin", "dev"), df["claims"]
    >>> cl = rs.ChainLadder().fit(X, y)
    >>> cl.factors_.select("dev", "f", "sigma", "se").head(3)
    shape: (3, 4)
    ┌─────┬──────────┬────────────┬──────────┐
    │ dev ┆ f        ┆ sigma      ┆ se       │
    │ --- ┆ ---      ┆ ---        ┆ ---      │
    │ i64 ┆ f64      ┆ f64        ┆ f64      │
    ╞═════╪══════════╪════════════╪══════════╡
    │ 2   ┆ 3.490607 ┆ 400.350256 ┆ 0.219477 │
    │ 3   ┆ 1.747333 ┆ 194.259762 ┆ 0.060673 │
    │ 4   ┆ 1.457413 ┆ 204.854126 ┆ 0.052809 │
    └─────┴──────────┴────────────┴──────────┘

    The total reserve with its standard error, as in Mack (1993), and the parts
    of the standard error that are due to process and to parameter error:

    >>> cl.predict_ultimate(total=True, return_std=True)
    shape: (1, 6)
    ┌────────────┬──────────┬──────────┬──────────┬─────────────┬───────────────┐
    │ latest     ┆ ultimate ┆ reserve  ┆ std      ┆ std_process ┆ std_parameter │
    │ ---        ┆ ---      ┆ ---      ┆ ---      ┆ ---         ┆ ---           │
    │ f64        ┆ f64      ┆ f64      ┆ f64      ┆ f64         ┆ f64           │
    ╞════════════╪══════════╪══════════╪══════════╪═════════════╪═══════════════╡
    │ 3.435809e7 ┆ 5.3039e7 ┆ 1.8681e7 ┆ 2.4471e6 ┆ 1.8783e6    ┆ 1.5685e6      │
    └────────────┴──────────┴──────────┴──────────┴─────────────┴───────────────┘
    """

    def __init__(
        self,
        *,
        origin: str = "origin",
        dev: str = "dev",
        group_by: str | Sequence[str] | None = None,
        origin_length: int = 1,
        alpha: float = 1.0,
        last_n: int | None = None,
        smoother: Smoother | None = None,
        factors: pl.DataFrame | None = None,
        tail: float | Tail | None = None,
    ) -> None:
        self.origin = origin
        self.dev = dev
        self.group_by = group_by
        self.origin_length = origin_length
        self.alpha = alpha
        self.last_n = last_n
        self.smoother = smoother
        self.factors = factors
        self.tail = tail

    def fit(
        self, X: pl.DataFrame, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> Self:
        """Estimate the development factors.

        Parameters
        ----------
        X : polars.DataFrame
            Triangle in long format: one row per observed cell with the columns
            named by `origin`, `dev` and `group_by`. Other columns are ignored.
        y : array-like of shape (n_rows,)
            Cumulative claims of the cells.
        sample_weight : array-like of shape (n_rows,) or None, default=None
            Weight of the link that leads into the cell, i.e. of its link ratio.
            A weight of 0 excludes the link ratio from the estimation of the
            factor. The cell itself is still used as previous value of the next
            cell and as latest observed cell. The weight of the first cell of
            an origin period has no effect. None means a weight of 1.

            The weights are also the precision of the link ratios, see the
            variance formula of the class. Future cells are predicted with a
            weight of 1. Multiplying all weights by a constant therefore leaves
            the factors unchanged, but changes `sigma` and the standard errors
            of prediction.

        Returns
        -------
        self : ChainLadder
            The fitted estimator.

        Raises
        ------
        ValueError
            If `X` is not a valid triangle, see
            [`validate_triangle`][reserving.validate_triangle], or if a link
            with positive weight starts from a value that is not positive.

        Warns
        -----
        UserWarning
            If the latest observed value of an origin period with future cells
            is not positive. Its ultimate is then zero or negative, and its
            standard error is NaN. Also if the smoother replaces factors that
            it could not use, see
            [`ExponentialDecay`][reserving.ExponentialDecay].
        """
        keys = self._keys()
        alpha, tail = self._check_params()
        cells = self._check_input(X, y, sample_weight)
        if self.last_n is not None:
            cells = restrict_to_last_diagonals(
                cells, keys, last_n=self.last_n, origin_length=self.origin_length
            )

        # Chain ladder: the exposure of a link is the previous cumulative value.
        links = build_links(cells, keys).with_columns(
            exposure=pl.col("previous"),
            increment=pl.col("value") - pl.col("previous"),
        )
        check_exposure(links, keys, what="The previous cumulative value")
        rates = estimate_rates(links, keys, alpha=alpha)
        check_finite(rates, keys, alpha=alpha)

        factors = rates.select(
            *keys.lag,
            "n_links",
            "volume",
            f_raw=1.0 + pl.col("rate"),
            f_smooth=pl.lit(None, dtype=pl.Float64),
            f=1.0 + pl.col("rate"),
            sigma="sigma",
            se="se",
            source=pl.lit("estimated"),
        )
        smoothing = None
        if self.smoother is not None:
            factors, smoothing = apply_smoother(
                factors,
                self.smoother,
                keys,
                cells=cells,
                origin_length=self.origin_length,
            )
        if self.factors is not None:
            factors = apply_overrides(factors, self.factors, keys, cells)
        if tail is not None:
            if self.factors is not None:
                check_no_second_tail(self.factors)
            factors = append_tail(factors, tail, keys, cells)
        self._check_any_factor(factors, cells)

        self.factors_ = factors
        self.smoothing_ = smoothing
        self.links_ = links.select(
            *keys.cell,
            "previous",
            link_ratio=pl.col("value") / pl.col("previous"),
            weight="weight",
            residual=standardised_residuals(links, rates, keys, alpha=alpha),
        )
        self._store_cells(cells)
        self._warn_if_latest_is_not_positive()
        return self

    def _check_params(self) -> tuple[float, Tail | None]:
        """Validate the parameters and return alpha and the tail in normal form."""
        self._check_origin_length()
        if not is_real(self.alpha) or not math.isfinite(self.alpha):
            msg = f"alpha must be a finite number, got {self.alpha!r}."
            raise ValueError(msg)
        if self.last_n is not None and (not is_integer(self.last_n) or self.last_n < 1):
            msg = f"last_n must be a positive integer or None, got {self.last_n!r}."
            raise ValueError(msg)
        if self.smoother is not None and (
            isinstance(self.smoother, type)
            or not callable(getattr(self.smoother, "smooth", None))
        ):
            msg = (
                "smoother must be a smoother such as WhittakerHenderson() or "
                f"None, got {self.smoother!r}."
            )
            raise TypeError(msg)
        if self.factors is not None and not isinstance(self.factors, pl.DataFrame):
            msg = (
                "factors must be a polars.DataFrame or None, got "
                f"{type(self.factors).__name__}."
            )
            raise TypeError(msg)
        tail = self.tail
        if is_real(tail):
            tail = Tail(tail)  # type: ignore[arg-type]
        if tail is not None:
            if not isinstance(tail, Tail):
                msg = f"tail must be a number, a Tail or None, got {self.tail!r}."
                raise TypeError(msg)
            tail._check_params()
        return float(self.alpha), tail

    def _check_any_factor(self, factors: pl.DataFrame, cells: pl.DataFrame) -> None:
        """Raise if a group has no development factor at all.

        Without any factor, the end of development of a group is unknown and
        every prediction would silently equal the latest observed value.
        """
        keys = self._keys()
        with_factor = factors.filter(pl.col("f").is_not_null())
        if keys.groups:
            without = (
                cells.select(keys.groups)
                .unique()
                .join(with_factor, on=keys.groups, how="anti")
                .sort(keys.groups)
            )
            if without.height == 0:
                return
            where = f" for the following groups:{describe_rows(without)}"
        elif with_factor.height > 0:
            return
        else:
            where = "."
        msg = (
            "No development factor can be estimated, because there is no link "
            "with positive weight, i.e. no origin period with two consecutive "
            f"cells that are used{where}"
        )
        raise ValueError(msg)

    def _warn_if_latest_is_not_positive(self) -> None:
        """Warn about origin periods that are developed from zero or below.

        Chain ladder multiplies the latest observed value with the factors. A
        value of zero stays zero, and the variance of the model is not defined.
        """
        keys = self._keys()
        not_positive = self.latest_.filter(pl.col("latest") <= 0)
        if not_positive.height == 0:
            return
        future = self._project(return_std=False).cells.select(keys.series).unique()
        not_positive = not_positive.join(future, on=keys.series, how="semi")
        if not_positive.height == 0:
            return
        msg = (
            f"The latest observed value of {not_positive.height} origin period(s) "
            "is not positive. Chain ladder multiplies it with the development "
            "factors, so the ultimate of such an origin period is zero or "
            "negative, and its standard error is not defined (NaN):"
            f"{describe_rows(not_positive.sort(keys.series))}"
        )
        warnings.warn(msg, UserWarning, stacklevel=3)

    def _project(self, *, return_std: bool) -> Projection:
        keys = self._keys()
        return project(
            self.latest_,
            self.factors_.select(*keys.lag, "f", "sigma", "se"),
            keys,
            alpha=float(self.alpha),
            return_std=return_std,
        )
