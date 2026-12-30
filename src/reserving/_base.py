"""Base class of the estimators that develop claims over development lags."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Literal, Self, overload

import numpy as np
import polars as pl
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import Tags
from sklearn.utils.validation import check_is_fitted

from reserving._keys import Keys, calendar_position, make_keys
from reserving._projection import STD_COLUMNS, Projection, check_complete
from reserving._utils import aggregate, check_bool, describe_rows, join, to_int
from reserving._validation import (
    as_float_series,
    cast_keys,
    check_cells,
    check_diagonals,
    check_key_columns,
    check_origin_length,
    machine_epsilon,
    zero_rounding_errors,
)


class BaseDevelopmentEstimator(RegressorMixin, BaseEstimator, ABC):
    """Base class of estimators that predict cells of a triangle.

    A row of `X` is one cell, identified by the key columns. The fitted
    estimator stores the training cells and predicts the cumulative value of
    any cell of an origin period it has seen:

    - the observed value for a training cell,
    - the projection from the latest observed cell for a later cell.

    This class implements the input validation, the storage of the training
    cells and all `predict` methods. Subclasses implement `fit` and `_project`.
    They either have the parameters `origin`, `dev`, `group_by` and
    `origin_length`, or they override `_keys` and `_origin_length`, as an
    estimator does that wraps another one.

    An estimator may predict only some of the origin periods of the training
    data, see `_predicted`. The methods that return one row per origin period
    or per cell then leave the others out, and the methods that sum over the
    origin periods raise. A `predict` method therefore takes the origin periods
    from `_predicted`, the future cells from `_projection`, and calls
    `_check_predicted` before it sums over origin periods.

    An estimator of a development pattern, which another estimator can wrap,
    also implements `_pattern` and, if `fit` warns about its own projection,
    `_fit_pattern`.

    Attributes that `fit` has to set, e.g. with `_store_cells`:

    - `cells_`: the training cells with the key columns and `value`, in
      Float64 or, for a decimal `y`, in the dtype of `y`,
    - `latest_`: the latest observed cell per origin period with the columns
      `latest_dev` and `latest`.
    """

    origin: str
    dev: str
    group_by: str | Sequence[str] | None
    origin_length: int

    def __sklearn_tags__(self) -> Tags:
        tags = super().__sklearn_tags__()
        # X is a polars frame with named key columns, not an array. This also
        # tells scikit-learn's estimator checks that they do not apply.
        tags.input_tags.two_d_array = False
        return tags

    # ------------------------------------------------------------------
    # To be implemented by subclasses
    # ------------------------------------------------------------------
    @abstractmethod
    def _project(self, *, return_std: bool) -> Projection:
        """Project the latest observed cells to the end of development."""

    # ------------------------------------------------------------------
    # May be overridden by subclasses
    # ------------------------------------------------------------------
    def _keys(self) -> Keys:
        """Names of the key columns."""
        return make_keys(self.origin, self.dev, self.group_by)

    def _origin_length(self) -> int:
        """Number of development periods per origin period."""
        return self.origin_length

    def _predicted(self) -> pl.DataFrame:
        """The rows of `latest_` of the origin periods that are predicted."""
        return self.latest_

    def _check_predicted(self, series: pl.DataFrame | None = None) -> None:
        """Raise if origin periods are needed that are not predicted.

        Parameters
        ----------
        series : polars.DataFrame or None
            Origin periods of the training data that are needed, with the
            group columns and the origin column. None means all.
        """

    def _check_complete(
        self,
        cells: pl.DataFrame,
        *,
        return_std: bool,
        requested: pl.DataFrame | None = None,
    ) -> None:
        """Raise if projected cells lack a value or a requested standard error.

        Parameters
        ----------
        cells : polars.DataFrame
            Cells of the `Projection` of `_project`.
        return_std : bool
            Whether the standard errors are needed as well.
        requested : polars.DataFrame or None
            Frame with the key columns of the cells that are needed. None
            means all cells.
        """
        check_complete(cells, self._keys(), return_std=return_std, requested=requested)

    def _pattern(self) -> pl.DataFrame:
        """The development pattern of the fitted estimator.

        Returns
        -------
        polars.DataFrame
            One row per group and development lag with the group columns, the
            lag column and the final factor `f`, as `project` takes them.
        """
        msg = (
            f"{type(self).__name__} has no development factors that another "
            "estimator can use. ChainLadder has them."
        )
        raise TypeError(msg)

    def _fit_pattern(
        self, X: pl.DataFrame, y: ArrayLike, sample_weight: ArrayLike | None
    ) -> Self:
        """Fit as `fit` does, without the warnings about the own projection.

        An estimator that wraps this one and projects in another way calls
        this method. What `fit` warns about the pattern is still warned.
        """
        return self.fit(X, y, sample_weight=sample_weight)

    def _projection(
        self, *, return_std: bool, requested: pl.DataFrame | None = None
    ) -> Projection:
        """The projection, checked for the cells that are needed.

        Parameters
        ----------
        return_std : bool
            Whether the standard errors are needed as well.
        requested : polars.DataFrame or None
            Frame with the key columns of the cells that are needed. None
            means all cells. A missing factor elsewhere, e.g. in another
            group, does not matter then.
        """
        projection = self._project(return_std=return_std)
        self._check_complete(
            projection.cells, return_std=return_std, requested=requested
        )
        return projection

    # ------------------------------------------------------------------
    # Helpers for fit
    # ------------------------------------------------------------------
    def _check_origin_length(self) -> None:
        check_origin_length(self.origin_length)

    def _check_input(
        self, X: pl.DataFrame, y: ArrayLike, sample_weight: ArrayLike | None
    ) -> pl.DataFrame:
        """Validate the training data and return it as a frame of cells.

        Returns
        -------
        polars.DataFrame
            The key columns, `value` (y) and `weight` (sample_weight or 1),
            sorted by the key columns. Values that are a rounding error of
            zero are set to zero.
        """
        keys = self._keys()
        check_key_columns(X, keys)
        if X.height == 0:
            msg = "X has no rows."
            raise ValueError(msg)
        check_cells(X, keys)
        check_diagonals(X, keys, origin_length=self._origin_length())
        value = as_float_series(y, name="y", length=X.height)
        if sample_weight is None:
            weight = pl.Series("weight", np.ones(X.height))
        else:
            weight = as_float_series(
                sample_weight, name="sample_weight", length=X.height
            )
            if (weight < 0).any():
                msg = "sample_weight must not be negative."
                raise ValueError(msg)
        cells = X.select(keys.cell).with_columns(value=value, weight=weight)
        cells = zero_rounding_errors(
            cells, keys, column="value", epsilon=machine_epsilon(y)
        )
        return cells.sort(keys.cell)

    def _store_cells(self, cells: pl.DataFrame, X: pl.DataFrame, y: ArrayLike) -> None:
        """Store the training cells and the latest cell of every origin period.

        The values are stored as the estimation uses them, in Float64. A
        decimal `y` is stored as it is given instead: it is exact, and so are
        the sums of its latest values.
        """
        keys = self._keys()
        self.cells_ = cells.select(*keys.cell, "value")
        if isinstance(y, pl.Series) and y.dtype.is_decimal():
            exact = X.select(keys.cell).with_columns(value=y)
            self.cells_ = join(self.cells_.drop("value"), exact, on=keys.cell)
        self.latest_ = (
            self.cells_.sort(keys.cell)
            .group_by(keys.series, maintain_order=True)
            .agg(latest_dev=pl.col(keys.dev).last(), latest=pl.col("value").last())
        )

    def _calendar(self) -> pl.Expr:
        """Calendar position of a cell, zero-based at the first lag."""
        keys = self._keys()
        first_dev = to_int(self.cells_[keys.dev].min())
        return calendar_position(keys, self._origin_length()) - first_dev

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    @overload
    def predict(
        self, X: pl.DataFrame, *, return_std: Literal[False] = False
    ) -> np.ndarray: ...

    @overload
    def predict(
        self, X: pl.DataFrame, *, return_std: Literal[True]
    ) -> tuple[np.ndarray, np.ndarray]: ...

    @overload
    def predict(
        self, X: pl.DataFrame, *, return_std: bool
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]: ...

    def predict(
        self, X: pl.DataFrame, *, return_std: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Predict the cumulative claims of cells.

        One value is returned for every row of `X`:

        - the observed value for a cell of the training data,
        - the projection from the latest observed cell for a later cell of an
          origin period of the training data.

        Parameters
        ----------
        X : polars.DataFrame
            Cells to predict, with the same key columns as in `fit`.
        return_std : bool, default=False
            Whether to return the standard error of the prediction as well. It
            is zero for cells of the training data, and NaN for an origin period
            whose latest observed value is not positive.

        Returns
        -------
        y_pred : ndarray of shape (n_rows,)
            Cumulative claims.
        y_std : ndarray of shape (n_rows,)
            Standard error of prediction. Only returned if `return_std` is True.

        Raises
        ------
        ValueError
            If a cell cannot be predicted: its origin period is not in the
            training data, or it lies before the first observed lag of its
            origin period, or beyond the end of development, or a development
            factor that it needs is missing. Cells that are not asked for do not
            matter.
        NotImplementedError
            If `return_std` is True and the estimator has no standard errors.
        """
        check_is_fitted(self)
        check_bool(return_std, "return_std")
        keys = self._keys()
        check_key_columns(X, keys)
        query = cast_keys(
            X,
            dict(self.cells_.select(keys.cell).schema),
            name="X",
            reference="the training data",
        )

        unknown = query.join(self.latest_, on=keys.series, how="anti")
        if unknown.height > 0:
            unknown = unknown.select(keys.series).unique().sort(keys.series)
            msg = (
                "X contains origin periods that are not in the training data. "
                "They cannot be predicted, because there is no observed cell to "
                f"start from:{describe_rows(unknown)}"
            )
            raise ValueError(msg)
        self._check_predicted(query.select(keys.series).unique())

        # Only the requested cells have to be predictable.
        projection = self._projection(return_std=return_std, requested=query).cells
        result = join(query, self.cells_, on=keys.cell)
        result = join(result, projection, on=keys.cell).with_columns(
            cumulative=pl.coalesce("value", "cumulative")
        )
        missing = result.filter(pl.col("cumulative").is_null())
        if missing.height > 0:
            missing = missing.select(keys.cell).unique().sort(keys.cell)
            msg = (
                "X contains cells that are neither in the training data nor "
                "between the latest observed cell and the end of development of "
                f"their origin period:{describe_rows(missing)}"
            )
            raise ValueError(msg)
        # Arrays of their own, which the caller may modify.
        y_pred = result["cumulative"].to_numpy(writable=True)
        if not return_std:
            return y_pred
        return y_pred, result["std"].fill_null(0.0).to_numpy(writable=True)

    def predict_development(self, *, return_std: bool = False) -> pl.DataFrame:
        """Predict every cell of every origin period up to the end of development.

        This completes the triangle: the result contains the observed cells and
        all future cells.

        Parameters
        ----------
        return_std : bool, default=False
            Whether to add the standard error of the cumulative claims and its
            two parts.

        Returns
        -------
        polars.DataFrame
            One row per cell of the origin periods that the estimator
            predicts, sorted by the key columns, with the columns

            - the key columns,
            - `calendar`: calendar position of the cell in development periods.
              All cells of one diagonal have the same position, and the first
              development lag of origin period 0 has position 0.
            - `observed`: whether the cell is in the training data,
            - `cumulative`: cumulative claims, observed or predicted,
            - `incremental`: change of `cumulative` since the previous lag. For
              the first lag of an origin period, it equals `cumulative`.
            - `std`: standard error of `cumulative`, zero for observed cells
              and NaN for an origin period whose latest observed value is not
              positive. Only if `return_std` is True.
            - `std_process`, `std_parameter`: the two parts of `std`, see
              `predict_ultimate`. Only if `return_std` is True.

        Raises
        ------
        ValueError
            If a development factor is missing that a future cell needs.
        NotImplementedError
            If `return_std` is True and the estimator has no standard errors.
        """
        check_is_fitted(self)
        check_bool(return_std, "return_std")
        keys = self._keys()
        projection = self._projection(return_std=return_std).cells
        observed = (
            self.cells_.join(self._predicted(), on=keys.series, how="semi")
            .select(*keys.cell, cumulative=pl.col("value").cast(pl.Float64))
            .with_columns(observed=pl.lit(value=True))
        )
        if return_std:
            observed = observed.with_columns(pl.lit(0.0).alias(c) for c in STD_COLUMNS)
        future = projection.with_columns(observed=pl.lit(value=False))
        previous = pl.col("cumulative").shift(1).over(keys.series)
        columns = [*keys.cell, "calendar", "observed", "cumulative", "incremental"]
        if return_std:
            columns.extend(STD_COLUMNS)
        return (
            pl.concat([observed, future.select(observed.columns)])
            .sort(keys.cell)
            .with_columns(
                calendar=self._calendar(),
                incremental=pl.col("cumulative") - previous.fill_null(0.0),
            )
            .select(columns)
        )

    def predict_ultimate(
        self, *, total: bool = False, return_std: bool = False
    ) -> pl.DataFrame:
        """Predict ultimate claims and reserves.

        The ultimate of an origin period is its cumulative value at the end of
        development, including a tail factor if there is one. The reserve is
        the ultimate minus the latest observed value.

        Parameters
        ----------
        total : bool, default=False
            If False, return one row per origin period. If True, return the
            total over all origin periods, as one row per group.
        return_std : bool, default=False
            Whether to add the standard error of prediction and its two parts.
            They are the same for the ultimate and for the reserve. The
            standard error of a total is not the sum of the standard errors of
            the origin periods, because they share the same estimated factors.

        Returns
        -------
        polars.DataFrame
            Sorted by the key columns, with the columns

            - the group columns and, unless `total`, the origin column,
            - `latest_dev`: latest observed development lag, unless `total`,
            - `latest`: latest observed cumulative claims, as in `latest_`,
            - `ultimate`: predicted ultimate claims,
            - `reserve`: `ultimate` minus `latest`,
            - `std`: standard error of prediction, only if `return_std` is True.
              It is NaN where the latest observed value of an origin period
              with future cells is not positive: the variance of the model
              says nothing about it. The total of a group leaves out the
              origin periods with a latest value of zero, and is NaN if a
              latest value is negative.
            - `std_process`: the part of `std` that is due to the random
              variation of the future claims around their expected value
              (process error). Only if `return_std` is True.
            - `std_parameter`: the part of `std` that is due to the estimation
              error of the development factors (parameter error). Only if
              `return_std` is True.

            The parts are independent, `std**2` equals
            `std_process**2 + std_parameter**2`. In a total, the squares of
            `std_process` of the origin periods add up. Those of
            `std_parameter` do not, because the origin periods share the
            estimated factors.

        Raises
        ------
        ValueError
            If a development factor is missing that a future cell needs. With
            `total`, also if the estimator does not predict all origin periods
            of a group, see
            [`BornhuetterFerguson`][reserving.BornhuetterFerguson].
        NotImplementedError
            If `return_std` is True and the estimator has no standard errors.
        """
        check_is_fitted(self)
        check_bool(total, "total")
        check_bool(return_std, "return_std")
        keys = self._keys()
        if total:
            self._check_predicted()
        projection = self._projection(return_std=return_std)
        last_cells = (
            projection.cells.sort(keys.cell)
            .group_by(keys.series, maintain_order=True)
            .agg(pl.all().exclude(keys.dev).last())
        )
        per_origin = (
            join(self._predicted(), last_cells, on=keys.series)
            .with_columns(ultimate=pl.coalesce("cumulative", "latest"))
            .with_columns(reserve=pl.col("ultimate") - pl.col("latest"))
            .sort(keys.series)
        )
        if not total:
            columns = [*keys.series, "latest_dev", "latest", "ultimate", "reserve"]
            if return_std:
                # An origin period without future cells has no row to join.
                per_origin = per_origin.with_columns(pl.col(STD_COLUMNS).fill_null(0.0))
                columns.extend(STD_COLUMNS)
            return per_origin.select(columns)

        totals = aggregate(
            per_origin,
            keys.groups,
            pl.col("latest").sum(),
            pl.col("ultimate").sum(),
            pl.col("reserve").sum(),
        )
        if return_std:
            assert projection.totals is not None
            totals = join(totals, projection.totals, on=keys.groups)
        return totals

    def predict_cashflow(self) -> pl.DataFrame:
        """Predict the future claims payments per calendar period.

        The cash flow of a calendar period is the sum of the predicted
        increments of all cells on that diagonal.

        Returns
        -------
        polars.DataFrame
            One row per group and future calendar period, sorted, with the
            columns

            - the group columns,
            - `calendar`: calendar position in development periods, as in
              `predict_development`,
            - `incremental`: predicted increment of the cumulative claims.

        Raises
        ------
        ValueError
            If a development factor is missing that a future cell needs, or if
            the estimator does not predict all origin periods of a group, see
            [`BornhuetterFerguson`][reserving.BornhuetterFerguson].

        Notes
        -----
        A tail factor is one development step. Its increment is therefore
        assigned to the calendar period after the last development lag,
        although in reality it is spread over a longer time.
        """
        check_is_fitted(self)
        keys = self._keys()
        self._check_predicted()
        future = self.predict_development().filter(~pl.col("observed"))
        by = [*keys.groups, "calendar"]
        return future.group_by(by).agg(pl.col("incremental").sum()).sort(by)
