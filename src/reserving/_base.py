"""Base class of the estimators that develop claims over development lags."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Self, overload

import numpy as np
import polars as pl
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import Tags
from sklearn.utils.validation import check_is_fitted

from reserving._keys import Keys, calendar_position, make_keys
from reserving._projection import (
    STD_COLUMNS,
    Projection,
    check_complete,
    last_observed_lag,
)
from reserving._utils import (
    aggregate,
    check_bool,
    describe_rows,
    is_integer,
    join,
    to_int,
)
from reserving._validation import (
    as_float_series,
    cast_keys,
    check_cells,
    check_diagonals,
    check_key_columns,
    check_origin_length,
    check_unknown,
    machine_epsilon,
    zero_rounding_errors,
)


@dataclass(frozen=True)
class Start:
    """The cells that a prediction starts from.

    By default these are the training cells. The `predict` methods can start
    from an earlier diagonal of the training data (`as_of`) or from given
    cells (`latest`) instead. Nothing is estimated again for it.

    Attributes
    ----------
    cells : polars.DataFrame
        The cells that count as observed, with the key columns and `value`.
    latest : polars.DataFrame
        The cell to start from per origin period, i.e. its last one in
        `cells` with a known value, with the group columns, the origin
        column, `latest_dev` and `latest`, sorted.
    where : str
        What `cells` are, for error messages.
    """

    cells: pl.DataFrame
    latest: pl.DataFrame
    where: str = "the training data"


class BaseDevelopmentEstimator(RegressorMixin, BaseEstimator, ABC):
    """Base class of estimators that predict cells of a triangle.

    A row of `X` is one cell, identified by the key columns. The fitted
    estimator stores the training cells and predicts the cumulative value of
    any cell of an origin period it has seen:

    - the observed value for a training cell,
    - the projection from the latest observed cell for a later cell.

    A null in `y` is a value that is unknown. The cell stays a cell of the
    triangle, but it is not observed: the latest observed cell of an origin
    period is its latest cell with a known value.

    This class implements the input validation, the storage of the training
    cells and all `predict` methods. Subclasses implement `fit` and `_project`.
    They either have the parameters `origin`, `dev`, `group_by` and
    `origin_length`, or they override `_keys` and `_origin_length`, as an
    estimator does that wraps another one.

    A prediction starts from the cells of a `Start`, by default the training
    cells, see `_start`. A `predict` method resolves it once and passes it on:
    it never reads `cells_` or `latest_` itself. The factors and everything
    else that `fit` has estimated stay as they are.

    An estimator may predict only some of the origin periods, see
    `_predicted`. The methods that return one row per origin period or per
    cell then leave the others out, and the methods that sum over the origin
    periods raise. A `predict` method therefore takes the origin periods from
    `_predicted`, the future cells from `_projection`, and calls
    `_check_predicted` before it sums over origin periods.

    An estimator of a development pattern, which another estimator can wrap,
    also implements `_pattern` and, if `fit` warns about its own projection,
    `_fit_pattern`.

    Attributes that `fit` has to set, e.g. with `_store_cells`:

    - `cells_`: the training cells with the key columns and `value`, in
      Float64 or, for a decimal `y`, in the dtype of `y`. A value that is
      unknown is null,
    - `latest_`: the latest cell with a known value per origin period, with
      the columns `latest_dev` and `latest`.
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
    def _project(self, start: Start, *, return_std: bool) -> Projection:
        """Project the cells `start.latest` to the end of development.

        The end of development is that of the training data, see
        `_observed_end`, whatever the cells to start from.
        """

    # ------------------------------------------------------------------
    # May be overridden by subclasses
    # ------------------------------------------------------------------
    def _keys(self) -> Keys:
        """Names of the key columns."""
        return make_keys(self.origin, self.dev, self.group_by)

    def _origin_length(self) -> int:
        """Number of development periods per origin period."""
        return self.origin_length

    def _predicted(self, start: Start) -> pl.DataFrame:
        """The rows of `start.latest` of the origin periods that are predicted."""
        return start.latest

    def _check_predicted(
        self, start: Start, series: pl.DataFrame | None = None
    ) -> None:
        """Raise if origin periods are needed that are not predicted.

        Parameters
        ----------
        start : Start
            The cells to start from.
        series : polars.DataFrame or None
            Origin periods of `start` that are needed, with the group columns
            and the origin column. None means all.
        """

    def _check_complete(
        self,
        cells: pl.DataFrame,
        start: Start,
        *,
        return_std: bool,
        requested: pl.DataFrame | None = None,
    ) -> None:
        """Raise if projected cells lack a value or a requested standard error.

        Parameters
        ----------
        cells : polars.DataFrame
            Cells of the `Projection` of `_project`.
        start : Start
            The cells that the projection has started from.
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
        self,
        start: Start,
        *,
        return_std: bool,
        requested: pl.DataFrame | None = None,
    ) -> Projection:
        """The projection, checked for the cells that are needed.

        Parameters
        ----------
        start : Start
            The cells to start from.
        return_std : bool
            Whether the standard errors are needed as well.
        requested : polars.DataFrame or None
            Frame with the key columns of the cells that are needed. None
            means all cells. A missing factor elsewhere, e.g. in another
            group, does not matter then.
        """
        projection = self._project(start, return_std=return_std)
        self._check_complete(
            projection.cells, start, return_std=return_std, requested=requested
        )
        return projection

    def _observed_end(self) -> pl.DataFrame:
        """Last lag of the training cells per group.

        Together with the factors it gives the end of development, which is
        the same for all cells to start from. A cell whose value is unknown
        counts as well, so the development does not end before it.
        """
        return last_observed_lag(self.cells_, self._keys())

    # ------------------------------------------------------------------
    # The cells to start from
    # ------------------------------------------------------------------
    def _start(
        self,
        as_of: int | None = None,
        latest: pl.DataFrame | None = None,
        *,
        return_std: bool = False,
    ) -> Start:
        """Resolve the arguments `as_of` and `latest` of the `predict` methods."""
        if as_of is None and latest is None:
            return Start(cells=self.cells_, latest=self.latest_)
        if as_of is not None and latest is not None:
            msg = (
                "as_of and latest are two ways to say where the prediction "
                "starts. Give one of them."
            )
            raise ValueError(msg)
        if latest is not None:
            return self._start_from_cells(latest)
        return self._start_as_of(as_of, return_std=return_std)

    def _start_as_of(self, as_of: object, *, return_std: bool) -> Start:
        """The training cells up to the calendar period `as_of`."""
        if not is_integer(as_of):
            msg = (
                "as_of must be an integer: a calendar period as in the column "
                f"'calendar' of predict_development, got {as_of!r}."
            )
            raise TypeError(msg)
        period = to_int(as_of)
        calendar = self.cells_.select(self._calendar()).to_series()
        # A cell whose value is unknown is no cell to start from.
        known = self.cells_["value"].is_not_null()
        first, last = to_int(calendar.filter(known).min()), to_int(calendar.max())
        if period < first:
            msg = (
                f"as_of={period} is before the first calendar period of the "
                f"training data, {first}, so there is no cell to start from. "
                f"The latest calendar period is {last}."
            )
            raise ValueError(msg)
        if period >= last:
            # All of the training data: the same as without as_of.
            return Start(cells=self.cells_, latest=self.latest_)
        if return_std:
            msg = (
                f"Standard errors are not available with as_of={period}: the "
                "development factors and their standard errors are estimated "
                "from all training cells, also from those after as_of that are "
                "predicted here. A standard error of prediction would be too "
                "small. Use return_std=False."
            )
            raise ValueError(msg)
        cells = self.cells_.filter(calendar <= period)
        return Start(
            cells=cells,
            latest=self._latest_cells(cells),
            where=f"the training data up to as_of={period}",
        )

    def _start_from_cells(self, latest: object) -> Start:
        """Given cells to start from, in the format of `latest_`."""
        keys = self._keys()
        if not isinstance(latest, pl.DataFrame):
            msg = f"latest must be a polars.DataFrame, got {type(latest).__name__}."
            raise TypeError(msg)
        required = [*keys.series, "latest_dev", "latest"]
        missing = [c for c in required if c not in latest.columns]
        if missing:
            msg = (
                f"latest is missing the columns {missing}. It needs {required}, "
                f"as the attribute latest_ has them. It has {latest.columns}."
            )
            raise ValueError(msg)
        if latest.height == 0:
            msg = "latest has no rows."
            raise ValueError(msg)
        schema = dict(self.cells_.select(keys.series).schema)
        schema["latest_dev"] = self.cells_.schema[keys.dev]
        cells = cast_keys(
            latest, schema, name="latest", reference="the training data"
        ).with_columns(latest["latest"])
        dtype = cells.schema["latest"]
        if not dtype.is_numeric():
            msg = f"The column 'latest' of latest must be numeric, got dtype {dtype}."
            raise TypeError(msg)
        if not dtype.is_decimal():
            # As for y in fit. A decimal is exact and stays as it is.
            cells = cells.with_columns(pl.col("latest").cast(pl.Float64))
        invalid = cells.filter(
            pl.any_horizontal(pl.all().is_null())
            | ~pl.col("latest").cast(pl.Float64).is_finite()
        )
        if invalid.height > 0:
            msg = (
                "latest must have finite values in 'latest' and no null in the "
                f"other columns. Invalid rows:{describe_rows(invalid)}"
            )
            raise ValueError(msg)
        duplicates = cells.filter(pl.struct(keys.series).is_duplicated())
        if duplicates.height > 0:
            msg = (
                "latest must have one row per origin period. It has several "
                f"for:{describe_rows(duplicates.select(keys.series).unique(maintain_order=True))}"
            )
            raise ValueError(msg)
        if keys.groups:
            known = self.latest_.select(keys.groups).unique()
            unknown = (
                cells.select(keys.groups)
                .unique()
                .join(known, on=keys.groups, how="anti")
            )
            if unknown.height > 0:
                msg = (
                    "latest contains groups that are not in the training data, "
                    "so there are no development factors for them:"
                    f"{describe_rows(unknown.sort(keys.groups))}"
                )
                raise ValueError(msg)
        cells = cells.sort(keys.series)
        return Start(
            cells=cells.select(
                *keys.series, pl.col("latest_dev").alias(keys.dev), value="latest"
            ),
            latest=cells,
            where="latest",
        )

    def _latest_cells(self, cells: pl.DataFrame) -> pl.DataFrame:
        """The last cell with a known value of every origin period in `cells`.

        An origin period without any known value has no row.
        """
        keys = self._keys()
        return (
            cells.filter(pl.col("value").is_not_null())
            .sort(keys.cell)
            .group_by(keys.series, maintain_order=True)
            .agg(latest_dev=pl.col(keys.dev).last(), latest=pl.col("value").last())
        )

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
            zero are set to zero. A value that is unknown is null.
        """
        keys = self._keys()
        check_key_columns(X, keys)
        if X.height == 0:
            msg = "X has no rows."
            raise ValueError(msg)
        check_cells(X, keys)
        check_diagonals(X, keys, origin_length=self._origin_length())
        value = as_float_series(y, name="y", length=X.height, allow_null=True)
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
        check_unknown(
            cells, keys, column="value", origin_length=self._origin_length(), name="y"
        )
        cells = zero_rounding_errors(
            cells, keys, column="value", epsilon=machine_epsilon(y)
        ).sort(keys.cell)
        self._warn_if_unknown(cells)
        return cells

    def _warn_if_unknown(self, cells: pl.DataFrame) -> None:
        """Warn about cells whose value is unknown, i.e. null.

        A null is often not an unknown value, but the result of a join or a
        pivot for a period in which nothing happened. Leaving out the links of
        such cells leaves out link ratios of 1 and biases the factors.
        """
        keys = self._keys()
        unknown = cells.filter(pl.col("value").is_null()).select(keys.cell)
        if unknown.height == 0:
            return
        msg = (
            "y contains null, i.e. cells whose value is unknown: "
            f"{unknown.height} cell(s). The links into and out of such a cell "
            "are not used. Null means neither zero nor no change: for a period "
            "without claims, give the cumulative value of the previous lag "
            f"instead:{describe_rows(unknown)}"
        )
        last_row = cells.group_by(keys.series).agg(_last=pl.col(keys.dev).max())
        earlier = (
            self._latest_cells(cells)
            .join(last_row, on=keys.series)
            .filter(pl.col("latest_dev") < pl.col("_last"))
            .select(*keys.series, "latest_dev")
            .sort(keys.series)
        )
        if earlier.height > 0:
            msg += (
                "\nThe latest value of the following origin periods is unknown. "
                "They are projected from their latest known value at "
                "'latest_dev', so their reserve includes the claims of the "
                f"periods since then:{describe_rows(earlier)}"
            )
        # Called by _check_input, which fit or _fit_pattern call.
        warnings.warn(msg, UserWarning, stacklevel=4)

    def _store_cells(self, cells: pl.DataFrame, X: pl.DataFrame, y: ArrayLike) -> None:
        """Store the training cells and the latest cell of every origin period.

        The values are stored as the estimation uses them, in Float64. A
        decimal `y` is stored as it is given instead: it is exact, and so are
        the sums of its latest values. The latest cell of an origin period is
        its latest cell with a known value.
        """
        keys = self._keys()
        self.cells_ = cells.select(*keys.cell, "value")
        if isinstance(y, pl.Series) and y.dtype.is_decimal():
            exact = X.select(keys.cell).with_columns(value=y)
            self.cells_ = join(self.cells_.drop("value"), exact, on=keys.cell)
        self.latest_ = self._latest_cells(self.cells_)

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
        self,
        X: pl.DataFrame,
        *,
        return_std: Literal[False] = False,
        as_of: int | None = None,
        latest: pl.DataFrame | None = None,
    ) -> np.ndarray: ...

    @overload
    def predict(
        self,
        X: pl.DataFrame,
        *,
        return_std: Literal[True],
        as_of: int | None = None,
        latest: pl.DataFrame | None = None,
    ) -> tuple[np.ndarray, np.ndarray]: ...

    @overload
    def predict(
        self,
        X: pl.DataFrame,
        *,
        return_std: bool,
        as_of: int | None = None,
        latest: pl.DataFrame | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]: ...

    def predict(
        self,
        X: pl.DataFrame,
        *,
        return_std: bool = False,
        as_of: int | None = None,
        latest: pl.DataFrame | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Predict the cumulative claims of cells.

        One value is returned for every row of `X`:

        - the observed value for a cell of the training data,
        - the projection from the latest observed cell for a later cell of an
          origin period of the training data.

        With `as_of` or `latest`, the cells to start from take the place of
        the training data.

        The latest observed cell of an origin period is its latest cell with
        a known value. A cell of the training data whose value is unknown,
        i.e. null in `y`, is predicted if it lies after that cell, and cannot
        be predicted if it lies before.

        Parameters
        ----------
        X : polars.DataFrame
            Cells to predict, with the same key columns as in `fit`.
        return_std : bool, default=False
            Whether to return the standard error of the prediction as well. It
            is zero for cells of the training data, and NaN for an origin period
            whose latest observed value is not positive.
        as_of : int or None, default=None
            Calendar period to start from instead of the latest one of the
            training data, in the unit of the column `calendar` of
            `predict_development`. An origin period then starts from its last
            training cell at or before `as_of`, and its later cells are
            predicted. Origin periods that begin later are left out. Nothing
            is estimated again: the factors are those of `fit`, which has
            used the cells after `as_of` as well, see Notes of
            `predict_ultimate`.
        latest : polars.DataFrame or None, default=None
            Cells to start from instead of the latest ones of the training
            data, in the format of the attribute `latest_`: one row per
            origin period with the group columns, the origin column,
            `latest_dev` and `latest`. Nothing is estimated again, see Notes
            of `predict_ultimate`. Not together with `as_of`.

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
            factor that it needs is missing, or its value is unknown and it
            lies before the latest observed cell of its origin period. Cells
            that are not asked for do not matter. Also if `return_std` is
            True together with `as_of`.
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
        start = self._start(as_of, latest, return_std=return_std)

        unknown = query.join(start.latest, on=keys.series, how="anti")
        if unknown.height > 0:
            unknown = unknown.select(keys.series).unique().sort(keys.series)
            msg = (
                f"X contains origin periods that are not in {start.where}. "
                "They cannot be predicted, because there is no observed cell to "
                f"start from:{describe_rows(unknown)}"
            )
            raise ValueError(msg)
        self._check_predicted(start, query.select(keys.series).unique())

        # Only the requested cells have to be predictable.
        projection = self._projection(
            start, return_std=return_std, requested=query
        ).cells
        result = join(query, start.cells, on=keys.cell)
        result = join(result, projection, on=keys.cell).with_columns(
            cumulative=pl.coalesce(pl.col("value").cast(pl.Float64), "cumulative")
        )
        missing = result.filter(pl.col("cumulative").is_null())
        if missing.height > 0:
            missing = missing.select(keys.cell).unique().sort(keys.cell)
            unknown = missing.join(start.cells, on=keys.cell, how="semi")
            if unknown.height > 0:
                msg = (
                    "X contains cells of the training data whose value is "
                    "unknown, i.e. null in y, and that lie before the latest "
                    "known value of their origin period. They are not "
                    f"predicted:{describe_rows(unknown)}"
                )
                raise ValueError(msg)
            msg = (
                f"X contains cells that are neither in {start.where} nor "
                "between the latest observed cell and the end of development of "
                f"their origin period:{describe_rows(missing)}"
            )
            raise ValueError(msg)
        # Arrays of their own, which the caller may modify.
        y_pred = result["cumulative"].to_numpy(writable=True)
        if not return_std:
            return y_pred
        return y_pred, result["std"].fill_null(0.0).to_numpy(writable=True)

    def score(
        self, X: pl.DataFrame, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> float:
        """Coefficient of determination $R^2$ of the predicted cumulative claims.

        This is the default score of a regressor of scikit-learn. Cells whose
        value in `y` is unknown, i.e. null, are left out. For other notions of
        prediction error, see [`make_scorer`][reserving.make_scorer].

        Parameters
        ----------
        X : polars.DataFrame
            Cells to predict, with the same key columns as in `fit`.
        y : array-like of shape (n_rows,)
            Actual cumulative claims of the cells.
        sample_weight : array-like of shape (n_rows,) or None, default=None
            Weights of the cells.

        Returns
        -------
        float
            $R^2$ of `predict(X)` with respect to `y`.
        """
        check_key_columns(X, self._keys())
        actual = as_float_series(y, name="y", length=X.height, allow_null=True)
        known = actual.is_not_null()
        if sample_weight is not None:
            weight = as_float_series(
                sample_weight, name="sample_weight", length=X.height
            )
            sample_weight = weight.filter(known).to_numpy()
        return super().score(
            X.filter(known), actual.filter(known).to_numpy(), sample_weight
        )

    def predict_development(
        self,
        *,
        return_std: bool = False,
        as_of: int | None = None,
        latest: pl.DataFrame | None = None,
    ) -> pl.DataFrame:
        """Predict every cell of every origin period up to the end of development.

        This completes the triangle: the result contains the observed cells and
        all future cells.

        Parameters
        ----------
        return_std : bool, default=False
            Whether to add the standard error of the cumulative claims and its
            two parts.
        as_of : int or None, default=None
            Calendar period to start from instead of the latest one of the
            training data, in the unit of the column `calendar` of
            `predict_development`. An origin period then starts from its last
            training cell at or before `as_of`, and its later cells are
            predicted. Origin periods that begin later are left out. Nothing
            is estimated again: the factors are those of `fit`, which has
            used the cells after `as_of` as well, see Notes of
            `predict_ultimate`.
        latest : polars.DataFrame or None, default=None
            Cells to start from instead of the latest ones of the training
            data, in the format of the attribute `latest_`: one row per
            origin period with the group columns, the origin column,
            `latest_dev` and `latest`. Nothing is estimated again, see Notes
            of `predict_ultimate`. Not together with `as_of`.

        Returns
        -------
        polars.DataFrame
            One row per cell of the origin periods that the estimator
            predicts, sorted by the key columns, with the columns

            - the key columns,
            - `calendar`: calendar position of the cell in development periods.
              All cells of one diagonal have the same position, and the first
              development lag of origin period 0 has position 0.
            - `observed`: whether the cell is in the training data with a
              known value. With `as_of`, whether it is such a cell up to
              `as_of`, and with `latest`, whether it is one of the given
              cells.
            - `cumulative`: cumulative claims, observed or predicted. It is
              null for a cell whose value is unknown and that lies before the
              latest observed cell of its origin period: such a cell is not
              predicted.
            - `incremental`: change of `cumulative` since the previous lag,
              null if one of the two is null. For the first lag of an origin
              period, it equals `cumulative`.
            - `std`: standard error of `cumulative`, zero for observed cells,
              null where `cumulative` is null, and NaN for an origin period
              whose latest observed value is not positive. Only if
              `return_std` is True.
            - `std_process`, `std_parameter`: the two parts of `std`, see
              `predict_ultimate`. Only if `return_std` is True.

        Raises
        ------
        ValueError
            If a development factor is missing that a future cell needs, or if
            `return_std` is True together with `as_of`.
        NotImplementedError
            If `return_std` is True and the estimator has no standard errors.
        """
        check_is_fitted(self)
        check_bool(return_std, "return_std")
        keys = self._keys()
        start = self._start(as_of, latest, return_std=return_std)
        projection = self._projection(start, return_std=return_std).cells
        # The cells up to the one to start from. A later cell of the training
        # data has an unknown value and is projected.
        starts = self._predicted(start).select(*keys.series, "latest_dev")
        observed = (
            start.cells.join(starts, on=keys.series)
            .filter(pl.col(keys.dev) <= pl.col("latest_dev"))
            .select(*keys.cell, cumulative=pl.col("value").cast(pl.Float64))
            .with_columns(observed=pl.col("cumulative").is_not_null())
        )
        if return_std:
            observed = observed.with_columns(
                pl.when("observed").then(0.0).alias(c) for c in STD_COLUMNS
            )
        future = projection.with_columns(observed=pl.lit(value=False))
        previous = pl.col("cumulative").shift(1).over(keys.series)
        is_first = pl.col(keys.dev).shift(1).over(keys.series).is_null()
        columns = [*keys.cell, "calendar", "observed", "cumulative", "incremental"]
        if return_std:
            columns.extend(STD_COLUMNS)
        return (
            pl.concat([observed, future.select(observed.columns)])
            .sort(keys.cell)
            .with_columns(
                calendar=self._calendar(),
                incremental=pl.when(is_first)
                .then("cumulative")
                .otherwise(pl.col("cumulative") - previous),
            )
            .select(columns)
        )

    def predict_ultimate(
        self,
        *,
        total: bool = False,
        return_std: bool = False,
        as_of: int | None = None,
        latest: pl.DataFrame | None = None,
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
        as_of : int or None, default=None
            Calendar period to start from instead of the latest one of the
            training data, in the unit of the column `calendar` of
            `predict_development`. An origin period then starts from its last
            training cell at or before `as_of`, and its later cells are
            predicted. Origin periods that begin later are left out. Nothing
            is estimated again: the factors are those of `fit`, which has
            used the cells after `as_of` as well, see Notes.
        latest : polars.DataFrame or None, default=None
            Cells to start from instead of the latest ones of the training
            data, in the format of the attribute `latest_`: one row per
            origin period with the group columns, the origin column,
            `latest_dev` and `latest`. Nothing is estimated again, see Notes.
            Not together with `as_of`.

        Returns
        -------
        polars.DataFrame
            Sorted by the key columns, with the columns

            - the group columns and, unless `total`, the origin column,
            - `latest_dev`: latest observed development lag, unless `total`,
            - `latest`: latest observed cumulative claims, as in `latest_`.
              With `as_of` or `latest`, these two are the cell to start from.
            - `ultimate`: predicted ultimate claims,
            - `reserve`: `ultimate` minus `latest`. If the value on the latest
              diagonal is unknown, i.e. null in `y`, `latest` is the latest
              known value, and the reserve includes the claims of the periods
              since then.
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
            [`BornhuetterFerguson`][reserving.BornhuetterFerguson]. Also if
            `return_std` is True together with `as_of`.
        NotImplementedError
            If `return_std` is True and the estimator has no standard errors.

        Notes
        -----
        **Another start.** By default, the prediction starts from the latest
        cells of the training data. `as_of` and `latest` only change these
        cells. Everything that `fit` has estimated stays as it is, and so does
        the end of development.

        - `as_of` starts from an earlier diagonal of the training data. This
          shows how the model of today describes what has been observed
          since. It is not a comparison of actual with expected claims: the
          factors already contain the cells that are predicted, so the
          deviations are too small. For that, fit on the earlier triangle,
          see [`DiagonalSplit`][reserving.DiagonalSplit]. For the same
          reason, standard errors are not available with `as_of`. A cell
          whose value is unknown, i.e. null in `y`, is no cell to start
          from: an origin period starts from its latest known value at or
          before `as_of`, and is left out if it has none.
        - `latest` starts from given cells, e.g. from a later diagonal than
          the one the factors were estimated on, or from other values. An
          origin period need not be in the training data, but its group has
          to be. An origin period beyond the end of development is fully
          developed: its ultimate is its given value. Standard errors are
          those of the model, given these cells.
        """
        check_is_fitted(self)
        check_bool(total, "total")
        check_bool(return_std, "return_std")
        keys = self._keys()
        start = self._start(as_of, latest, return_std=return_std)
        if total:
            self._check_predicted(start)
        projection = self._projection(start, return_std=return_std)
        last_cells = (
            projection.cells.sort(keys.cell)
            .group_by(keys.series, maintain_order=True)
            .agg(pl.all().exclude(keys.dev).last())
        )
        per_origin = (
            join(self._predicted(start), last_cells, on=keys.series)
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

    def predict_cashflow(
        self, *, as_of: int | None = None, latest: pl.DataFrame | None = None
    ) -> pl.DataFrame:
        """Predict the future claims payments per calendar period.

        The cash flow of a calendar period is the sum of the predicted
        increments of all cells on that diagonal. The cash flows add up to
        the reserve.

        Parameters
        ----------
        as_of : int or None, default=None
            Calendar period to start from instead of the latest one of the
            training data, in the unit of the column `calendar` of
            `predict_development`. An origin period then starts from its last
            training cell at or before `as_of`, and its later cells are
            predicted. Origin periods that begin later are left out. Nothing
            is estimated again: the factors are those of `fit`, which has
            used the cells after `as_of` as well, see Notes of
            `predict_ultimate`.
        latest : polars.DataFrame or None, default=None
            Cells to start from instead of the latest ones of the training
            data, in the format of the attribute `latest_`: one row per
            origin period with the group columns, the origin column,
            `latest_dev` and `latest`. Nothing is estimated again, see Notes
            of `predict_ultimate`. Not together with `as_of`.

        Returns
        -------
        polars.DataFrame
            One row per group and calendar period with predicted cells,
            sorted, with the columns

            - the group columns,
            - `calendar`: calendar position in development periods, as in
              `predict_development`. With `as_of`, the calendar periods after
              it, also those that have passed since.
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

        An origin period whose value on the latest diagonal is unknown, i.e.
        null in `y`, is projected from its latest known value. Its increments
        up to the latest diagonal are predicted as well. They belong to
        calendar periods of the past, where the result shows them.
        """
        check_is_fitted(self)
        keys = self._keys()
        self._check_predicted(self._start(as_of, latest))
        development = self.predict_development(as_of=as_of, latest=latest)
        # An unknown value before the latest observed cell is not predicted.
        future = development.filter(
            ~pl.col("observed") & pl.col("cumulative").is_not_null()
        )
        by = [*keys.groups, "calendar"]
        return future.group_by(by).agg(pl.col("incremental").sum()).sort(by)
