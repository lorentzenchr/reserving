"""Tools for model selection with scikit-learn."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Literal

import numpy as np
import polars as pl
from numpy.typing import ArrayLike
from sklearn.utils.metadata_routing import MetadataRequest

from reserving._keys import Keys, calendar_position, make_keys
from reserving._utils import (
    aggregate,
    check_bool,
    describe_rows,
    is_integer,
    join,
    over,
    to_int,
)
from reserving._validation import (
    as_float_series,
    cast_keys,
    check_cells,
    check_diagonals,
    check_key_columns,
    check_origin_length,
    drop_unusable_unknown,
    machine_epsilon,
    zero_rounding_errors,
)


class DiagonalSplit:
    """Cross-validation splitter for triangles: train on the past, test on the next diagonals.

    A triangle grows by one diagonal per period. This splitter mimics that: every
    split trains on all cells up to a certain diagonal and tests on the cells of
    the following `test_size` diagonals. The last split tests on the latest
    diagonals of the data. It is a time series split along the calendar time of
    a triangle and can be passed as `cv` to scikit-learn tools such as
    `sklearn.model_selection.GridSearchCV`.

    A test set only contains cells that a model fitted on the training set can
    predict:

    - The origin period has at least one cell in the training set.
    - Every development lag from the one after the latest training cell of the
      origin period up to the lag of the test cell is reached by at least one
      link of the training set of the same group, so that it has a development
      factor.
    - If `split` receives the values `y`, as it does from the tools of
      scikit-learn: the latest training value of the origin period is
      positive, and only links that start from a positive value count for a
      development factor.

    The next cell of the oldest origin period is therefore never tested, as no
    development factor can be estimated for it. A group without any link in a
    training set, e.g. a young line of business with a single diagonal at that
    time, is left out of this training and test set, because no model can be
    fitted to it.

    Parameters
    ----------
    n_splits : int, default=3
        Number of splits.
    test_size : int, default=1
        Number of diagonals in every test set, in development periods.
    origin : str, default="origin"
        Column of `X` with the origin period.
    dev : str, default="dev"
        Column of `X` with the development lag.
    group_by : str, list of str or None, default=None
        Columns of `X` that identify independent triangles.
    origin_length : int, default=1
        Number of development periods per origin period.
    diagonals : {"calendar", "group"} or None, default=None
        How the diagonals of several groups are aligned. This only matters if
        the groups end on different diagonals, i.e. at different valuation
        dates.

        - ``"calendar"``: every split cuts all groups at the same valuation
          date, counted back from the latest diagonal of all groups. A group
          that ends earlier has fewer or no cells in the latest test sets. This
          suits a portfolio that is valued as a whole.
        - ``"group"``: every split cuts each group relative to its own latest
          diagonal. All groups are tested in all splits, at different
          valuation dates. This suits independent triangles, and it is how
          `last_n` of the estimators counts diagonals.
        - None: the groups must end on the same diagonal. Otherwise, an error
          asks for one of the two choices.

    See Also
    --------
    make_scorer : Scorer for predictions of cells of a triangle.

    Notes
    -----
    The splits use truncated triangles, so the factors of late development lags
    rest on few links or cannot be tested at all. The score of a single small
    triangle is noisy. Cross-validation is most convincing across many groups.

    The test sets do not partition the data. Tools that require this, such as
    `sklearn.model_selection.cross_val_predict`, cannot be used.

    An origin period without claims so far, i.e. with a latest training value
    of zero, cannot be developed by a factor: every chain ladder model predicts
    zero for it. Such a prediction says nothing about the choice between these
    models, and a relative metric such as the Gamma deviance is not defined for
    it. Its cells are therefore not tested. Truncated triangles have such
    origin periods more often than the full one.

    A cell whose value is unknown, i.e. null in `y`, cannot be compared. It
    stays in the test set as a row without value, so that a scorer can tell
    that the increment of the next cell is unknown as well. The scorers of
    [`make_scorer`][reserving.make_scorer] and the method `score` of the
    estimators leave such cells out, the scorers of scikit-learn fail on them.
    In a training set, an unknown value can lie on the latest diagonal, where
    `fit` refuses it if the whole diagonal is unknown, as for an origin period
    without any known value. The training sets leave these rows out, they are
    rows without value of the test set instead. An origin period with an
    unknown latest value is developed from its latest known value, so its
    test cells are predicted over more lags than those of the other origin
    periods.

    The splitter does not see the `sample_weight` of `fit`. If weights of 0
    exclude all link ratios of a development lag in a training set, the test
    cells that need its factor cannot be predicted.

    `X` has to be a valid triangle, see
    [`validate_triangle`][reserving.validate_triangle]. Several triangles need
    `group_by`, like the estimator.

    Examples
    --------
    >>> import reserving as rs
    >>> from reserving.datasets import load_taylor_ashe
    >>> X = load_taylor_ashe().select("origin", "dev")
    >>> cv = rs.DiagonalSplit(n_splits=2)
    >>> for train, test in cv.split(X):
    ...     print(len(train), len(test))
    36 7
    45 8
    """

    def __init__(
        self,
        n_splits: int = 3,
        *,
        test_size: int = 1,
        origin: str = "origin",
        dev: str = "dev",
        group_by: str | Sequence[str] | None = None,
        origin_length: int = 1,
        diagonals: Literal["calendar", "group"] | None = None,
    ) -> None:
        self.n_splits = n_splits
        self.test_size = test_size
        self.origin = origin
        self.dev = dev
        self.group_by = group_by
        self.origin_length = origin_length
        self.diagonals = diagonals

    def __repr__(self) -> str:
        return (
            f"DiagonalSplit(n_splits={self.n_splits!r}, test_size={self.test_size!r}, "
            f"origin={self.origin!r}, dev={self.dev!r}, group_by={self.group_by!r}, "
            f"origin_length={self.origin_length!r}, diagonals={self.diagonals!r})"
        )

    def get_n_splits(
        self, X: object = None, y: object = None, groups: object = None
    ) -> int:
        """Return the number of splits.

        Parameters
        ----------
        X, y, groups : object
            Ignored, present for compatibility with scikit-learn.

        Returns
        -------
        int
            The number of splits.
        """
        return self.n_splits

    def split(
        self, X: pl.DataFrame, y: ArrayLike | None = None, groups: object = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Generate the row indices of the training and test sets.

        Parameters
        ----------
        X : polars.DataFrame
            Triangle in long format with one row per cell.
        y : array-like of shape (n_cells,) or None, default=None
            Cumulative values of the cells. If given, a test set leaves out
            the cells that cannot be developed from the values of the training
            set, and null stands for a value that is unknown, see the
            description of the class.
        groups : object
            Ignored, present for compatibility with scikit-learn. Independent
            triangles are identified by the parameter `group_by`.

        Yields
        ------
        train : ndarray
            Row indices of the training set.
        test : ndarray
            Row indices of the test set.
        """
        for name in ("n_splits", "test_size"):
            value = getattr(self, name)
            if not is_integer(value) or value < 1:
                msg = f"{name} must be a positive integer, got {value!r}."
                raise ValueError(msg)
        check_origin_length(self.origin_length)
        if self.diagonals not in (None, "calendar", "group"):
            msg = (
                "diagonals must be 'calendar', 'group' or None, got "
                f"{self.diagonals!r}."
            )
            raise ValueError(msg)
        keys = make_keys(self.origin, self.dev, self.group_by)
        check_key_columns(X, keys)
        if X.height == 0:
            msg = "X has no rows."
            raise ValueError(msg)
        # The same rules as in `fit` of the estimators. In particular, several
        # triangles without `group_by` show up as duplicate cells.
        hint = (
            "\nIf X holds several triangles, DiagonalSplit needs the columns that "
            "identify them as group_by, like the estimator."
        )
        check_cells(X, keys, duplicate_hint=hint)
        check_diagonals(X, keys, origin_length=self.origin_length)
        cells = (
            X.select(keys.cell)
            .with_row_index("_row")
            .with_columns(_position=calendar_position(keys, self.origin_length))
        )
        cells = self._align(cells, keys)
        # Without values, every cell counts as positive.
        epsilon = 0.0
        if y is None:
            cells = cells.with_columns(_value=pl.lit(1.0))
        else:
            value = as_float_series(y, name="y", length=X.height, allow_null=True)
            cells = cells.with_columns(_value=value)
            epsilon = machine_epsilon(y)
        latest = to_int(cells["_position"].max())
        for split in range(self.n_splits, 0, -1):
            cut = latest - split * self.test_size
            # As `fit` sees it: zero is judged by the values of the training set.
            train = zero_rounding_errors(
                cells.filter(pl.col("_position") <= cut),
                keys,
                column="_value",
                epsilon=epsilon,
            )
            # Also as `fit` sees it: the triangle ends at its latest diagonal
            # with a known value, and every origin period has a known value.
            within = train
            train = drop_unusable_unknown(
                train, keys, column="_value", position=pl.col("_position")
            ).sort(keys.cell)
            # A cell whose value is unknown cannot be compared. It stays in the
            # test set as a row without value, as do the rows that the training
            # set leaves out: a scorer needs them to tell that the increment of
            # the next cell is unknown as well.
            in_test = (pl.col("_position") > cut) & (
                pl.col("_position") <= cut + self.test_size
            )
            unknown = pl.concat(
                [
                    cells.filter(in_test & pl.col("_value").is_null()),
                    within.join(train, on="_row", how="anti"),
                ]
            )
            test = cells.filter(in_test & pl.col("_value").is_not_null())
            if test.height == 0 and cells.filter(in_test).height > 0:
                msg = (
                    f"Split {self.n_splits - split + 1} of {self.n_splits} has an "
                    "empty test set, because the values of all its cells are "
                    "unknown, i.e. null in y. Choose n_splits and test_size such "
                    "that every test set has a diagonal with known values."
                )
                raise ValueError(msg)
            # Lags that are the target of a link of the training set that
            # starts from a positive value, i.e. that get a development factor.
            # A link needs both of its values.
            # `_run` numbers the runs of consecutive lags: a cell can be
            # predicted if all lags from the one after the latest training cell
            # of its origin period up to its own lag have a factor, i.e. if
            # both are in the same run.
            previous = over(pl.col("_value").shift(1), keys.series)
            reached = (
                train.filter((previous > 0) & pl.col("_value").is_not_null())
                .select(*keys.groups, pl.col(keys.dev).cast(pl.Int64))
                .unique()
                .sort(keys.lag)
                .with_columns(
                    _run=pl.col(keys.dev) - over(pl.int_range(pl.len()), keys.groups)
                )
            )
            # A group without any factor cannot be fitted. It is left out.
            if keys.groups:
                train = train.join(reached, on=keys.groups, how="semi")
            # An origin period is developed from its latest known value. At
            # zero or below, it cannot be developed by a factor.
            starts = (
                train.filter(pl.col("_value").is_not_null())
                .group_by(keys.series)
                .agg(
                    _next=pl.col(keys.dev).cast(pl.Int64).max() + 1,
                    _latest=pl.col("_value").last(),
                )
                .filter(pl.col("_latest") > 0)
            )
            test = (
                test.join(starts, on=keys.series, how="inner")
                .with_columns(_dev=pl.col(keys.dev).cast(pl.Int64))
                .join(
                    reached.rename({keys.dev: "_dev"}),
                    on=[*keys.groups, "_dev"],
                    how="inner",
                )
                .join(
                    reached.rename({keys.dev: "_next", "_run": "_next_run"}),
                    on=[*keys.groups, "_next"],
                    how="inner",
                )
                .filter(pl.col("_run") == pl.col("_next_run"))
                .sort("_row")
            )
            if train.height == 0 or test.height == 0:
                msg = (
                    f"Split {self.n_splits - split + 1} of {self.n_splits} has an "
                    "empty training or test set. The data has too few diagonals "
                    f"for n_splits={self.n_splits} and test_size={self.test_size}."
                )
                raise ValueError(msg)
            test_rows = pl.concat([test["_row"], unknown["_row"]]).sort()
            yield (
                train["_row"].to_numpy().astype(np.intp),
                test_rows.to_numpy().astype(np.intp),
            )

    def _align(self, cells: pl.DataFrame, keys: Keys) -> pl.DataFrame:
        """Align the calendar positions of the groups according to `diagonals`."""
        if not keys.groups:
            return cells
        end = over(pl.col("_position").max(), keys.groups)
        if self.diagonals == "group":
            return cells.with_columns(_position=pl.col("_position") - end)
        if self.diagonals == "calendar":
            return cells
        earlier = (
            cells.group_by(keys.groups)
            .agg(_end=pl.col("_position").max())
            .with_columns(_earlier=pl.col("_end").max() - pl.col("_end"))
            .filter(pl.col("_earlier") > 0)
            .sort(
                "_earlier", *keys.groups, descending=[True, *[False] * len(keys.groups)]
            )
        )
        if earlier.height == 0:
            return cells
        rows = [
            f"{ {name: row[name] for name in keys.groups} }: {row['_earlier']}"
            for row in earlier.head(5).iter_rows(named=True)
        ]
        if earlier.height > 5:
            rows.append(f"... and {earlier.height - 5} more")
        msg = (
            "The groups of X end on different diagonals, i.e. at different "
            "valuation dates. The following groups end earlier than the latest "
            "one, by this number of development periods:\n  "
            + "\n  ".join(rows)
            + "\nChoose how the splits are aligned with the parameter diagonals:\n"
            "  - diagonals='calendar' cuts all groups at the same valuation "
            "dates. A group that ends earlier has fewer or no cells in the "
            "latest test sets.\n"
            "  - diagonals='group' cuts each group relative to its own latest "
            "diagonal."
        )
        raise ValueError(msg)


class _TriangleScorer:
    """Callable with the signature of a scikit-learn scorer, see `make_scorer`."""

    def __init__(
        self,
        metric: Callable[..., float],
        *,
        cells: str,
        scale: str,
        by: list[str] | None,
        weighted: bool,
        greater_is_better: bool,
        origin: str | None,
        dev: str | None,
        group_by: str | Sequence[str] | None,
        kwargs: dict[str, Any],
    ) -> None:
        self.metric = metric
        self.cells = cells
        self.scale = scale
        self.by = by
        self.weighted = weighted
        self.greater_is_better = greater_is_better
        self.origin = origin
        self.dev = dev
        self.group_by = group_by
        self.kwargs = kwargs

    def __repr__(self) -> str:
        name = getattr(self.metric, "__name__", repr(self.metric))
        return (
            f"make_scorer({name}, cells={self.cells!r}, scale={self.scale!r}, "
            f"by={self.by!r}, weighted={self.weighted!r}, "
            f"greater_is_better={self.greater_is_better!r})"
        )

    def get_metadata_routing(self) -> MetadataRequest:
        """Tell scikit-learn whether the scorer wants `sample_weight`.

        Only used with metadata routing of scikit-learn. The request follows
        from `weighted`, so there is no need for a `set_score_request`.
        """
        request = MetadataRequest(owner=type(self).__name__)
        request.score.add_request(param="sample_weight", alias=self.weighted)
        return request

    def _resolve_keys(self, estimator: Any) -> Keys:
        """Key columns of the estimator, checked against those of the scorer."""
        fitted = _key_parameters(estimator)
        if fitted is None:
            return make_keys(self.origin or "origin", self.dev or "dev", self.group_by)
        keys = make_keys(**fitted)
        for name, expected in (("origin", keys.origin), ("dev", keys.dev)):
            given = getattr(self, name)
            if given is not None and given != expected:
                self._raise_mismatch(name, given, fitted[name])
        if self.group_by is not None:
            given = make_keys(keys.origin, keys.dev, self.group_by).group_by
            if given != keys.group_by:
                self._raise_mismatch("group_by", self.group_by, fitted["group_by"])
        return keys

    @staticmethod
    def _raise_mismatch(name: str, given: object, expected: object) -> None:
        msg = (
            f"The scorer was made with {name}={given!r}, but the estimator has "
            f"{name}={expected!r}. The scorer takes the key columns from the "
            "estimator, so this argument of make_scorer can be left out."
        )
        raise ValueError(msg)

    def __call__(
        self,
        estimator: Any,
        X: pl.DataFrame,
        y: ArrayLike,
        sample_weight: ArrayLike | None = None,
    ) -> float:
        keys = self._resolve_keys(estimator)
        check_key_columns(X, keys)
        by = None if self.by is None else list(self.by)
        missing = [c for c in by or [] if c not in X.columns]
        if missing:
            msg = f"X is missing the columns {missing} named in by."
            raise ValueError(msg)
        extra = [c for c in by or [] if c not in keys.cell]
        frame = X.select(*keys.cell, *extra).with_columns(
            _actual=as_float_series(y, name="y", length=X.height, allow_null=True)
        )
        if self.weighted:
            frame = frame.with_columns(_weight=self._check_weight(sample_weight, X))
        # A cell whose actual value is unknown (null) cannot be compared.
        is_known = pl.col("_actual").is_not_null()
        if self.scale == "cumulative":
            known = frame.get_column("_actual").is_not_null()
            frame = frame.filter(known).with_columns(
                _predicted=pl.Series(
                    estimator.predict(X.filter(known)), dtype=pl.Float64
                )
            )
        else:
            frame = _with_increments(frame, X, estimator, keys).filter(is_known)
        if frame.height == 0:
            msg = (
                "No cell of X has a known actual value in y, there is nothing to score."
            )
            raise ValueError(msg)
        if self.cells == "latest":
            frame = frame.filter(
                pl.col(keys.dev) == over(pl.col(keys.dev).max(), keys.series)
            )
        if by is not None:
            frame = aggregate(
                frame, by, pl.col("_actual").sum(), pl.col("_predicted").sum()
            )
        kwargs = dict(self.kwargs)
        if self.weighted:
            if frame["_weight"].sum() <= 0:
                msg = (
                    "The compared cells have a total sample_weight of 0, there "
                    "is nothing left to score."
                )
                raise ValueError(msg)
            kwargs["sample_weight"] = frame["_weight"].to_numpy()
        score = self.metric(
            frame["_actual"].to_numpy(), frame["_predicted"].to_numpy(), **kwargs
        )
        return float(score) if self.greater_is_better else -float(score)

    @staticmethod
    def _check_weight(sample_weight: ArrayLike | None, X: pl.DataFrame) -> pl.Series:
        if sample_weight is None:
            msg = (
                "The scorer was made with weighted=True, but it received no "
                "sample_weight. GridSearchCV passes it on from its fit method, "
                "i.e. fit(X, y, sample_weight=...). cross_val_score and "
                "cross_validate only do so with the metadata routing of "
                "scikit-learn, i.e. "
                "sklearn.set_config(enable_metadata_routing=True) and "
                "params={'sample_weight': ...}."
            )
            raise ValueError(msg)
        weight = as_float_series(sample_weight, name="sample_weight", length=X.height)
        if (weight < 0).any():
            msg = "sample_weight must not be negative."
            raise ValueError(msg)
        return weight


def _key_parameters(estimator: Any) -> dict[str, Any] | None:
    """Parameters `origin`, `dev` and `group_by` of an estimator of this package.

    The estimator may be wrapped by a Pipeline, a TransformedTargetRegressor or
    a parameter search of scikit-learn, and it may itself wrap the estimator
    with these parameters, as BornhuetterFerguson does. Returns None for any
    other estimator.
    """
    names = ("origin", "dev", "group_by")
    while True:
        if all(hasattr(estimator, name) for name in names):
            return {name: getattr(estimator, name) for name in names}
        for attribute in ("regressor_", "best_estimator_", "estimator_"):
            if hasattr(estimator, attribute):
                estimator = getattr(estimator, attribute)
                break
        else:
            steps = getattr(estimator, "steps", None)
            if not steps:
                return None
            estimator = steps[-1][1]


def _accepts_sample_weight(metric: Callable) -> bool:
    """Whether `metric` can be called with the argument `sample_weight`."""
    try:
        parameters = inspect.signature(metric).parameters.values()
    except (TypeError, ValueError):  # no signature available, e.g. some builtins
        return True
    return any(p.name == "sample_weight" or p.kind is p.VAR_KEYWORD for p in parameters)


def _with_increments(
    frame: pl.DataFrame, X: pl.DataFrame, estimator: Any, keys: Keys
) -> pl.DataFrame:
    """Replace the actual cumulative values by increments and add predicted ones.

    The increment of a cell is its value minus the value of the previous lag.
    The actual previous value is taken from `frame` if the previous cell is one
    of its rows, otherwise from the training data of the estimator. The first
    cell of an origin period has no previous cell, its increment is its value.

    An actual increment is null if the value of the cell or of the previous
    one is unknown, i.e. null in `frame` or in the training data. Only the
    cells with a known value are predicted, so that missing factors elsewhere
    do not matter.

    Parameters
    ----------
    frame : polars.DataFrame
        The key columns and `_actual` for the rows of `X`.
    X : polars.DataFrame
        The cells as the scorer received them, for `predict`.
    """
    if getattr(estimator, "cells_", None) is None:
        msg = (
            "scale='incremental' needs an estimator of this package, which has "
            f"the training cells in the attribute cells_, got {type(estimator).__name__}."
        )
        raise TypeError(msg)
    cells = estimator.cells_
    known = frame.get_column("_actual").is_not_null()
    cumulative = np.full(frame.height, np.nan)
    cumulative[known.to_numpy()] = estimator.predict(X.filter(known))
    # Group columns as in the training data. Origin and lag as Int64, because
    # the previous lag of an unsigned integer could underflow.
    as_int = [pl.col(keys.origin).cast(pl.Int64), pl.col(keys.dev).cast(pl.Int64)]
    groups = cast_keys(
        frame,
        {c: cells.schema[c] for c in keys.groups},
        name="X",
        reference="the training data",
    )
    frame = frame.with_columns(
        *groups, *as_int, _cumulative=pl.Series(cumulative).fill_nan(None)
    )
    # The cells of the training data, with null for a value that is unknown.
    yes = pl.lit(value=True)
    training = cells.select(
        *keys.groups, *as_int, _in_training=pl.col("value").cast(pl.Float64), _row=yes
    )
    first = training.group_by(keys.series).agg(_first=pl.col(keys.dev).min())
    frame = join(frame, first, on=keys.series)
    in_x = frame.select(
        *keys.cell, _in_x="_actual", _x_row=yes, _x_cumulative="_cumulative"
    )
    previous = frame.select(*keys.series, pl.col(keys.dev) - 1)
    for source in (in_x, training):
        previous = join(previous, source, on=keys.cell)
        frame = frame.with_columns(previous.select(pl.exclude(keys.cell)))
    has_previous = pl.col(keys.dev) > pl.col("_first")
    is_known = pl.col("_actual").is_not_null()
    unknown = frame.filter(
        is_known & has_previous & pl.col("_x_row").is_null() & pl.col("_row").is_null()
    )
    if unknown.height > 0:
        msg = (
            "The actual increment needs the actual value of the previous lag. "
            "For the following cells, the previous cell is neither in X nor in "
            "the training data of the estimator:"
            f"{describe_rows(unknown.select(keys.cell).sort(keys.cell))}"
        )
        raise ValueError(msg)
    # A previous cell of the training data is predicted by its value.
    return frame.with_columns(
        _actual=pl.col("_actual")
        - pl.when(has_previous)
        .then(pl.coalesce("_in_x", "_in_training"))
        .otherwise(0.0),
        _predicted=pl.col("_cumulative")
        - pl.when(has_previous)
        .then(pl.coalesce("_x_cumulative", "_in_training"))
        .otherwise(0.0),
    ).drop(
        "_cumulative",
        "_first",
        "_in_x",
        "_x_row",
        "_x_cumulative",
        "_in_training",
        "_row",
    )


def make_scorer(
    metric: Callable[..., float],
    *,
    cells: Literal["all", "latest"] = "all",
    scale: Literal["cumulative", "incremental"] = "cumulative",
    by: str | Sequence[str] | None = None,
    weighted: bool = False,
    greater_is_better: bool = False,
    origin: str | None = None,
    dev: str | None = None,
    group_by: str | Sequence[str] | None = None,
    **kwargs: Any,
) -> Callable[..., float]:
    """Make a scorer for predictions of cells of a triangle.

    The returned scorer can be passed as `scoring` to scikit-learn tools such as
    `sklearn.model_selection.GridSearchCV`. It compares the predictions
    of an estimator for the test cells with their actual values. Different
    notions of prediction error are obtained by combining four choices: which
    cells are compared, on which scale, at which level of aggregation, and with
    which metric.

    Parameters
    ----------
    metric : callable
        Function with the signature ``metric(y_true, y_pred, **kwargs)`` that
        returns a number, e.g. a metric of scikit-learn.
    cells : {"all", "latest"}, default="all"
        Which test cells are compared.

        - ``"all"``: all of them.
        - ``"latest"``: only the latest cell of every origin period. In a
          backtest, this is the closest available proxy of the ultimate.
    scale : {"cumulative", "incremental"}, default="cumulative"
        Whether cumulative claims or their increments since the previous
        development lag are compared.
    by : list of str or None, default=None
        Columns of `X` over which actual and predicted values are summed before
        the metric is applied. Errors within one combination of these columns
        may offset each other. None compares cell by cell. For example,
        ``by=["origin"]`` compares per origin period and ``by=[]`` compares the
        total over all cells.
    weighted : bool, default=False
        Whether the scorer uses `sample_weight`.

        - False: all compared cells count the same. A `sample_weight` that the
          scorer receives is ignored.
        - True: the weights of the compared cells are passed to `metric` as
          `sample_weight`. In particular, a cell with a weight of 0 does not
          count. Only available for the comparison cell by cell, i.e.
          ``by=None``.
    greater_is_better : bool, default=False
        Whether a larger value of the metric is better. The default is right
        for losses such as the mean squared error. As scikit-learn maximises
        scores, the scorer then returns the negated metric.
    origin : str or None, default=None
        Column of `X` with the origin period. None takes it from the estimator
        that is scored, so it is not needed for the estimators of this package.
        For other estimators, None means ``"origin"``.
    dev : str or None, default=None
        Column of `X` with the development lag. As for `origin`, None takes it
        from the estimator, and means ``"dev"`` for other estimators.
    group_by : str, list of str or None, default=None
        Columns of `X` that identify independent triangles. As for `origin`,
        None takes them from the estimator, and means no groups for other
        estimators.
    **kwargs
        Additional arguments passed to `metric`.

    Returns
    -------
    callable
        Scorer with the signature
        ``scorer(estimator, X, y, sample_weight=None)``.

    See Also
    --------
    DiagonalSplit : Cross-validation splitter for triangles.

    Notes
    -----
    Reserves are expected values. A metric should therefore be one that the
    expected value minimises, such as the squared error or a deviance like
    `sklearn.metrics.mean_gamma_deviance`. Absolute and percentage errors are
    minimised by a median-like value instead, which is too low for claims.

    For groups of very different size, the squared error is dominated by the
    largest groups. Consider a relative metric in that case. The Gamma deviance
    is one: it only depends on the ratio of prediction and actual value.

    The absolute error of a predicted ultimate equals the absolute error of the
    corresponding reserve, because they differ by a known value.

    Training cells are predicted by their observed value. A score on training
    data, e.g. with ``return_train_score=True``, is therefore always perfect and
    carries no information.

    A cell whose actual value is unknown, i.e. null in `y`, is left out of the
    comparison. On the incremental scale, this also holds for a cell whose
    previous actual value is unknown. ``cells="latest"`` then takes the latest
    of the remaining cells of every origin period.

    **Weights.** The weights of this package describe the link ratios in the
    estimation of the factors: the weight on a row belongs to the step into
    that cell. By default, they play no role in scoring. With
    ``weighted=True``, the metric uses the same weights for the test cells. The
    main use is to keep cells out of the backtest that are also excluded from
    the estimation by a weight of 0. On the cumulative scale, the later cells
    of such an origin period still contain the excluded increment. With
    ``scale="incremental"`` or ``DiagonalSplit(test_size=1)``, they do not.

    scikit-learn decides whether the scorer receives the weights:

    - ``GridSearchCV.fit(X, y, sample_weight=...)`` passes them to `fit` of
      the estimator and to the scorer.
    - ``cross_val_score`` and ``cross_validate`` pass them to the scorer only
      with metadata routing, i.e.
      ``sklearn.set_config(enable_metadata_routing=True)``.
    - With metadata routing, the scorer requests the weights exactly if
      ``weighted=True``. The estimator has to request them explicitly by
      ``ChainLadder().set_fit_request(sample_weight=True)``.

    Examples
    --------
    >>> from sklearn.metrics import mean_squared_error
    >>> from sklearn.model_selection import GridSearchCV
    >>> import reserving as rs
    >>> from reserving.datasets import load_taylor_ashe
    >>> df = load_taylor_ashe()
    >>> X, y = df.select("origin", "dev"), df["claims"]
    >>> search = GridSearchCV(
    ...     rs.ChainLadder(),
    ...     {"alpha": [0, 1, 2], "last_n": [None, 5]},
    ...     cv=rs.DiagonalSplit(n_splits=3),
    ...     scoring=rs.make_scorer(mean_squared_error),
    ... ).fit(X, y)
    >>> search.best_params_
    {'alpha': 2, 'last_n': None}
    """
    if not callable(metric):
        msg = f"metric must be callable, got {metric!r}."
        raise TypeError(msg)
    if cells not in ("all", "latest"):
        msg = f"cells must be 'all' or 'latest', got {cells!r}."
        raise ValueError(msg)
    if scale not in ("cumulative", "incremental"):
        msg = f"scale must be 'cumulative' or 'incremental', got {scale!r}."
        raise ValueError(msg)
    if isinstance(by, str):
        by = [by]
    elif by is not None:
        if not isinstance(by, (list, tuple)) or not all(
            isinstance(name, str) for name in by
        ):
            msg = f"by must be a list of column names (str) or None, got {by!r}."
            raise TypeError(msg)
        by = list(by)
    check_bool(weighted, "weighted")
    check_bool(greater_is_better, "greater_is_better")
    if weighted:
        if by is not None:
            msg = (
                "weighted=True is only available for the comparison cell by "
                f"cell, i.e. by=None, got by={by!r}."
            )
            raise ValueError(msg)
        if "sample_weight" in kwargs:
            msg = (
                "With weighted=True, the scorer passes its own sample_weight to "
                "the metric. Remove sample_weight from the additional arguments."
            )
            raise ValueError(msg)
        if not _accepts_sample_weight(metric):
            name = getattr(metric, "__name__", repr(metric))
            msg = f"weighted=True needs a metric with the argument sample_weight, got {name}."
            raise TypeError(msg)
    for name, column in (("origin", origin), ("dev", dev)):
        if column is not None and not isinstance(column, str):
            msg = f"{name} must be a column name (str) or None, got {column!r}."
            raise TypeError(msg)
    make_keys(origin or "origin", dev or "dev", group_by)
    internal = [name for name in by or [] if name.startswith("_")]
    if internal:
        msg = (
            f"The column names {internal} in by start with an underscore. Such "
            "names are reserved for internal use, please rename the columns."
        )
        raise ValueError(msg)
    return _TriangleScorer(
        metric,
        cells=cells,
        scale=scale,
        by=by,
        weighted=weighted,
        greater_is_better=greater_is_better,
        origin=origin,
        dev=dev,
        group_by=group_by,
        kwargs=kwargs,
    )
