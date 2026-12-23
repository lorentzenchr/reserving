"""Tools for model selection with scikit-learn."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator, Sequence
from numbers import Integral

import numpy as np
import polars as pl
from sklearn.utils.metadata_routing import MetadataRequest

from reserving._factors import calendar_position
from reserving._keys import Keys, make_keys
from reserving._utils import aggregate, describe_rows, join, over
from reserving._validation import as_float_series, check_key_columns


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
    - The development lag is reached by at least one link of the training set
      of the same group, as well as all lags before it.

    The next cell of the oldest origin period is therefore never tested, as no
    development factor can be estimated for it.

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
        Columns of `X` that identify independent triangles. The diagonals are
        the same for all groups.
    origin_length : int, default=1
        Number of development periods per origin period.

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
        n_splits=3,
        *,
        test_size=1,
        origin="origin",
        dev="dev",
        group_by=None,
        origin_length=1,
    ):
        self.n_splits = n_splits
        self.test_size = test_size
        self.origin = origin
        self.dev = dev
        self.group_by = group_by
        self.origin_length = origin_length

    def __repr__(self) -> str:
        return (
            f"DiagonalSplit(n_splits={self.n_splits!r}, test_size={self.test_size!r}, "
            f"origin={self.origin!r}, dev={self.dev!r}, group_by={self.group_by!r}, "
            f"origin_length={self.origin_length!r})"
        )

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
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

    def split(self, X, y=None, groups=None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Generate the row indices of the training and test sets.

        Parameters
        ----------
        X : polars.DataFrame
            Triangle in long format with one row per cell.
        y : object
            Ignored, present for compatibility with scikit-learn.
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
        for name in ("n_splits", "test_size", "origin_length"):
            value = getattr(self, name)
            if not isinstance(value, Integral) or value < 1:
                msg = f"{name} must be a positive integer, got {value!r}."
                raise ValueError(msg)
        keys = make_keys(self.origin, self.dev, self.group_by)
        check_key_columns(X, keys)
        cells = (
            X.select(keys.cell)
            .with_row_index("_row")
            .with_columns(_position=calendar_position(keys, self.origin_length))
        )
        latest = cells["_position"].max()
        for split in range(self.n_splits, 0, -1):
            cut = latest - split * self.test_size
            train = cells.filter(pl.col("_position") <= cut)
            test = cells.filter(
                (pl.col("_position") > cut)
                & (pl.col("_position") <= cut + self.test_size)
            )
            # Lags that are the target of a link of the training set. Only the
            # consecutive lags from the first one on can be reached.
            first = over(pl.col(keys.dev).min(), keys.series)
            reached = (
                train.filter(pl.col(keys.dev) > first)
                .select(keys.lag)
                .unique()
                .sort(keys.lag)
                .with_columns(
                    _offset=pl.col(keys.dev)
                    - over(pl.col(keys.dev).min(), keys.groups),
                    _index=over(pl.int_range(pl.len()), keys.groups),
                )
                .filter(pl.col("_offset") == pl.col("_index"))
            )
            ends = aggregate(reached, keys.groups, pl.col(keys.dev).max().alias("_end"))
            known = train.select(keys.series).unique()
            test = test.join(known, on=keys.series, how="semi")
            test = join(test, ends, on=keys.groups, how="inner").filter(
                pl.col(keys.dev) <= pl.col("_end")
            )
            if train.height == 0 or test.height == 0:
                msg = (
                    f"Split {self.n_splits - split + 1} of {self.n_splits} has an "
                    "empty training or test set. The data has too few diagonals "
                    f"for n_splits={self.n_splits} and test_size={self.test_size}."
                )
                raise ValueError(msg)
            yield (
                train["_row"].to_numpy().astype(np.intp),
                test["_row"].to_numpy().astype(np.intp),
            )


class _TriangleScorer:
    """Callable with the signature of a scikit-learn scorer, see `make_scorer`."""

    def __init__(
        self,
        metric,
        *,
        cells,
        scale,
        by,
        weighted,
        greater_is_better,
        origin,
        dev,
        group_by,
        kwargs,
    ):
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

    def __call__(self, estimator, X, y, sample_weight=None) -> float:
        keys = make_keys(self.origin, self.dev, self.group_by)
        check_key_columns(X, keys)
        by = None if self.by is None else list(self.by)
        missing = [c for c in by or [] if c not in X.columns]
        if missing:
            msg = f"X is missing the columns {missing} named in by."
            raise ValueError(msg)
        extra = [c for c in by or [] if c not in keys.cell]
        frame = X.select(*keys.cell, *extra).with_columns(
            _actual=as_float_series(y, name="y", length=X.height)
        )
        if self.weighted:
            frame = frame.with_columns(_weight=self._check_weight(sample_weight, X))
        if self.scale == "cumulative":
            frame = frame.with_columns(
                _predicted=pl.Series(estimator.predict(X), dtype=pl.Float64)
            )
        else:
            frame = _with_increments(frame, estimator, keys)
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
    def _check_weight(sample_weight, X: pl.DataFrame) -> pl.Series:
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


def _accepts_sample_weight(metric: Callable) -> bool:
    """Whether `metric` can be called with the argument `sample_weight`."""
    try:
        parameters = inspect.signature(metric).parameters.values()
    except (TypeError, ValueError):  # no signature available, e.g. some builtins
        return True
    return any(p.name == "sample_weight" or p.kind is p.VAR_KEYWORD for p in parameters)


def _with_increments(frame: pl.DataFrame, estimator, keys: Keys) -> pl.DataFrame:
    """Replace the actual cumulative values by increments and add predicted ones.

    The increment of a cell is its value minus the value of the previous lag.
    The actual previous value is taken from `frame` if the previous cell is one
    of its rows, otherwise from the training data of the estimator. The first
    cell of an origin period has no previous cell, its increment is its value.
    """
    if not callable(getattr(estimator, "predict_development", None)):
        msg = (
            "scale='incremental' needs an estimator with the method "
            f"predict_development, got {type(estimator).__name__}."
        )
        raise TypeError(msg)
    development = estimator.predict_development()
    schema = development.schema
    # Group columns as in the training data. Origin and lag as Int64, because
    # the previous lag of an unsigned integer could underflow.
    as_int = [pl.col(keys.origin).cast(pl.Int64), pl.col(keys.dev).cast(pl.Int64)]
    development = development.with_columns(as_int)
    frame = frame.with_columns(
        *[pl.col(c).cast(schema[c]) for c in keys.groups], *as_int
    )
    frame = join(
        frame,
        development.select(*keys.cell, _predicted="incremental"),
        on=keys.cell,
    )
    unknown = frame.filter(pl.col("_predicted").is_null())
    if unknown.height > 0:
        msg = (
            "X contains cells that the estimator cannot predict:"
            f"{describe_rows(unknown.select(keys.cell).sort(keys.cell))}"
        )
        raise ValueError(msg)

    previous = frame.select(*keys.series, pl.col(keys.dev) - 1)
    for name, source in (
        ("_in_x", frame.select(*keys.cell, _in_x="_actual")),
        (
            "_in_training",
            development.filter("observed").select(
                *keys.cell, _in_training="cumulative"
            ),
        ),
        ("_exists", development.select(*keys.cell, _exists=pl.lit(value=True))),
    ):
        previous = join(previous, source, on=keys.cell)
        frame = frame.with_columns(previous[name])
    frame = frame.with_columns(
        _previous=pl.when(pl.col("_exists").is_null())
        .then(0.0)
        .otherwise(pl.coalesce("_in_x", "_in_training"))
    )
    unknown = frame.filter(pl.col("_previous").is_null())
    if unknown.height > 0:
        msg = (
            "The actual increment needs the actual value of the previous lag. "
            "For the following cells, the previous cell is neither in X nor in "
            "the training data of the estimator:"
            f"{describe_rows(unknown.select(keys.cell).sort(keys.cell))}"
        )
        raise ValueError(msg)
    return frame.with_columns(_actual=pl.col("_actual") - pl.col("_previous")).drop(
        "_previous", "_in_x", "_in_training", "_exists"
    )


def make_scorer(
    metric: Callable,
    *,
    cells: str = "all",
    scale: str = "cumulative",
    by: Sequence[str] | None = None,
    weighted: bool = False,
    greater_is_better: bool = False,
    origin: str = "origin",
    dev: str = "dev",
    group_by: str | Sequence[str] | None = None,
    **kwargs,
) -> Callable:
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
    origin : str, default="origin"
        Column of `X` with the origin period.
    dev : str, default="dev"
        Column of `X` with the development lag.
    group_by : str, list of str or None, default=None
        Columns of `X` that identify independent triangles.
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
    For groups of very different size, an absolute metric is dominated by the
    largest groups. Consider a relative metric in that case.

    The absolute error of a predicted ultimate equals the absolute error of the
    corresponding reserve, because they differ by a known value.

    Training cells are predicted by their observed value. A score on training
    data, e.g. with ``return_train_score=True``, is therefore always perfect and
    carries no information.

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
    >>> from sklearn.metrics import mean_absolute_error
    >>> from sklearn.model_selection import GridSearchCV
    >>> import reserving as rs
    >>> from reserving.datasets import load_taylor_ashe
    >>> df = load_taylor_ashe()
    >>> X, y = df.select("origin", "dev"), df["claims"]
    >>> search = GridSearchCV(
    ...     rs.ChainLadder(),
    ...     {"alpha": [0, 1, 2], "last_n": [None, 5]},
    ...     cv=rs.DiagonalSplit(n_splits=3),
    ...     scoring=rs.make_scorer(mean_absolute_error),
    ... ).fit(X, y)
    >>> search.best_params_
    {'alpha': 0, 'last_n': None}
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
    if not isinstance(weighted, bool):
        msg = f"weighted must be True or False, got {weighted!r}."
        raise TypeError(msg)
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
    make_keys(origin, dev, group_by)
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
