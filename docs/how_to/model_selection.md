# Select a model by backtesting

```python exec="1" session="selection"
import polars as pl

pl.Config.set_tbl_width_chars(110)
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_rows(12)
pl.Config.set_float_precision(4)
```

Is the simple average better than the volume-weighted one? Should the factors be
smoothed? A backtest answers such questions with data: fit on the triangle as it
was some diagonals ago and compare the predictions with what happened since.

`DiagonalSplit` produces these splits, `make_scorer` defines the prediction
error, and `GridSearchCV` of scikit-learn does the rest.

```python exec="1" source="above" session="selection"
import polars as pl
import reserving as rs
from reserving.datasets import load_mortgage, load_taylor_ashe

both = pl.concat(
    [
        load_taylor_ashe().select(pl.lit("motor").alias("lob"), pl.all()),
        load_mortgage().select(pl.lit("mortgage").alias("lob"), pl.all()),
    ]
)
```

The search runs over three parameters, on both triangles of Mack (1993):

```python exec="1" source="above" result="text" session="selection"
from sklearn.metrics import mean_gamma_deviance
from sklearn.model_selection import GridSearchCV

search = GridSearchCV(
    rs.ChainLadder(group_by="lob"),
    param_grid={
        "alpha": [0, 1, 2],
        "last_n": [None, 5],
        "smoother": [None, rs.WhittakerHenderson()],
    },
    cv=rs.DiagonalSplit(n_splits=3, group_by="lob", diagonals="group"),
    scoring=rs.make_scorer(mean_gamma_deviance, cells="latest"),
)
search.fit(both.drop("claims"), both["claims"])

results = pl.DataFrame(search.cv_results_["params"], strict=False).with_columns(
    smoother=pl.col("smoother").is_not_null(),
    score=pl.Series(search.cv_results_["mean_test_score"]),
)
print(results.sort("score", descending=True).head(5))
```

scikit-learn maximises scores, so the scorer returns the negative error: the best
model is at the top. `search.best_estimator_` is that model, refitted on all data.

## Values that are unknown

A cell with a value of null, see
[Values that are unknown](triangles.md#values-that-are-unknown), cannot be
compared with its prediction. `DiagonalSplit` keeps it in the test set as a row
without value. `rs.make_scorer` and the method `score` of the estimators leave
such cells out. The scorers of scikit-learn, e.g.
`scoring="neg_mean_squared_error"`, fail on them.

- **On the incremental scale**, the cell after an unknown value is left out as
  well, because its actual increment is unknown.
- **A diagonal that is unknown altogether** cannot be a test set: `split`
  raises. A training set that ends on it is the triangle as at the diagonal
  before, so its test cells are predicted over one lag more.

## Triangles that end at different dates

The two triangles end at different dates: the mortgage triangle has one diagonal
less. `DiagonalSplit` then asks how to align the splits. With
`diagonals="group"`, every split cuts each triangle relative to its own latest
diagonal, so both are tested in all splits. With `diagonals="calendar"`, every
split is one valuation date for all triangles, as for a portfolio that is valued
as a whole; the latest split would then test the motor triangle only.

## Choose the metric

The two triangles differ in size by a factor of about 100, so the metric has to
be a relative one. The Gamma deviance is one: it only depends on the ratio of
prediction and actual value. Unlike the mean absolute percentage error, it also
rewards the right target. Reserves are expected values, and the Gamma deviance,
like the squared error, is minimised by the expected value. Absolute and
percentage errors are minimised by a median-like value, which is too low for
claims.

The Gamma deviance needs positive values. Chain ladder predicts zero for an
origin period without claims so far, whatever its parameters. `DiagonalSplit`
therefore leaves the cells of such an origin period out of the test set: they
say nothing about the choice between chain ladder models. Truncated triangles
have such origin periods more often than the full one. Note that a candidate
with `alpha < 1` cannot be fitted if a link leads from zero to another value, see
[Cumulative claims of zero](factors.md#cumulative-claims-of-zero). The search
then warns and gives it a score of NaN.

The scorer offers several notions of error:

| Argument | Choices |
|---|---|
| `cells` | `"all"` test cells, or only the `"latest"` cell of every origin period, the best available proxy of the ultimate |
| `scale` | `"cumulative"` claims or `"incremental"` claims |
| `by` | Compare cell by cell (default), or sum first, e.g. `by=["origin"]` or `by=[]` for the total |
| `weighted` | All test cells count the same (default), or `weighted=True` to use the `sample_weight` passed to `search.fit`, e.g. to leave out cells with a weight of 0 |

!!! note "Read backtests with care"

    - A backtest uses truncated triangles, and a single triangle gives few test
      cells. The scores above differ by little and rest on two triangles. Model
      selection becomes convincing with many groups, not with many parameter
      values.
    - The ranking depends on the notion of error and on the splits. A model
      that is best for one choice need not be for another.
    - Only what the estimator estimates is refitted on every split. Fixed
      inputs such as `factors` or a tail factor are not. If they were derived
      from the whole triangle, the test cells have already been used.
