# API design

**Status:** the decisions of this document are implemented in versions 0.1
and 0.2, see [§22] for what exists and what does not yet. Items marked *proposed* are
designed but not built, items marked *open* still need a decision, see [§20].

This document records the API design of `reserving`, the alternatives that were
considered, and why they were rejected.

## 1. Requirements

1. Fit chain ladder as weighted least squares with the usual options:
   last n diagonals, excluded link ratios, different averaging of link ratios.
   [§3], [§8]
2. Allow different granularity of origin and development periods, e.g. annual
   origins with quarterly development. [§18]
3. Predict ultimates and every increment until the end of development. [§7]
4. Quantify uncertainty, for example with Mack's formulas or with bootstrapping.
   [§9]
5. Smooth development factors. [§10]
6. Add tail factors. [§10]
7. Allow manual overrides of factors (actuarial judgement). [§8]
8. Be compatible with scikit-learn, in particular with `GridSearchCV` (avoid a
   package-specific search class). [§5], [§11]
9. Allow other one-step models than weighted least squares. [§12]
10. Use other exposure measures instead of the last diagonal. [§13]
11. Allow for frequency-severity as well as IBNR-RBNS models. [§14]
12. Allow for diagnostics, in particular plots. [§15]
13. Easy to apply in practice and to automate, for one or for hundreds of
    triangles. [§4], [§18]
14. Models can be persisted and loaded in a secure way. [§16]
15. Production grade: strict input validation, no silent choices, reproducible
    results, well tested. [§18]

## 2. Summary of decisions

| Topic | Decision | Status | Section |
|---|---|---|---|
| Data container | Long polars frames, no triangle class | decided | [§4] |
| Convenience | Helper functions for display, validation and conversion | decided | [§17] |
| Sample unit | One row is one cell (origin, development lag) | decided | [§5] |
| Estimator contract | `fit(X, y, sample_weight)` with `X` = cell keys, `y` = cumulative claims | decided | [§5] |
| State | The fitted model stores the training cells | decided | [§5] |
| Framework | scikit-learn estimator (`BaseEstimator`), hard dependency | decided | [§5] |
| Model composition | One estimator, with smoother and tail as parameter objects | decided | [§6] |
| Prediction | Several `predict_*` methods on the fitted model, no result object | decided | [§7] |
| Another start | `as_of` and `latest` on the `predict_*` methods, nothing is estimated again | decided; dates *open* | [§7] |
| Weights | `sample_weight` is the user weight; volume enters through exposure and `alpha` | decided; weights of future cells *open* | [§8] |
| Overrides | A frame in the same format as `factors_` | decided | [§8] |
| Uncertainty | Mack (1999) recursion; explicit inputs where no estimator exists | decided | [§9] |
| Bootstrap | Meta-estimator with own resampling loop, after Mack | *open* | [§9] |
| Smoothing | Parameter object; Whittaker-Henderson with volume weights, a small penalty and a start after two origin periods | decided | [§10] |
| Hyperparameter search | `GridSearchCV` plus a diagonal splitter and a scorer factory | decided | [§11] |
| Other one-step models | Separate estimator on a shared base, after chain ladder | *open* | [§12] |
| Other exposure measures | Exposure is a column of `X`; shared internals take it from the start | proposed | [§13] |
| Methods with a prior | `BornhuetterFerguson` wraps the estimator of the pattern; the prior is a frame or a parameter object | decided; standard errors and selection of results *open* | [§13] |
| Several measures | Independent measures through `group_by`; frequency-severity as two steps linked by the exposure | decided; meta-estimator proposed | [§14] |
| Diagnostics | Frames first, plots as thin optional layer | proposed | [§15] |
| Persistence | Fitted state is only scalars, strings and frames; format chosen later | *open* | [§16] |
| Granularity | Integer development lag plus `origin_length` | decided | [§18] |
| Many triangles | `group_by` in the core from the first version | decided | [§18] |
| Dependencies | polars >= 2.0, scipy >= 1.18 | decided | [§19] |

## 3. The model

Chain ladder is treated as a regression problem, not as a triangle algorithm.

Let $C_{i,j}$ be the cumulative claims of origin period $i$ at development lag
$j$. The model of Mack (1999) is

$$
E[C_{i,j} \mid C_{i,j-1}] = f_j \, C_{i,j-1}, \qquad
\operatorname{Var}[C_{i,j} \mid C_{i,j-1}] = \frac{\sigma_j^2 \, C_{i,j-1}^{2-\alpha}}{w_{i,j}} .
$$

The pair $(C_{i,j-1}, C_{i,j})$ is called a *link*, and $F_{i,j} = C_{i,j} / C_{i,j-1}$
its *link ratio*. The factor $f_j$ is a weighted least squares estimate. For
every lag $j$ there is one regression with one row per link $i$ and a single
coefficient $f_j$. With target $Y_i$, feature $X_i$ and weight $W_i$, it
minimises $\sum_i W_i (Y_i - f_j X_i)^2$. The same estimate results from two
formulations:

| Formulation | Target $Y_i$ | Feature matrix $X$ | Weight $W_i$ |
|---|---|---|---|
| Regression through the origin | $C_{i,j}$ | One column $C_{i,j-1}$, no intercept | $w_{i,j} \, C_{i,j-1}^{\alpha - 2}$ |
| Weighted mean of link ratios | $F_{i,j}$ | One column of ones, i.e. only an intercept | $w_{i,j} \, C_{i,j-1}^{\alpha}$ |

In both, the weight is proportional to the inverse of the variance of the
target. All lags can be estimated in one regression of the link ratios: the
feature matrix is then the one-hot encoding of the lag, with one column and one
coefficient per lag ([§12]). The package uses the second formulation:

$$
\hat f_j = \frac{\sum_i w_{i,j} \, C_{i,j-1}^{\alpha} \, F_{i,j}}{\sum_i w_{i,j} \, C_{i,j-1}^{\alpha}},
\qquad
\hat\sigma_j^2 = \frac{1}{n_j - 1} \sum_i w_{i,j} \, C_{i,j-1}^{\alpha} \, (F_{i,j} - \hat f_j)^2 .
$$

- $\alpha = 1$ is the classical volume-weighted chain ladder, $\alpha = 0$ the simple
  average of link ratios, $\alpha = 2$ ordinary least squares through the origin.
- $w_{i,j} \ge 0$ are user weights with default 1. A weight of 0 excludes a link.
- $n_j$ is the number of links with positive weight that start from a positive
  value. Links that start from zero follow their own rule ([§18]).
- $Y$, $X$ and $W$ are not the arguments of `fit`. There, `X` holds the keys of
  the cells, `y` their cumulative claims and `sample_weight` the user weights
  $w_{i,j}$. The estimator builds the links and the regression from them ([§5]).

Prediction is the recursive application of the one-step prediction, starting from
the latest observed cell of each origin:
$\hat C_{i,j} = \hat f_j \, \hat C_{i,j-1}$.

**Exposure view.** With the increment $\Delta C_{i,j} = C_{i,j} - C_{i,j-1}$ and the
*exposure* $e_{i,j} = C_{i,j-1}$, the same model reads

$$
E[\Delta C_{i,j} \mid e_{i,j}] = m_j \, e_{i,j}, \qquad
\operatorname{Var}[\Delta C_{i,j} \mid e_{i,j}] = \frac{\sigma_j^2 \, e_{i,j}^{2-\alpha}}{w_{i,j}},
\qquad f_j = 1 + m_j .
$$

This is a third formulation of the same regression: the target is the ratio
$\Delta C_{i,j} / e_{i,j}$, the feature matrix is a column of ones and the weight
is $w_{i,j} \, e_{i,j}^{\alpha}$. Such a ratio with an exposure is known from
claims frequency models: for $\alpha = 1$ the exposure is the weight. Chain
ladder is the case where the exposure is the previous cumulative value. It is
unknown for future cells, which is why prediction is recursive.

Three consequences shape the API:

- **Fitting needs links, not triangles.** A link only needs the previous cell of
  the same origin. No square shape and no common calendar is required.
- **The one-step model is replaceable.** Anything that predicts the next value
  from the previous one can be plugged into the same recursion, see [§12].
- **The exposure is replaceable.** Premium or claim numbers can take the place
  of the previous cumulative value, see [§13].

**Indexing convention.** $f_j$ develops lag $j-1$ *to* lag $j$. This differs from
Mack's papers, where $f_j$ develops $j$ to $j+1$. It follows from the rule used
throughout the package: *everything on a row refers to the step into that cell*
(previous value, link ratio, weight, factor).

## 4. Data container

| Option | Pros | Cons |
|---|---|---|
| **Triangle class** (as in chainladder-python and R's ChainLadder) | Prints as a triangle; validated once at construction; carries its metadata | A second dataframe library to maintain; many groups need a collection or a 4D structure; data must be converted in and out; a diagonal holdout cannot be expressed by row indices, so scikit-learn's search tools do not apply |
| **Wide frame** (origins in rows, lags in columns) | Familiar picture | Column names carry data; mixed granularity gives ragged shapes; a diagonal cut runs inside rows |
| **Long frame** (one row per cell) | What databases deliver; `group_by` scales to hundreds of triangles; joins with premium or exposure are native; no square-shape assumption; rows can be split by index | Does not look like a triangle; validated on every `fit`; cumulative or incremental is not visible in the data |

**Decision: long polars frames.** The three weak points are closed by functions
instead of a type, see [§17]:

- display: `to_wide`,
- early errors: `validate_triangle`,
- cumulative vs. incremental: the core accepts cumulative claims only, with
  `to_cumulative` at the boundary.

A further reason is that existing libraries already offer a triangle class. A
long-frame API is the design that is missing.

Only polars frames are accepted in the first version. Other dataframe libraries
can be supported later through narwhals without changing the API.

## 5. The estimator contract

### 5.1 What is a row?

`GridSearchCV` only knows rows: it splits by row index and expects one prediction
per test row. The choice of the sample unit therefore decides whether it can be
reused.

| Row = | Container | `predict` | Diagonal holdout by row index |
|---|---|---|---|
| Link (previous value → next value) | Long frame | One step only; a multi-step prediction would have to create rows | Yes |
| **Cell (origin, lag)**, model stores the training cells | Long frame | One value per row at any horizon | Yes |
| Origin period | Wide frame | One ultimate per row | No |
| Whole triangle | Triangle class | One result per triangle | No |

**Decision: a row is a cell.** `predict` answers "what is the cumulative value of
this cell?" for every row it is given, so it never creates rows:

| Row (origin $i$, lag $j$) | `predict` returns |
|---|---|
| Cell is in the training data | The observed value |
| Lag $j$ is after the latest observed lag of origin $i$ | The projection from the latest observed cell |
| Lag $j$ is beyond the last lag that has a factor | Error |
| Origin $i$ is not in the training data | Error |

Returning the observed value for training cells follows Mack's framework, where
everything is conditional on the observed data. It also makes increments easy:
the increment of the first future cell is its prediction minus the prediction of
the cell before.

In a grid search the test rows already exist (the held-out diagonals). Rows are
only *created* when projecting to ultimate in production. That is done by
separately named methods, see [§7].

**The fitted model stores the training cells**, as scikit-learn's nearest neighbours or
Gaussian process estimators store their training data. This is needed to start the
projection, and it also serves the diagnostics and the bootstrap. Triangles are
small, so the size of the estimator is not a concern. Two consequences:

- The model cannot predict an origin it has not seen.
- A persisted model contains the training triangle, see [§16].

### 5.2 Where is the target?

| Option | Pros | Cons |
|---|---|---|
| `fit(df)` with the value column named in the constructor | One frame in | No `y_true`, so scikit-learn's standard scorers do not work |
| **`fit(X, y)`**, `X` = key columns, `y` = cumulative claims | Standard scorers work unmodified; the scorer receives the keys with the test rows | One extra `select` for the user; `X` and `y` must stay row-aligned, so joins and filters have to be done before they are separated |

**Decision: `fit(X, y, sample_weight=None)`.** `X` holds the origin, the lag and the
group columns. Further columns are ignored by chain ladder. Other estimators use
them as exposure ([§13]) or as features ([§12]).

### 5.3 scikit-learn

**Decision:** estimators inherit from `sklearn.base.BaseEstimator`, so scikit-learn
is a hard dependency. Smoothers and tails are parameter objects with
`get_params`, so that nested parameters such as `smoother__lamb` can be tuned.

The estimators follow scikit-learn's conventions (constructor only stores
parameters, fitted attributes end with `_`, `clone` works). They deliberately do
not follow its array contract: `X` must be a frame with named columns. The
estimator tags say so, and `check_estimator` then skips its checks on arrays.

### 5.4 Evidence from a prototype

A throwaway prototype of this contract was run with polars 2.2, scikit-learn 1.10
and scipy 1.18:

- `GridSearchCV` works unmodified with a polars `X` and `y`, a custom diagonal
  splitter, a standard scorer string, and `sample_weight` passed to `fit`, with
  and without metadata routing.
- A custom scorer receives polars slices of `X` and `y`.
- `clone` works with a polars frame as constructor parameter.
- `cross_val_predict` does **not** work: it requires the test sets to partition the
  data, which diagonal splits do not. See [§15] for the replacement.
- The formulas of [§3] and [§9] reproduce the results for the Taylor/Ashe
  triangle of Mack (1993).

## 6. Model composition

| Option | Pros | Cons |
|---|---|---|
| **A. One estimator, flat parameters** `ChainLadder(last_n=5, tail=1.02, smooth="wh", lamb=1e4)` | Simplest to learn | Every new smoother or tail method changes the signature |
| **B. Pipeline of transformers** (chainladder-python style) | Composable; familiar | See below |
| **C. Functions and value objects** `estimate(df) -> pattern`, `smooth(pattern)`, `project(df, pattern)` | Every stage is inspectable; manual overrides are natural | No single configurable object, so no `clone`, no `set_params`, no grid search |
| **D. One estimator with parameter objects**, built on internal functions as in C | One entry point; extensible without signature changes; tunable nested parameters | Most design effort up front |

**Why not a pipeline (B)?** In a scikit-learn pipeline, every step but the last
transforms the data and hands it to the next step. Estimating, smoothing and
extending a development pattern does not change the claims data. What has to be
handed from step to step is the pattern, i.e. fitted model state. In
chainladder-python, a step therefore returns the triangle with the pattern
attached to it as attributes, and the next step reads and modifies these
attributes. This only works with a data object that can carry such attributes,
i.e. a triangle class. A plain frame cannot.

**Decision: D.**

```python
import reserving as rs

cl = rs.ChainLadder(
    origin="origin",  # column names in X
    dev="dev",
    group_by=None,  # columns identifying independent triangles
    origin_length=1,  # development periods per origin period
    alpha=1.0,  # variance exponent, see section 3
    last_n=None,  # use only the latest n diagonals for the factors
    smoother=None,  # e.g. rs.WhittakerHenderson()
    factors=None,  # manual overrides
    tail=None,  # e.g. rs.Tail(1.02, se=0.01, sigma=50.0)
)
cl.fit(X, y, sample_weight=None)
```

The factors pass through a fixed sequence: **estimate → smooth → override → tail**.
The fitted attribute `factors_` is the audit trail, with one row per group and
lag:

| Column | Meaning |
|---|---|
| `dev` | Lag the factor develops to |
| `n_links` | Number of links that enter the factor or `sigma` |
| `volume` | $\sum_i w_{i,j} \, C_{i,j-1}^{\alpha}$ |
| `f_raw` | Estimated factor |
| `f_smooth` | Factor after smoothing |
| `f` | Final factor used for prediction |
| `sigma`, `se` | $\hat\sigma_j$ and the standard error of the factor |
| `source` | `"estimated"`, `"smoothed"`, `"override"` or `"tail"` |

Other fitted attributes: `cells_` (the training cells), `latest_` (latest observed
cell per origin), `links_` (one row per link with previous value, link ratio,
weight and standardised residual, for the diagnostics and the bootstrap) and
`smoothing_` (what the smoother estimated per group, e.g. the penalty chosen
by REML).

## 7. Prediction

| Option | Pros | Cons |
|---|---|---|
| **Several methods on the fitted model** | Discoverable; no new type; the fitted model already holds everything | Method list grows with new quantities |
| One wide frame | One call | Mixes values per cell and per origin |
| Separate result object | Each table has one level of detail | A second object next to the fitted model, which already is the result |

**Decision: several methods.**

`predict(X, return_std=False)` is the only primitive. It returns one value per
row of `X` as an array, or a tuple of two arrays with `return_std=True`, as
`GaussianProcessRegressor` does.

The other methods build the future cells themselves, aggregate, and return a
polars frame:

| Method | Rows | Columns besides the keys |
|---|---|---|
| `predict_development(return_std=False)` | Every cell of every origin up to the end of development | `calendar`, `observed`, `cumulative`, `incremental`, `std` and its parts |
| `predict_ultimate(total=False, return_std=False)` | One per origin, or one per group with `total=True` | `latest_dev`, `latest`, `ultimate`, `reserve`, `std` and its parts |
| `predict_cashflow()` | One per future calendar period | `incremental` |

- **`total` exists because standard errors are not additive.** The reserves of
  different origins share the same estimated factors, so the model has to
  compute the standard error of their sum itself. Point predictions can be
  summed with polars.
- **No aggregation across groups.** A total over several triangles would need an
  assumption about their dependence, which the model does not have.
- **Scope of the analytic standard errors:** future cumulative cells, ultimates
  and reserves per origin, and their totals. Standard errors of single increments
  and of calendar period cash flows need covariances that Mack's recursion does
  not provide. They are left to the bootstrap.

### 7.1 Another start

A prediction starts from the latest cells of the training data. Two arguments
of all `predict` methods start from other cells, with the fitted factors and
without estimating anything.

| Argument | Starts from | Needs |
|---|---|---|
| `as_of` | The training cells up to a calendar period | `cells_` |
| `latest` | Given cells, a frame like `latest_` | The factors and four facts about the training data: the types of the key columns, the groups, and the first and the last lag of every group |

*Decided:*

- **Arguments of the `predict` methods,** not an object that looks like a model
  of the earlier date. Nothing is hidden in a state, and `predict` cannot be
  mistaken for a fit.
- **`as_of` is a calendar period,** an integer in the unit of the `calendar`
  column. It is one value for all groups and does not depend on the numbering
  of the lags, as a cell on the diagonal would. A period after the latest one
  of the training data raises: it mostly is a period in another unit, and
  the default would hide it.
- **`latest` is a frame like `latest_`,** not `(X, y)` as in `fit`: `predict`
  takes no `y`, and its `X` are the cells to predict.
- **The end of development is that of the training data.** It does not move
  with the start.
- **A given cell beyond the last lag of the model raises.** The model knows
  nothing about the development after that lag. Counting such an origin period
  as fully developed would hide a lag in another unit, and it would release a
  tail after one period, because a tail is one step from the last lag. Every
  later diagonal has such an origin period, its oldest one. It is given at the
  last lag, where only the tail is applied to its value. This is strict on
  purpose: an error can become a rule later, a silent rule cannot become an
  error.
- **No standard errors with `as_of`.** The formulas assume that the predicted
  cells are not part of the estimation, and would overstate the error. With
  `latest` they are available. They hold for cells that the factors are not
  estimated from, which the package cannot check.
- **Given cells bring the prior of Bornhuetter-Ferguson** ([§13]) in one
  more column of `latest`: the prior, or the exposure for `LossRatio` and
  `CapeCod`. This is how an origin period gets a prior that begins after the
  fit, e.g. the new year in a valuation during the year. The loss ratio stays
  the one of `fit`.
- **Internally, both resolve to one object** with the cells to start from. The
  `predict` methods and the hooks of the estimators only see this object. An
  estimator names the further columns that it takes from given cells.

*Open:*

- **Dates.** The package has integer periods only. `as_of` could take a date
  once origin periods can be dates.
- **A model without its training data** ([§16]) predicts with `latest`. It then
  has to store the four facts of the table above. Three methods of the base
  class are the only ones that read them from `cells_`.

## 8. Selection, weights and overrides

### 8.1 Three quantities, three roles

| Quantity | Role | Where it comes from |
|---|---|---|
| User weight $w_{i,j}$ | Selects or down-weights single links | `sample_weight`, default 1 |
| Exposure $e_{i,j}$ | What the increment is proportional to | The previous cumulative value for chain ladder, otherwise a column of `X` ([§13]) |
| Exponent $\alpha$ | How the variance depends on the exposure | Constructor parameter |

The weight in the least squares problem for the link ratio is the product
$w_{i,j} \, e_{i,j}^{\alpha}$.

**Why is the previous cumulative value not passed as `sample_weight`?** Passing it
explicitly would mirror a regression of link ratios with volume weights. It was
rejected for three reasons:

- **Future cells have weights too.** Their process variance depends on the
  predicted previous value. The model can only compute it if it knows the rule
  ($\alpha$), not if it was handed numbers for the training rows.
- **An exposure is more than a weight.** It defines the response (increment per
  exposure) and scales the prediction (rate times exposure). A different
  `sample_weight` with the same response only gives a differently weighted
  average of link ratios, which is still chain ladder.
- **The default must be the standard method.** `fit(X, y)` without weights gives
  volume-weighted chain ladder.

Fully explicit weights remain possible: `alpha=0` with `sample_weight=s` gives
$\hat f_j = \sum_i s_{i,j} F_{i,j} / \sum_i s_{i,j}$ for any $s$.

**Weights of future cells.** A weight is also the precision of a link ratio,
and future cells have a weight of 1. With weights other than 0 and 1, the
standard errors therefore depend on the scale of the weights: multiplying all
weights by 10 leaves the factors unchanged but not the standard errors. This is
documented. It matters most for explicit weights such as claim numbers
([§14]), where the right weight of a future cell is its predicted claim number.
*Open:* an interface to pass the weights of future cells. It is the same
question as the exposure of future cells ([§13]) and is to be solved with it,
at the latest with the meta-estimator of [§14].

### 8.2 Selection

**User weights are the canonical form of selection.** Excluded link ratios,
excluded origins and excluded calendar periods all reduce to weights $w_{i,j}$,
which are exactly what Mack (1999) uses.

- **Cell-level exclusions are data.** They are passed as `sample_weight`. The
  weight on row $(i, j)$ belongs to the link into that cell; the weight of the
  first lag of an origin is ignored. Because the weight sits on the row, it is
  label-based for free: it still refers to the same cell after the triangle has
  grown by a diagonal. In production, exclusions can live in a table that is
  joined to the data.
- **Rules are hyperparameters.** `last_n` is relative to the latest diagonal and
  can be tuned. Further rules, such as dropping the highest and lowest link
  ratio, can be added as parameters later.

### 8.3 Overrides

Overrides are given as a frame with the columns `dev` and `f`, plus the group
columns if factors differ by group, and optionally `sigma` and `se`:

```python
overrides = pl.DataFrame({"dev": [9, 10], "f": [1.010, 1.005]})
cl = rs.ChainLadder(factors=overrides).fit(X, y)
```

- Lags present in the frame replace the estimated or smoothed factor. Lags
  beyond the last observed lag extend the development and have to follow it
  without a gap.
- An overridden factor has the `sigma` and `se` of the frame and none
  otherwise, so standard errors are refused for the cells that need it. The
  estimated values describe the estimated factor, not the one that replaces
  it. To change a factor and keep them, pass the `factors_` of a fit without
  overrides with a changed `f`. Passing `se=0` declares a factor as known.
- **Applying a fitted pattern to other data** is the same mechanism: pass
  `other.factors_` as `factors`. This covers fitting on market data or on last
  quarter's triangle and applying the pattern to the current diagonal. Its
  `sigma` and `se` only carry over if the unit of the claims and `alpha` are
  the same, which the package cannot check. A tail in `other.factors_`
  together with the parameter `tail` is an error, as both would be applied.

## 9. Uncertainty

### 9.1 Mack's formulas

Standard errors use the recursion of Mack (1999):

$$
\operatorname{se}(\hat C_{i,j})^2 = \hat C_{i,j-1}^2
\left( \frac{\hat\sigma_j^2}{\hat C_{i,j-1}^{\alpha}} + \operatorname{se}(\hat f_j)^2 \right)
+ \operatorname{se}(\hat C_{i,j-1})^2 \, \hat f_j^2,
\qquad
\operatorname{se}(\hat f_j)^2 = \frac{\hat\sigma_j^2}{\sum_i w_{i,j} \, C_{i,j-1}^{\alpha}},
$$

starting with a standard error of zero at the latest observed cell. Future cells
have a user weight of 1. For totals over origins, the same recursion is run on
the sum, which accounts for the shared factors. For $\alpha = 1$ it equals the
closed formula of Mack (1993).

The recursion is preferred over the closed formula because it only needs `f`,
`sigma` and `se` per lag. It therefore also works for tail factors, overrides and
smoothed factors, and it yields a standard error for every future cell.

**Decision: the frames return the two parts of `std` as columns.** With
`return_std=True` they have `std`, `std_process` (the term of $\hat\sigma_j$) and
`std_parameter` (the term of $\operatorname{se}(\hat f_j)$), with
$\text{std}^2 = \text{std\_process}^2 + \text{std\_parameter}^2$. Columns were
preferred over a further parameter: the parts cost nothing to compute, and a
frame is easily reduced with `select`. `predict` returns `std` only, as it
returns arrays.

**Where no estimator exists, the choice is explicit:**

| Case | Behaviour |
|---|---|
| Lag with a single link ($n_j = 1$) | $\hat\sigma_j$ is extrapolated with the rule of Mack (1993). Other rules can be added as an option. |
| Tail factor | `sigma` and `se` must be given. Without them, point predictions work and `return_std=True` raises an error. Rules that are chosen by name can be added as an option. |
| Override | `sigma` and `se` from the override frame. Without them, point predictions work and `return_std=True` raises an error for the cells that need the factor, see [§8]. |
| Smoothed factor | `sigma` and `se` of the raw fit are carried over. This is an approximation and is documented as such. The bootstrap repeats the smoothing in every replicate and does not need it. |

### 9.2 Bootstrap

*Open.* The bootstrap complements Mack's formulas where they end: increments,
cash flows, quantiles, smoothed factors and general one-step models.

**Proposal:** a meta-estimator `Bootstrap(estimator, n_resamples, random_state)`
that resamples the standardised residuals of `links_`, refits clones of the
estimator and simulates the future cells forward, with a `scipy.stats`
distribution for the process noise (England & Verrall, 2006).

- **The target is the full predictive distribution**, because reserving needs
  quantiles.
- **`scipy.stats.bootstrap` is not sufficient.** It returns confidence intervals
  of a statistic and cannot include process noise, so the package needs its own
  resampling loop. `links_` exposes the residuals for users who want to call
  `scipy.stats.bootstrap` themselves.

## 10. Smoothing and tail

A **smoother** is a parameter object that maps the estimated factors of one
triangle to smoothed factors. With `group_by`, every group is smoothed
separately. A smoother holds no fitted state. What it estimates, such as a
penalty or the parameters of a curve, is returned to the estimator, which
stores it in `smoothing_`.

- `WhittakerHenderson(lamb=0.03, order=2, weights="volume", start_dev="auto")`
  wraps `scipy.signal.whittaker_henderson`.
  - `lamb` is a number or `"reml"`, which chooses the penalty per triangle by
    restricted maximum likelihood. REML needs a factor at every lag of the
    smoothed range, a number can bridge a lag without factor.
  - `weights="volume"` uses the column `volume` of `factors_`. The smoothed
    factors then preserve the volume-weighted sum of the factors.
  - `weights=None` smooths unweighted and gives every lag the same influence.
  - The weights are scaled to a mean of 1. Only the ratio of `lamb` and the
    weights matters, so a value of `lamb` then means the same for a small and
    for a large portfolio, which is needed to tune it across groups. It also
    avoids a numerical failure of the REML search with weights of many digits.
  - It handles non-monotone patterns, because it smooths the factors themselves
    and assumes no functional form.
- Parametric curves such as exponential decay or inverse power. They can also
  extrapolate beyond the last lag and therefore serve as tail estimators.
- `start_dev` restricts smoothing to later lags. `"auto"` starts after two
  origin periods, i.e. at the first lag plus `2 * origin_length`: lag 3 for
  yearly and lag 9 for quarterly lags of yearly origins. The estimator tells
  the smoother the first lag and `origin_length`.

*Decision:* the defaults of `WhittakerHenderson` follow two simulation studies
with backtests on real triangles (yearly lags; quarterly lags with up to 30
origin years, incurred triangles with factors below 1).

- Smoothing is for cash-flow timing and late factors. Ultimates gain a few
  percent of mean squared error at most, because a product of factors averages
  their noise.
- Smoothing all lags is harmful, most of all with quarterly lags: the factors
  have a kink after the first origin period. Hence the start after two.
- No rule for `lamb` is safe everywhere. REML and cross-validation over origin
  periods work with 20 or more factors and fail on 10 × 10 triangles, where
  they smooth real features away. `lamb=0.03` was the only tested value that
  was never notably worse than raw factors in either lag unit. REML stays an
  option.
- The factor scale with volume weights stays. $\log(f - 1)$ is biased and
  impossible below 1, weights of $1/\mathrm{se}^2$ are unstable, and monotone
  or convex constraints fail for incurred triangles.
- Not built: a penalty in the logarithm of the lag (best for quarterly lags,
  fails on small yearly triangles) and cross-validation of `lamb`.

*Open:* a default of `lamb` that depends on the unit of the lags, and whether
`ExponentialDecay` gets the same default start.

A **tail** is one additional development step from the last lag $J$ to ultimate.
It appears in `factors_` as lag $J + 1$ with `source = "tail"`.

- `tail=1.02` or `rs.Tail(1.02)` sets a factor for point predictions.
- `rs.Tail(1.02, se=0.01, sigma=50.0)` adds what Mack (1999) needs.
- A parametric curve estimates the tail from the fitted factors.

## 11. Model selection

Reserving methods and their options are selected by their prediction error on
held-out diagonals, as proposed by Balona & Richman (2020). The search itself is
`GridSearchCV` as it is. The package adds two pieces.

**`DiagonalSplit(n_splits, test_size=1)`** is a time series split by calendar
period. Every fold trains on all cells up to a diagonal and tests on the
following `test_size` diagonals.

- Test cells are restricted to what the training data can predict: the origin
  must be in the training data, and every lag from the one after its latest
  training cell up to the lag of the test cell must be the target of at least
  one training link of the same group. The cell of the oldest origin is
  therefore never tested. A group without any link in a training set is left
  out of that fold.
- With the values `y`, which scikit-learn passes to `split`, the same holds
  for what chain ladder cannot develop: only links from a positive value count
  for a factor, and an origin period whose latest training value is not
  positive is not tested. Every chain ladder model predicts zero for an origin
  period at zero. Such cells cannot rank the models, and no relative metric is
  defined for them. Without this rule, a single origin period without claims
  in a truncated triangle turns the score of all candidates into NaN.
- A cell whose value is unknown, i.e. null in `y`, stays in the test set as a
  row without value. The scorer leaves it out, and needs it to tell that the
  increment of the next cell is unknown as well: without the row, a previous
  value that is unknown looks like a previous cell that was not passed, which
  is an error. A training set leaves out the rows that `fit` refuses, i.e. a
  latest diagonal that is unknown altogether. They are rows without value of
  the test set instead. The scorers of scikit-learn fail on such rows, so the
  estimators have a `score` that leaves them out.
- Late lags are estimated from few links in the truncated triangles, and a
  single 10 × 10 triangle gives a noisy score. Cross-validation is most
  convincing across many groups.

**A scorer factory** covers the different notions of prediction error. They
reduce to four independent choices:

| Choice | Options |
|---|---|
| Test cells | All held-out cells, or only the latest known cell per origin |
| Scale | Cumulative or incremental |
| Aggregation | Per cell, per origin, or per group total (errors may offset) |
| Loss | Any scikit-learn metric |

- The scorer needs the keys at scoring time to aggregate. This is why `X` holds
  the keys.
- Absolute errors of the ultimate and of the reserve are identical, because the
  reserve is the ultimate minus a known value. They only differ for relative
  errors.
- In a backtest, "ultimate" means the latest known cumulative value, unless the
  origin is fully developed.
- Groups of different scale, e.g. claim numbers and claim amounts, need a
  relative loss or separate searches.

```python
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV

search = GridSearchCV(
    rs.ChainLadder(group_by=["company"], smoother=rs.WhittakerHenderson()),
    {"smoother__lamb": [0.03, 0.1, 1], "last_n": [None, 5]},
    cv=rs.DiagonalSplit(n_splits=3, group_by=["company"]),
    scoring=rs.make_scorer(mean_squared_error, cells="latest", by=["company"]),
).fit(X, y)
```

*Decision:* groups that end at different valuation dates need the parameter
`diagonals`. `"calendar"` makes every fold one valuation date for all groups,
so the latest folds test only some of the groups. `"group"` counts from the
latest diagonal of each group, like `last_n`. The default None raises for such
data and names both choices. A silent default would be wrong for one of the
two uses, and a warning would be shown in every fold of a search.

The splitter reads the key columns from `X` and never sees the estimator, so it
needs the column names again: `group_by` whenever the estimator has it, `origin`
and `dev` unless the default names are used. It validates `X` like `fit` does,
so several triangles without `group_by` are an error (duplicate cells). The
scorer takes the key columns from the estimator it scores, also through a
`Pipeline`. Giving them explicitly is only needed for other estimators, and a
contradiction with the estimator is an error.

`sample_weight` describes the link ratios in the estimation, so by default all
test cells count the same in scoring. `make_scorer(..., weighted=True)` passes
the weights of the test cells to the metric as well, mainly to keep cells out of
the backtest that are excluded from the estimation by a weight of 0. It is
restricted to the comparison cell by cell (`by=None`), because a weighted sum of
claims has no clear meaning. The scorer accepts `sample_weight` in both cases,
so scikit-learn does not warn about unused weights. With metadata routing, the
scorer requests the weights exactly if `weighted=True`.

## 12. Other one-step models

Chain ladder is one choice of one-step model. Two levels are distinguished,
because not every model supports every feature:

| Level | Examples | Supports |
|---|---|---|
| **Factor model**: one factor per lag | Chain ladder with any $\alpha$ | Overrides, smoothing, tail, Mack's formulas |
| **General one-step model** | Any scikit-learn regressor for the link ratio, with the lag and further columns of `X` as features | Recursion; uncertainty by bootstrap |

**Proposal:** a second estimator (working name `LinkRatioRegressor`) that fits any
scikit-learn regressor on the link frame, with the link ratio as target and
$w_{i,j} \, C_{i,j-1}^{\alpha}$ as sample weight. It shares data handling, recursion
and `predict_*` methods with `ChainLadder` through a common base class.

```python
model = rs.LinkRatioRegressor(
    make_pipeline(OneHotEncoder(), LinearRegression(fit_intercept=False)),
    features=["dev"],
)
```

- This example reproduces chain ladder exactly. Replacing the one-hot encoding by
  a spline makes smoothing part of the model instead of a post-processing step.
- The recursion gives the conditional mean as long as the predicted link ratio
  does not depend on the previous value or on a feature derived from it.
  Otherwise the feature itself has to be predicted, which needs simulation, see
  Delong, Lindholm & Wüthrich (2022).
- Keeping `ChainLadder` separate means that all of its parameters always work
  together. No parameter is valid only for some one-step models.

## 13. Other exposure measures

In the exposure view of [§3], chain ladder uses the previous cumulative value,
and thereby the last diagonal, as exposure. Any other measure of volume can take
its place: premium, number of policies, or claim numbers.

| Exposure | Method | Prediction |
|---|---|---|
| Previous cumulative value | Chain ladder | Recursive, because the exposure of a future cell is itself a prediction |
| Known column of `X`, e.g. premium | Additive method (incremental loss ratios) | Direct: every future increment is its rate times a known exposure |
| Prediction of another model, e.g. claim numbers | Frequency-severity ([§14]) | Direct, given the predictions of the first model |

**The exposure is a column of `X`.** This is the main reason why `X` may hold more
than the keys:

- `predict(X)` receives the exposure of the test rows the usual scikit-learn way.
- For the methods that create rows, an exposure that is constant per origin is
  taken from the training data. An exposure that varies by lag has to be
  supplied for the future cells. The interface for this is *open*.

**Proposal:** the internal functions for estimation and standard errors take the
exposure as an argument from the first version, with the previous cumulative
value as the only caller. A public estimator for known exposures (working name
`ExposureMethod`) follows on the same base class as `ChainLadder`, without a
redesign.

### 13.1 Methods with a prior

Bornhuetter-Ferguson takes the level of an origin period from a prior $\mu_i$
and only the development pattern from the triangle. With the share developed
$z_i$ that follows from the factors, the ultimate is
$C_{i,\text{latest}} + (1 - z_i) \mu_i$. In practice, the pattern is that of a
chain ladder model that is calibrated anyway, and the method is one of several
candidates per origin period.

| Option | Pro | Con |
|---|---|---|
| Sibling class with the parameters of `ChainLadder` plus a prior | Flat parameters | The pattern is specified and fitted twice and can drift apart; every further pattern estimator needs a twin |
| **Meta-estimator** `BornhuetterFerguson(estimator, prior=...)` | The calibration is stated once; one fit gives both predictions; any estimator with `factors_` can be wrapped | Nested parameters such as `estimator__last_n` |
| Prior as argument of `predict_ultimate` | No new class | No place for the audit trail, for Cape Cod or for standard errors; no backtest |

**Decisions:**

- **Meta-estimator.** `fit` fits a copy of the wrapped estimator and passes
  `sample_weight` on. The copy is the attribute `estimator_`. The key columns
  are those of the wrapped estimator.
- **One parameter `prior` in three forms:** a frame per origin period, like
  `factors`, or the parameter objects `LossRatio` (exposure times a given loss
  ratio) and `CapeCod` (exposure times an estimated loss ratio). The exposure is
  a column of `X` with one value per origin period. `prior_` is the audit trail.
- **Benktander is the parameter `n_iter`,** not a class: it is the same formula
  applied twice.
- **No prior, no prediction.** Origin periods without a prior are left out, and
  the total and the cash flow of their triangle raise. A fallback to chain
  ladder would hide a prior that is missing by mistake, and it would be a
  second way to select results.
- **The wrapped estimator has a small contract:** its key columns, `latest_`,
  `cells_`, its development pattern, and a fit without the warnings about its
  own projection. These are methods of the base class.
- **`fit` always fits a copy of the wrapped estimator.** A fitted one is not
  reused, also not as a `FrozenEstimator` of scikit-learn: a backtest truncates
  the triangle, and a frozen pattern would bring the factors of the diagonals
  under test into every split. A pattern is fixed on purpose with `factors`.
- **The level comes from outside, the pattern from the model.** All methods of
  this kind share one projection, which spreads a given amount over the future
  lags. It also serves a selected ultimate.

*Open:*

- **Standard errors.** Mack (2008) needs a prior for every origin period, its
  standard error by judgement, and estimates the pattern differently.
- **Selection of results.** The ultimate per origin period is chosen among
  methods and among paid and incurred claims, or as a weighted mean of them.
  Proposed: a frame of weights per origin period and method, and an estimator
  that develops the selected ultimates with a given pattern.
- **Valuation during the year.** With annual origin periods and shorter lags,
  the prediction of the current year is a forecast of the full year (Dahms,
  2018). Proposed: a step after the selection that splits it into the claims
  that have occurred and the rest of the year, given the earned share.

## 14. Several measures

### 14.1 Independent measures

**Independent measures work with `group_by` from the first version.** Claim
numbers and claim amounts, or paid and incurred claims, are stacked into one
long frame with a column that names the measure:

```python
long = df.unpivot(
    on=["count", "amount"], index=["origin", "dev"], variable_name="measure"
)
cl = rs.ChainLadder(group_by=["measure"]).fit(
    long.select("measure", "origin", "dev"), long["value"]
)
```

- Each measure is an independent triangle with its own factors.
- All groups share the hyperparameters of the estimator. Measures that need
  different settings need separate estimators.
- Derived quantities, e.g. the average claim size as ultimate amount divided by
  ultimate claim number, are computed from the output with a pivot. They have no
  analytic standard error, because the dependence between the measures is not
  modelled.

This projects numbers and amounts side by side. Neither projection uses the
other.

### 14.2 Frequency-severity

A frequency-severity model consists of two models in sequence. The second one
takes the predictions of the first one as input.

**Step 1: claim numbers.** Any estimator of the package is fitted on the claim
numbers $N_{i,j}$:

- chain ladder on the triangle of claim numbers, or
- a model of the claim frequency, i.e. claim numbers with a known volume such as
  the number of policies as exposure ([§13]).

Its predictions give the claim number of every cell: observed up to the latest
diagonal, predicted after it.

**Step 2: average claim size, given the claim numbers.** There are two variants.
They differ in what the origins share:

| Variant | Origins share | An origin's own amounts | Prediction |
|---|---|---|---|
| **A. Average claim size per lag** | The level of the average claim size at every lag | Do not enter its prediction | Direct |
| **B. Development of the average claim size** | Only the development from lag to lag | Set its level | Recursive |

This is the same distinction as between the additive method and chain ladder in
[§13].

#### Variant A: average claim size per lag

The claim number is the exposure $e_{i,j}$ of the claim amount. With the
incremental amount $\Delta C_{i,j}$, this is the model of [§13]:

$$
E[\Delta C_{i,j} \mid e_{i,j}] = s_j \, e_{i,j}, \qquad
\hat s_j = \frac{\sum_i w_{i,j} \, e_{i,j}^{\alpha} \, (\Delta C_{i,j} / e_{i,j})}{\sum_i w_{i,j} \, e_{i,j}^{\alpha}} .
$$

- The target $\Delta C_{i,j} / e_{i,j}$ is the average claim size of a cell, and $s_j$
  is the average claim size at lag $j$, the same for all origins.
- For $\alpha = 1$, $\hat s_j$ is the total amount divided by the total claim
  number. The claim numbers are the weights, as in a severity model in pricing.
- The exposure comes from step 1. It is the observed claim number where one
  exists and the predicted one otherwise.
- A future amount is predicted directly as $\hat s_j \, \hat e_{i,j}$. No
  recursion is needed in step 2.

Which claim number serves as exposure is a modelling choice:

| Exposure $e_{i,j}$ | Meaning of $s_j$ | Predicted claim numbers enter |
|---|---|---|
| Ultimate claim number of origin $i$ | Amount at lag $j$ per claim of the origin. $\sum_j s_j$ is the average ultimate claim size. | Estimation and prediction: the ultimate claim number is a prediction for every origin that is not fully developed |
| Claim number of the cell $(i, j)$, e.g. claims closed in the period | Amount per such claim | Prediction only: the training cells have observed claim numbers |

With the ultimate claim number as exposure, the two steps look like this. `df`
holds the columns `origin`, `dev`, `count` and `amount`, and `ExposureMethod` is
the working name of the estimator of [§13]:

```python
keys = ["origin", "dev"]

# Step 1: claim numbers
numbers = rs.ChainLadder().fit(df.select(keys), df["count"])
ultimate = numbers.predict_ultimate().select("origin", claims="ultimate")

# Step 2: average claim size, given the predicted claim numbers
df = df.join(ultimate, on="origin")
severity = rs.ExposureMethod(exposure="claims").fit(
    df.select(keys + ["claims"]), df["amount"]
)
severity.predict_ultimate()
```

#### Variant B: development of the average claim size

The cumulative average claim size $S_{i,j} = C_{i,j} / N_{i,j}$ is a triangle of
its own and is developed with chain ladder:

$$
E[S_{i,j} \mid S_{i,j-1}] = g_j \, S_{i,j-1}, \qquad
\hat C_{i,J} = \hat S_{i,J} \, \hat N_{i,J} .
$$

- Every origin keeps its own level of the average claim size. Only the factors
  $g_j$ are shared. The prediction starts from the latest observed average claim
  size of the origin and is recursive.
- **It is not a special case of variant A.** In terms of amounts, the link ratio
  of the amounts is $g_j$ times the link ratio of the claim numbers. Variant B
  is therefore chain ladder on the amounts, corrected for the development of
  the claim numbers. No choice of a claim number as exposure in variant A gives
  this model.
- **It needs claim numbers that develop**, e.g. reported or closed claims. With a
  number that is constant over the lags, such as the ultimate claim number, the
  numbers cancel and variant B is plain chain ladder on the amounts.
- **It needs no new estimator**: chain ladder on the average claim size,
  multiplied by the predicted claim numbers.
- The natural weight of a link is the claim number, not the previous average
  claim size. This is the case of fully explicit weights of [§8]: `alpha=0`
  with the claim numbers as `sample_weight`. The standard errors of the average
  claim size then depend on the scale of the claim numbers, as future cells
  have a weight of 1 ([§8]).

```python
numbers = rs.ChainLadder().fit(df.select(keys), df["count"])
size = rs.ChainLadder(alpha=0).fit(
    df.select(keys), df["amount"] / df["count"], sample_weight=df["count"]
)
ultimate_amount = (
    numbers.predict_ultimate()
    .join(size.predict_ultimate(), on="origin", suffix="_size")
    .select("origin", amount=pl.col("ultimate") * pl.col("ultimate_size"))
)
```

In both variants the ultimate amount combines two predictions, so there is no
analytic standard error for it.

**Proposal: a meta-estimator** `FrequencySeverity(frequency, severity, numbers)`
wraps both steps for either variant, with `numbers` naming the column of `X` that
holds the observed claim numbers and `y` holding the amounts. `fit` runs step 1,
takes the claim number of every cell from it and runs step 2. `predict` chains
the two models in the same way. It is more than a convenience:

- **Backtests and grid search.** In every fold, step 1 has to be refitted on the
  training cells of that fold, and the claim numbers of the held-out cells must
  not be used. Only an estimator that contains both steps can guarantee this.
  Its nested parameters, e.g. `frequency__last_n`, can be tuned.
- **Uncertainty.** A bootstrap of the meta-estimator resamples both steps and so
  gives the uncertainty of the amounts that the single steps cannot give.
- **Future cells.** It supplies the exposure and the weights of the cells that
  the `predict_*` methods create, also when they vary by lag.

For variant A, the meta-estimator needs the estimator for known exposures and
comes after it.

### 14.3 IBNR-RBNS

IBNR-RBNS models split the reserve into claims that are reported but not
settled and claims that are not yet reported. They need a second view of the
data, e.g. triangles by reporting period, or claim numbers next to payments as
in the double chain ladder of Martínez-Miranda, Nielsen & Verrall (2012). In
long format these are further frames or groups. The same two tools apply:
`group_by` for the independent parts and exposure columns for the dependent
ones. The detailed design is *open*.

## 15. Diagnostics

**Principle: frames first, plots second.** Every diagnostic is a tidy polars
frame that is available from the fitted model or from a helper function. Plot
functions are a thin layer on these frames, and the plotting library is an
optional dependency. Users can therefore always plot with their own tools.

| Diagnostic | Frame | Needs a fitted model |
|---|---|---|
| Triangle, link ratios per lag | `to_wide`, `link_ratios` | No |
| Factors: raw, smoothed, final | `factors_` | Yes |
| Link ratios against the fitted factor | `links_`, `factors_` | Yes |
| Standardised residuals by origin, lag and calendar period | `links_` | Yes |
| Development with prediction bands | `predict_development(return_std=True)` | Yes |
| Actual versus expected on held-out diagonals | `backtest(estimator, X, y, cv)` | No |

- **Residual plots check the model assumptions**: a trend by calendar period or by
  origin contradicts the chain ladder model. Formal tests can be added later.
- **`backtest` replaces `cross_val_predict`**, which does not work with diagonal
  splits. It refits the estimator per fold and returns one row per held-out
  cell with keys, fold, actual value and prediction. Unlike `cross_val_predict`
  it allows a cell to be predicted in several folds, i.e. from several
  valuation dates. It is not needed for the first version.
- Diagnostics that need no model are helper functions ([§17]). The others take
  the fitted estimator as argument.

*Open:* the plotting library (matplotlib, plotly, or both) and the style of the
plot API. Candidates are display classes with `from_estimator` as in
scikit-learn, and plain `plot_*` functions with an `ax` argument and a globally
selected backend as in
[model-diagnostics](https://github.com/lorentzenchr/model-diagnostics).

## 16. Persistence

The fitted state of `ChainLadder` consists of parameters and a few tables. This
is kept as a rule for all estimators of the package:

**Fitted attributes are only scalars, strings and polars frames.** No callables
and no package-specific classes. This keeps every option below available.

| Option | Assessment for this package |
|---|---|
| pickle, joblib | Works for free with `BaseEstimator`. Executes arbitrary code on loading, so it does not meet requirement 14. |
| skops | Loads only types that are explicitly trusted. In the prototype, skops 0.16 round-tripped a fitted estimator after trusting the estimator class and the polars frame type; loading the frames is then delegated to polars. The natural choice for estimators that wrap arbitrary scikit-learn regressors ([§12]). |
| safetensors | Stores numeric arrays with string metadata. The state here is tables with keys of mixed types, so every frame would have to be encoded by hand. Poor fit. |
| msgspec | Typed and validated encoding of the parameters to JSON or MessagePack. The frames still need a table format, so it only covers the parameters. These are a handful of scalars and strings, which Python's `json` module can write and read, and which the constructors validate on loading. Its strengths, speed and schema validation, add little here, at the price of one more dependency. |
| JSON plus Parquet | Parameters and class name as JSON, every frame as Parquet, in one directory or archive. Data only, no new dependency, and the factors stay readable for other tools and for auditors. The package has to maintain the format and its versions. |

Three points guide the choice:

- **Safety is the main issue.** A saved model is passed between people and
  systems, and loading it must not be able to run code. This rules out pickle
  for anything but short-lived files of one's own.
- **Human-readable formats have their appeal.** What can be read can be
  reviewed before it is loaded, compared between two valuations, and audited
  without the package. The parameters and the factors are small enough for
  that.
- **The stored training data is a problem.** A persisted model contains the
  training triangle ([§5]). It therefore is as confidential as the claims data,
  cannot be passed on without it, and falls under the same rules for retention
  and deletion. A format could store the data apart from the model, or only
  what prediction needs: the parameters, `factors_` and `latest_`.

**A format version.** A format of the package's own should carry a version
number that is independent of the version of the package, as the storage format
of DuckDB does. Every release then states which format versions it reads and
which one it writes, and loading a file of an unknown version fails with a
clear message instead of a wrong result.

**Proposal:** keep the rule above now and choose the format after the first
release. Only skops was tried in the prototype.

## 17. Helper functions

| Function | Purpose |
|---|---|
| `validate_triangle(df, ...)` | Raise early on duplicate cells, nulls in the key columns, non-integer or non-consecutive lags, origins that end before the latest diagonal, and unknown values after the latest known diagonal |
| `triangle_summary(df, ...)` | One row per triangle with its size and what is wrong with it, to find the triangles that cannot be fitted among many |
| `to_wide(df, ...)` / `to_long(df, ...)` | Display as a triangle, and read triangles from spreadsheets |
| `link_ratios(df, ...)` | Add previous value and link ratio per row |
| `to_cumulative(df, ...)` / `to_incremental(df, ...)` | Convert between incremental and cumulative claims |
| `development_lag(...)`, `calendar_period(...)` | Derive integer lags and calendar positions from date columns (planned) |
| `aggregate_claims(df, ...)` | Aggregate individual claim transactions to a long triangle (planned) |
| `datasets.load_*()` | Reference triangles from the literature |

`fit` runs the same validation as `validate_triangle`.

## 18. Granularity and groups

**The model needs no calendar.** Fitting and recursion only need the previous cell
of the same origin, and the latest diagonal is the maximum observed lag per
origin. Mixed granularity therefore works by construction.

Contract for the key columns:

- `dev` is an integer development lag, counted in development periods. Within an
  origin the lags are consecutive; gaps are an error. The first lag may be 0 or
  1, and origins may start at different lags.
- `origin` is an integer index of the origin period, e.g. the accident year.
  It is consecutive: the next period is 1 higher. Dates are converted at the
  boundary with helper functions.
- Within a group, all origins are observed up to the latest diagonal, unless
  they have reached the last development lag. Missing rows and period codes such
  as 20244 and 20251 violate this and are an error in `fit`, in
  `validate_triangle` and in `DiagonalSplit`.
- Key columns must not use the names of output columns, nor names that start
  with an underscore, which are used internally.
- `origin_length` is the number of development periods per origin period: 1 for
  annual origins with annual development, 4 for annual origins with quarterly
  development.

Only four features need the calendar position of a cell: the check of the
latest diagonal, `last_n`, the column `calendar` of `predict_development` and
`predict_cashflow`, and `DiagonalSplit`. It is defined as
`origin * origin_length + dev - first_dev`, in units of development periods.

**Groups.** `group_by` names the columns that identify independent triangles, e.g.
company, line of business or measure ([§14]). Factors are estimated per group,
in one polars query for all groups. All output frames carry the group columns.

**Edge cases** fail loudly instead of being repaired silently. The list is
long, so it is folded:

??? note "Edge cases and how they are handled"

    - a previous value that is negative: error that names the cells, unless their
      weight is 0 or the factor of the lag is given by `factors`;
    - a previous value of zero: a link from zero to zero is not used. For
      a link from zero to another value, the factor is the limit of a previous
      value that tends to zero: the link enters it for $\alpha = 1$, has no
      influence for $\alpha > 1$, and is an error for $\alpha < 1$, where the limit
      is infinite. $\hat\sigma_j$ has no finite limit for $\alpha < 2$, so it
      follows a rule: the link enters it only for $\alpha = 2$, where the variance
      of the model does not depend on the previous value. `fit` warns and names the
      cells, because the standard errors do not reflect claims that emerge from
      zero, and because for $\alpha > 1$ the claims that follow a zero are not in
      the factor. Three alternatives were rejected. An error for every such link,
      as in version 0.1, leaves the user no choice but to exclude it. Excluding it
      leaves the claims that follow a zero out of the factor. A small constant in
      place of the zero, as in Richman & Wüthrich (2026), gives the limit of the
      factor up to an arbitrary number, makes $\hat\sigma_j$ depend on this number
      without bound, and is only needed where no closed form exists ([§12]). For
      $\alpha > 2$, the link is left out of $\hat\sigma_j$ although the limit
      would count it as a link without error: the conservative choice;
    - a rounding error of zero: zero. Cumulative claims are sums of amounts that
      may cancel, which leaves values like 5.6e-17 in floating point arithmetic.
      As the start of a link they inflate $\hat\sigma_j$ without bound. The dtype
      tells what a rounding error is: a value of `y` counts as zero if its absolute
      value is at most 100 times the machine epsilon of its dtype, relative to the
      largest absolute value of its group. Sums that cancel are a few epsilons off,
      and no real amount is that small relative to the triangle: the limit is
      2.2e-14 for Float64 and 1.2e-5 for Float32. Integer and decimal dtypes are
      exact, so there only zero is zero. The limit is relative, so the unit of the
      data does not matter, and it is no parameter;
    - a value of null in `y`: the value of the cell is unknown. The rows keep
      defining the shape of the triangle, and the values say what is known. A link
      needs both of its values, so the links into and out of the cell are left
      out. This is not a weight of 0, which belongs to one link and keeps the
      value. An origin period is projected from its latest known value, which is
      what `latest_` holds, and the reserve is the ultimate minus this value, so
      that latest value plus reserve stays the ultimate. A cell before it is not
      predicted: the forward projection would ignore the later values of the
      origin period, and a number can be added later, but not changed. The end
      of development follows from the rows, so an unknown value at the last lag
      does not end it earlier. `fit` warns and names the cells, because a null
      from a join or pivot mostly stands for a period without claims. Three
      cases raise: a null after the latest diagonal with a known value of its
      group, which is what the future cells of an unpivoted wide triangle look
      like; an origin period without any known value; and NaN, which is the
      result of an invalid computation and only looks like a missing value. A
      missing row stays an error, so null is the only way to declare a value as
      unknown. For the same reason, `to_cumulative` refuses a null increment, and
      `to_incremental` returns null for the two increments next to an unknown
      value instead of taking it as zero;
    - the dtype of `y`: the estimation runs in Float64, whatever the dtype. A
      decimal `y` is exact and stays as it is in `cells_` and `latest_`, and so in
      the column `latest` of `predict_ultimate`: the observed claims and their
      totals agree with the ledger. Predicted values are Float64. Float32 is
      converted and discouraged in the documentation: it has no advantage for
      data as small as a triangle;
    - a lag without any link with positive weight that starts from a positive
      value: no factor, and an error when a
      prediction needs it. The end of development is the later of the last lag of
      the training cells and the last lag with a factor, so this includes the last
      lags.
      `predict(X)` only fails for the cells of `X` that need the missing factor,
      the methods without `X` fail if any origin needs it;
    - a group without any factor at all: error in `fit`, because every prediction
      would silently equal the latest observed value. `triangle_summary` lists such
      groups beforehand, with `n_factors` of 0;
    - a latest value that is zero or negative: warning in `fit`. Chain ladder
      develops it by multiplication, so the ultimate is zero or negative. Its
      standard error is NaN, because the variance of the model says nothing about
      it. The standard error of the total of a group leaves out the origin periods
      at zero, as their ultimate adds nothing to the total either. A NaN there
      would deny the total to every triangle with a young origin period without
      claims. Below zero, the total stays NaN. A parameter can later offer other
      choices;
    - key columns of `X` at prediction time, or of `factors`, with another type
      than in the training data: converted only between integer types and between
      string types, an error otherwise. A group 1.7 is not the group 1;
    - an origin in `X` at prediction time that was not in the training data: error;
    - a cell of `latest` before the first or beyond the last development lag of
      the model: error ([§7]).

*Open:* consider a parameter that states the expected last lag. Today the end
of development is derived from the data, as the later of the last lag of the
training cells and the last lag with a factor. Stating it would make the end explicit, would
tell whether a young triangle is fully developed, and would detect an old
origin period whose latest cells are missing, which the rule of the latest
diagonal cannot see.

## 19. Dependencies

| Package | Lower bound | Needed for |
|---|---|---|
| polars | 2.0 | Everything |
| scipy | 1.18 | `scipy.signal.whittaker_henderson`, distributions for the bootstrap |
| scikit-learn | 1.8 | `BaseEstimator`, `clone`, model selection |
| numpy | 2.1.3 | Arrays returned by `predict` |
| Plotting library | optional | Plots, see [§15] |

## 20. Open questions

1. **Order of the extensions.** Bootstrap, general one-step models ([§12]) and
   known exposures ([§13]), in an order still to be set.
2. **Bootstrap.** Proposed: a meta-estimator for the full predictive
   distribution, see [§9].
3. **Date-typed origins.** Proposed: integers in the core and helpers at the
   boundary. Accepting dates directly is more convenient but needs a second
   parameter for the period length.
4. **Exposure and weights of future cells** when they vary by lag, see [§8]
   and [§13].
5. **IBNR-RBNS models**, see [§14].
6. **Plotting library and plot API**, see [§15].
7. **Persistence format** and its version, see [§16].
8. **A parameter for the expected last lag**, see [§18].
9. **Standard errors of Bornhuetter-Ferguson, selection of results and the
   split of the current origin period**, see [§13].

## 21. Out of scope for now

- Joint models of several measures, e.g. Munich chain ladder for paid and
  incurred claims.
- One-year risk (Merz-Wüthrich).
- Dependence between triangles, and therefore standard errors of totals across
  groups.
- Individual claims reserving. The package starts from aggregated cells.

## 22. Implementation status

Version 0.1 implements:

| Section | Implemented | Not yet |
|---|---|---|
| [§4], [§17] | Long frames; `validate_triangle`, `triangle_summary`, `to_wide`, `to_long`, `to_cumulative`, `to_incremental`, `link_ratios`; two data sets | Helpers for dates and for individual claims |
| [§5]–[§8] | `ChainLadder` with `alpha`, `last_n`, `sample_weight`, `group_by`, `origin_length`, overrides; all `predict_*` methods | |
| [§9] | Standard errors of Mack (1993, 1999), per origin and total, split into process and parameter error | Bootstrap |
| [§10] | `WhittakerHenderson`, `ExponentialDecay`, `Tail` with a number or a curve | Other curves, e.g. inverse power |
| [§11] | `DiagonalSplit`, `make_scorer` | A `backtest` function that returns predictions |
| [§12]–[§14] | Several measures through `group_by`; frequency-severity variant B by hand | `LinkRatioRegressor`, `ExposureMethod`, `FrequencySeverity` |
| [§15], [§16] | `links_` with standardised residuals; pickle | Diagnostic functions and plots; a persistence format |

Version 0.2 adds `BornhuetterFerguson` with the priors `LossRatio` and
`CapeCod` ([§13]), predictions that start from other cells than the latest
ones ([§7]), cumulative claims of zero in `ChainLadder`, and two more data
sets, one of them with premium and prior.

The code is laid out for the extensions:

- `_factors.py` estimates rates per exposure and knows nothing about chain
  ladder. `ChainLadder.fit` only sets the exposure to the previous cumulative
  value ([§13]).
- `_base.py` holds input validation, the stored cells and all `predict_*`
  methods. A new estimator implements `fit` and one method that projects the
  latest cells ([§12]).
- `_pattern.py` holds the steps smooth, override and tail as functions of the
  frame of factors.
- `_projection.py` holds the two projections: the recursion of chain ladder
  with its standard errors, and the direct one for a level from outside the
  triangle ([§13]).

## References

- Balona, C., Richman, R. (2020). The actuary and IBNR techniques: a machine
  learning approach. SSRN working paper.
- Dahms, R. (2018). Chain-ladder method and midyear loss reserving. *ASTIN
  Bulletin* 48(1), 3-24.
- Delong, Ł., Lindholm, M., Wüthrich, M. V. (2022). Collective reserving using
  individual claims data. *Scandinavian Actuarial Journal* 2022(1), 1-28.
- England, P. D., Verrall, R. J. (2006). Predictive distributions of outstanding
  liabilities in general insurance. *Annals of Actuarial Science* 1(2), 221-270.
- Lorentzen, C. (2026). [When chain-ladder factors misbehave: smoothing reserves
  with polars and Whittaker-Henderson](https://lorentzen.ch/index.php/2026/09/21/when-chain-ladder-factors-misbehave-smoothing-reserves-with-polars-and-whittaker-henderson/).
- Mack, T. (1993). Distribution-free calculation of the standard error of chain
  ladder reserve estimates. *ASTIN Bulletin* 23(2), 213-225.
- Mack, T. (1999). The standard error of chain ladder reserve estimates: recursive
  calculation and inclusion of a tail factor. *ASTIN Bulletin* 29(2), 361-366.
- Mack, T. (2008). The prediction error of Bornhuetter/Ferguson. *ASTIN Bulletin*
  38(1), 87-103.
- Martínez-Miranda, M. D., Nielsen, J. P., Verrall, R. (2012). Double chain
  ladder. *ASTIN Bulletin* 42(1), 59-76.
- Richman, R., Wüthrich, M. V. (2026). One-shot individual claims reserving.
  [arXiv:2603.11660](https://arxiv.org/abs/2603.11660).

[§3]: #3-the-model
[§4]: #4-data-container
[§5]: #5-the-estimator-contract
[§6]: #6-model-composition
[§7]: #7-prediction
[§8]: #8-selection-weights-and-overrides
[§9]: #9-uncertainty
[§10]: #10-smoothing-and-tail
[§11]: #11-model-selection
[§12]: #12-other-one-step-models
[§13]: #13-other-exposure-measures
[§14]: #14-several-measures
[§15]: #15-diagnostics
[§16]: #16-persistence
[§17]: #17-helper-functions
[§18]: #18-granularity-and-groups
[§19]: #19-dependencies
[§20]: #20-open-questions
[§22]: #22-implementation-status
