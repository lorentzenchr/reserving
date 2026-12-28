# reserving

Claims reserving for non-life insurance in Python: chain ladder with the standard
errors of Mack, built on [polars](https://pola.rs) and
[scikit-learn](https://scikit-learn.org).

- **Triangles are long polars frames** with one row per cell. There is no triangle
  class to learn, and many triangles are just more rows.
- **Estimators follow scikit-learn.** `ChainLadder` has `fit` and `predict`, can be
  cloned and tuned with `GridSearchCV`, and is configured by parameters only.
- **Every step is visible.** The fitted model shows each development factor as
  estimated, as smoothed and as finally used, with the reason for the difference.
- **Results are reproducible.** The tests reproduce the tables of Mack (1993, 1999)
  to the printed digits, and `MackChainLadder` of the R package ChainLadder with
  `est.sigma="Mack"` to 10 significant digits.

## Installation

```
pip install reserving
```

## Example

```python
import reserving as rs
from reserving.datasets import load_taylor_ashe

df = load_taylor_ashe()  # columns: origin, dev, claims
cl = rs.ChainLadder().fit(df.select("origin", "dev"), df["claims"])

cl.factors_  # development factors with sigma and standard error
cl.predict_ultimate(return_std=True)  # ultimate, reserve and standard error per origin
cl.predict_ultimate(total=True, return_std=True)  # ... and in total
cl.predict_development()  # the completed triangle
cl.predict_cashflow()  # future payments per calendar period
```

More options, all of them parameters of `ChainLadder`:

```python
cl = rs.ChainLadder(
    group_by="lob",  # many triangles in one frame
    last_n=5,  # only the latest 5 diagonals
    smoother=rs.WhittakerHenderson(),  # smooth the factors
    tail=rs.Tail(1.05, se=0.02, sigma=71.0),  # tail factor with its uncertainty
)
```

Model selection by backtesting works with `GridSearchCV` of scikit-learn, see
`rs.DiagonalSplit` and `rs.make_scorer`.

## Scope

The package is young. Version 0.1 contains chain ladder and what belongs to it.

- Standard errors are those of Mack: they measure the uncertainty of the
  ultimate over the whole remaining development, not the one-year risk.
- The reserve is the ultimate minus the latest observed value. For paid claims
  this is the total outstanding amount, for incurred claims the IBNR reserve.
- Triangles in one frame are independent of each other. There are no totals
  across triangles and no joint models of paid and incurred claims.
- Methods with an exposure, such as Bornhuetter-Ferguson, and the bootstrap are
  planned, see the API design.

## Documentation

The documentation is at <https://lorentzenchr.github.io/reserving/>:

- [Tutorial](https://lorentzenchr.github.io/reserving/tutorial/): a first
  reserve, step by step.
- How-to guides for single tasks, e.g. many triangles at once or model
  selection.
- Explanation: the model, what smoothing can and cannot do, and the
  [design of the API](https://lorentzenchr.github.io/reserving/explanation/api_design/)
  with what is planned.
- [API reference](https://lorentzenchr.github.io/reserving/api/) and
  [release notes](https://lorentzenchr.github.io/reserving/release_notes/).

`pixi run docs` serves it locally.

## Development

Development environments and tasks are managed with [pixi](https://pixi.sh):

```
pixi run test
```

See [CONTRIBUTING.md](https://github.com/lorentzenchr/reserving/blob/main/CONTRIBUTING.md) for the developer guide, including how to
make a release.
