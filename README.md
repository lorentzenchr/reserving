# reserving

| | |
| --- | --- |
| CI/CD | [![CI](https://github.com/lorentzenchr/reserving/actions/workflows/ci.yml/badge.svg)](https://github.com/lorentzenchr/reserving/actions/workflows/ci.yml) [![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/lorentzenchr/reserving/badge)](https://scorecard.dev/viewer/?uri=github.com/lorentzenchr/reserving) |
| Docs | [![Docs](https://github.com/lorentzenchr/reserving/actions/workflows/docs.yml/badge.svg)](https://lorentzenchr.github.io/reserving/) |
| Package | [![PyPI - Version](https://img.shields.io/pypi/v/reserving.svg?logo=pypi&label=PyPI&logoColor=gold)](https://pypi.org/project/reserving/) [![PyPI - Downloads](https://img.shields.io/pypi/dm/reserving.svg?color=blue&label=Downloads&logo=pypi&logoColor=gold)](https://pypi.org/project/reserving/) [![PyPI - Python Version](https://img.shields.io/pypi/pyversions/reserving.svg?logo=python&label=Python&logoColor=gold)](https://pypi.org/project/reserving/) |
| Meta | [![Pixi](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/prefix-dev/pixi/main/assets/badge/v0.json)](https://pixi.sh) [![Hatch project](https://img.shields.io/badge/%F0%9F%A5%9A-Hatch-4051b5.svg)](https://github.com/pypa/hatch) [![linting - Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) [![types - Mypy](https://img.shields.io/badge/types-Mypy-blue.svg)](https://github.com/python/mypy) [![License - MIT](https://img.shields.io/badge/license-MIT-9400d3.svg)](https://spdx.org/licenses/MIT.html) |

Claims reserving for non-life insurance in Python: chain ladder with the standard
errors of Mack, Bornhuetter-Ferguson, Benktander and Cape Cod, built on
[polars](https://pola.rs) and [scikit-learn](https://scikit-learn.org).

- **Triangles are long polars frames** with one row per cell. There is no triangle
  class to learn, and many triangles are just more rows.
- **Estimators follow scikit-learn.** `ChainLadder` has `fit` and `predict`, can be
  cloned and tuned with `GridSearchCV`, and is configured by parameters only.
- **A calibrated model is reused.** `BornhuetterFerguson` wraps a `ChainLadder`
  and adds a prior per origin period, so one fit gives both predictions. The
  fitted factors can be applied to another diagonal, e.g. that of the next
  quarter, without fitting again.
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

Bornhuetter-Ferguson uses the development pattern of a chain ladder model and a
prior of the ultimate claims: a frame per origin period, a premium times a loss
ratio, or the Cape Cod estimate.

```python
from reserving.datasets import load_wuthrich_merz

df = load_wuthrich_merz()  # columns: origin, dev, claims, premium, prior
bf = rs.BornhuetterFerguson(rs.ChainLadder(), prior=rs.CapeCod(exposure="premium"))
bf.fit(df.select("origin", "dev", "premium"), df["claims"])

bf.prior_  # premium, estimated loss ratio, prior and share developed per origin
bf.predict_ultimate()  # Bornhuetter-Ferguson
bf.estimator_.predict_ultimate()  # chain ladder with the same development pattern
```

Model selection by backtesting works with `GridSearchCV` of scikit-learn, see
`rs.DiagonalSplit` and `rs.make_scorer`.

## Scope

The package is young. It contains chain ladder and what belongs to it, and
from version 0.2 on the methods with a prior.

- Standard errors are those of Mack, with their split into process and
  parameter error: they measure the uncertainty of the ultimate over the whole
  remaining development, not the one-year risk.
- The reserve is the ultimate minus the latest observed value. For paid claims
  this is the total outstanding amount, for incurred claims the IBNR reserve.
- Triangles in one frame are independent of each other. There are no totals
  across triangles and no joint models of paid and incurred claims.
- Bornhuetter-Ferguson, Benktander and Cape Cod give point predictions. Their
  standard errors are not available yet.
- The selection of results across methods, e.g. per origin period among chain
  ladder and Bornhuetter-Ferguson on paid and incurred claims, is done with
  polars for now.
- A helper for this selection and the bootstrap are planned, see the API design.

## Documentation

The documentation is at <https://lorentzenchr.github.io/reserving/>. This
address shows the
[latest release](https://lorentzenchr.github.io/reserving/stable/). The
[development version](https://lorentzenchr.github.io/reserving/dev/) follows
the branch `main`. Both contain:

- Tutorial: a first reserve, step by step.
- How-to guides for single tasks, e.g. many triangles at once, a prior or model
  selection.
- Explanation: the models, what smoothing can and cannot do, and the design of
  the API with what is planned.
- API reference and release notes.

`pixi run docs` serves it locally.

## Development

Development environments and tasks are managed with [pixi](https://pixi.sh):

```
pixi run test
```

See [CONTRIBUTING.md](https://github.com/lorentzenchr/reserving/blob/main/CONTRIBUTING.md) for the developer guide, including how to
make a release.
