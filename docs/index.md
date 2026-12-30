# reserving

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

## A first example

```python exec="1" session="index"
import polars as pl

pl.Config.set_tbl_width_chars(100)
pl.Config.set_float_precision(4)
```

```python exec="1" source="above" result="text" session="index"
import reserving as rs
from reserving.datasets import load_taylor_ashe

df = load_taylor_ashe()  # columns: origin, dev, claims
cl = rs.ChainLadder().fit(df.select("origin", "dev"), df["claims"])
print(cl.predict_ultimate(total=True, return_std=True))
```

This is the reserve of 18.7 million with a standard error of 2.4 million from
Mack (1993). The [tutorial](tutorial.md) continues from here.

## Where to go next

| | |
|---|---|
| **Learn** | The [tutorial](tutorial.md) takes one triangle from the data to the reserve with its standard error. |
| **Solve a task** | How-to guides: [prepare and check a triangle](how_to/triangles.md), [control the development factors](how_to/factors.md), [smooth the factors and add a tail](how_to/smoothing_and_tail.md), [use a prior with Bornhuetter-Ferguson, Benktander and Cape Cod](how_to/bornhuetter_ferguson.md), [fit many triangles at once](how_to/groups.md), [combine claim numbers and average claim sizes](how_to/frequency_severity.md), [select a model by backtesting](how_to/model_selection.md), [save a fitted model](how_to/saving.md). |
| **Understand** | [Chain ladder and the standard errors of Mack](explanation/chain_ladder.md), [Bornhuetter-Ferguson, Benktander and Cape Cod](explanation/bornhuetter_ferguson.md), [what smoothing can and cannot do](explanation/smoothing.md), and the [design of the API](explanation/api_design.md) with what is planned. |
| **Look up** | The [API reference](api.md) and the [release notes](release_notes/index.md). |
