# API reference

Everything listed here is imported from the top level, e.g.
`from reserving import ChainLadder`, except for the data sets in
`reserving.datasets`.

## Estimators

::: reserving.ChainLadder
    options:
      heading_level: 3
      inherited_members: true
      members: [fit, predict, predict_development, predict_ultimate, predict_cashflow]

::: reserving.BornhuetterFerguson
    options:
      heading_level: 3
      inherited_members: true
      members: [fit, predict, predict_development, predict_ultimate, predict_cashflow]

## Priors

::: reserving.LossRatio
    options:
      heading_level: 3
      members: false

::: reserving.CapeCod
    options:
      heading_level: 3
      members: false

## Smoothing and tail

::: reserving.WhittakerHenderson
    options:
      heading_level: 3
      members: false

::: reserving.ExponentialDecay
    options:
      heading_level: 3
      members: false

::: reserving.Tail
    options:
      heading_level: 3
      members: false

## Model selection

::: reserving.DiagonalSplit
    options:
      heading_level: 3

::: reserving.make_scorer
    options:
      heading_level: 3

## Triangles in long format

::: reserving.validate_triangle
    options:
      heading_level: 3

::: reserving.triangle_summary
    options:
      heading_level: 3

::: reserving.to_wide
    options:
      heading_level: 3

::: reserving.to_long
    options:
      heading_level: 3

::: reserving.to_cumulative
    options:
      heading_level: 3

::: reserving.to_incremental
    options:
      heading_level: 3

::: reserving.link_ratios
    options:
      heading_level: 3

## Data sets

::: reserving.datasets.load_taylor_ashe
    options:
      heading_level: 3

::: reserving.datasets.load_mortgage
    options:
      heading_level: 3

::: reserving.datasets.load_raa
    options:
      heading_level: 3

::: reserving.datasets.load_wuthrich_merz
    options:
      heading_level: 3
