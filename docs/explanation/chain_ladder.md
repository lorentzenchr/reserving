# Chain ladder and the standard errors of Mack

This page explains what `ChainLadder` estimates and what its numbers mean. The
[design of the API](api_design.md) has the reasons for the way it is built.

## The model

Let $C_{i,j}$ be the cumulative claims of origin period $i$ at development lag
$j$. Chain ladder assumes that the claims of the next lag are, on average, a
multiple of the claims so far, with a factor that depends only on the lag. The
model of Mack (1993, 1999) adds a variance and states both conditionally on the
previous value:

$$
E[C_{i,j} \mid C_{i,j-1}] = f_j \, C_{i,j-1}, \qquad
\operatorname{Var}[C_{i,j} \mid C_{i,j-1}] = \frac{\sigma_j^2 \, C_{i,j-1}^{2-\alpha}}{w_{i,j}} .
$$

Different origin periods are assumed to be independent. No distribution is
assumed, only these two moments.

!!! note "The factor of a lag develops *to* that lag"

    $f_j$ develops lag $j-1$ to lag $j$. In the papers of Mack, $f_j$ develops
    $j$ to $j+1$. The package follows one rule everywhere: everything on a row
    refers to the step into that cell, i.e. the previous value, the link ratio,
    the weight and the factor.

## The factors are weighted averages

The pair $(C_{i,j-1}, C_{i,j})$ is a *link*, and $F_{i,j} = C_{i,j} / C_{i,j-1}$
its *link ratio*. The factor of a lag is the weighted average of its link ratios,
which is also the weighted least squares estimate of the model:

$$
\hat f_j = \frac{\sum_i w_{i,j} \, C_{i,j-1}^{\alpha} \, F_{i,j}}{\sum_i w_{i,j} \, C_{i,j-1}^{\alpha}},
\qquad
\hat\sigma_j^2 = \frac{1}{n_j - 1} \sum_i w_{i,j} \, C_{i,j-1}^{\alpha} \, (F_{i,j} - \hat f_j)^2 .
$$

| Parameter | Meaning |
|---|---|
| `alpha=1` | The classical chain ladder: link ratios weighted by volume, i.e. the sum of the claims at lag $j$ divided by the sum at lag $j-1$ |
| `alpha=0` | The simple average of the link ratios |
| `alpha=2` | Least squares regression through the origin |
| `sample_weight` | The weights $w_{i,j}$, 1 by default. A weight of 0 excludes a link |
| `last_n` | Only the links on the latest $n$ diagonals are used |

`factors_` shows the result per lag: `f`, `sigma`, the number of links `n_links`
and the denominator of the average as `volume`. `links_` shows every link with
its link ratio and its standardised residual.

## Prediction

Future cells are predicted step by step from the latest observed cell of every
origin period, $\hat C_{i,j} = \hat f_j \, \hat C_{i,j-1}$. The ultimate is the
latest value times the product of the remaining factors, and the reserve is the
ultimate minus the latest value.

What the reserve stands for depends on the data. For a triangle of paid claims,
it is everything that is still to be paid. For a triangle of incurred claims, the
case reserves are part of the latest value, so the reserve is the IBNR reserve
only.

## Standard errors

`std` is the square root of the mean squared error of prediction. It has two
parts: the random variation of the future claims around their expected value,
and the estimation error of the factors. The package computes it with the
recursion of Mack (1999),

$$
\operatorname{se}(\hat C_{i,j})^2 = \hat C_{i,j-1}^2
\left( \frac{\hat\sigma_j^2}{\hat C_{i,j-1}^{\alpha}} + \operatorname{se}(\hat f_j)^2 \right)
+ \operatorname{se}(\hat C_{i,j-1})^2 \, \hat f_j^2,
\qquad
\operatorname{se}(\hat f_j)^2 = \frac{\hat\sigma_j^2}{\sum_i w_{i,j} \, C_{i,j-1}^{\alpha}},
$$

starting with zero at the latest observed cell. For the total over all origin
periods, the same recursion runs on the sum. The standard errors of the origin
periods do not simply add up, because all of them use the same estimated
factors. For `alpha=1`, the result equals the closed formula of Mack (1993).

### Process and parameter error

The two terms in the bracket are the two parts of the standard error, and each
part follows the recursion with its own term alone. The package returns both
next to `std`, with `std**2 == std_process**2 + std_parameter**2`:

| Column | Term | Meaning | In a total |
|---|---|---|---|
| `std_process` | $\hat\sigma_j^2 / \hat C_{i,j-1}^{\alpha}$ | Process error: the random variation of the future claims around their expected value. It would remain if the factors were known exactly. | The origin periods are independent, so the squares add up. |
| `std_parameter` | $\operatorname{se}(\hat f_j)^2$ | Parameter error: the estimation error of the factors. | All origin periods share the factors, so it is larger than the root of the sum of squares. |

The split tells where the uncertainty comes from. A triangle with more origin
periods has more link ratios per factor, which reduces the parameter error. The
process error of an origin period stays as it is: it belongs to the future, not
to the data.

### Factors without an estimate of their uncertainty

Some factors have no estimate of their uncertainty. The package then follows a
stated rule or refuses standard errors, instead of silently assuming a value:

| Case | Behaviour |
|---|---|
| A lag with a single link | $\hat\sigma_j$ is extrapolated from the two lags before with the rule of Mack (1993) |
| A tail factor | `se` and `sigma` have to be given, otherwise standard errors are refused |
| A factor set with `factors` | As for the tail, for the cells that need this factor |
| A smoothed factor | It keeps `sigma` and `se` of the estimated factor, which is an approximation |

## What the numbers do not tell

- **Not the uncertainty of the next year.** `std` covers the whole remaining
  development up to the ultimate. The uncertainty of the claims development
  result of the next year, as needed for a one-year view of the risk, is a
  different and smaller quantity.
- **No quantiles.** The model has two moments and no distribution. A quantile
  needs an additional assumption, e.g. a lognormal distribution with these two
  moments.
- **No total across groups.** With `group_by`, every triangle has its own
  factors and standard errors. A standard error of the sum of several triangles
  would need their dependence, which the model does not have.
- **Weights change the standard errors.** A weight is also the precision of a
  link ratio, and future cells have a weight of 1. With weights other than 0
  and 1, the standard errors therefore depend on the scale of the weights.
- **The assumptions can fail.** A change of the development over calendar time,
  e.g. a change of claims handling or of inflation, affects a whole diagonal
  and contradicts the model. `links_` with its residuals and a
  [backtest](../how_to/model_selection.md) help to see this.

## Agreement with published results

The tests of the package reproduce the tables of Mack (1993, 1999) and the
results of Mack's model in England and Verrall (2002) to the printed digits,
and `MackChainLadder` of the R package ChainLadder with `est.sigma="Mack"` to
10 significant digits.

## References

- England, P. D. and Verrall, R. J. (2002). Stochastic claims reserving in
  general insurance. British Actuarial Journal 8(3), 443-518.
- Mack, T. (1993). Distribution-free calculation of the standard error of chain
  ladder reserve estimates. ASTIN Bulletin 23(2), 213-225.
- Mack, T. (1999). The standard error of chain ladder reserve estimates:
  recursive calculation and inclusion of a tail factor. ASTIN Bulletin 29(2),
  361-366.
