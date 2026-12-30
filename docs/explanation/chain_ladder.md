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

### Links that start from zero

A link with $C_{i,j-1} = 0$ has no link ratio. For the factor, the package uses
what the estimator tends to if the previous value tends to zero. In this limit,
the link adds $w_{i,j} \, C_{i,j-1}^{\alpha-1} \, C_{i,j}$ to the numerator of
$\hat f_j$ and nothing to its denominator. $\hat\sigma_j$ has no finite limit
for $\alpha < 2$ and follows a rule instead:

| Link | $\alpha$ | Factor | $\hat\sigma_j$ | `fit` |
|---|---|---|---|---|
| Zero to zero | any | Not used | Not used | |
| Zero to another value | $1$ | Enters with $C_{i,j}$: the factor stays the ratio of the two column sums | Not used | Warns |
| | $> 1$ | No influence, as if the link were excluded | Enters with the residual $C_{i,j}$ for $\alpha = 2$, otherwise not used | Warns |
| | $< 1$ | No finite limit | | Raises |
| Negative to any value | any | Not defined | | Raises |

- **For `alpha=1`, no claims are left out of the factor.** The claims that
  follow a zero are in the factor, and the fitted values of a lag add up to the
  observed ones. The factor spreads them over the origin periods in proportion
  to their previous value, so an origin period that is still at zero gets none
  of them. For the limit see Richman and Wüthrich (2026), who replace a previous
  value of zero by a small constant.
- **For `alpha > 1`, the claims that follow a zero are not in the factor.** This
  is a property of these estimators: the influence of a link vanishes with its
  previous value.
- **$\hat\sigma_j$ uses such a link only for `alpha=2`.** There, the variance
  of the model does not depend on the previous value, and the link is an
  observation like any other. For $\alpha < 2$, the variance
  $\sigma_j^2 \, C_{i,j-1}^{2-\alpha}$ is zero at a previous value of zero: the
  model does not allow a claim after a zero. For $\alpha > 2$ it is infinite,
  and the link carries no information. In both cases $\hat\sigma_j$ is
  estimated from the other links, with their residuals against $\hat f_j$. The
  standard errors that need this factor do not reflect claims that emerge from
  zero and may be too low. For $\alpha > 2$, leaving the link out is the
  conservative choice: in the limit of a previous value that tends to zero, it
  would count as one more link without error, which lowers $\hat\sigma_j$.
- **Zero includes the rounding errors of zero.** Cumulative claims are sums of
  amounts that may cancel, e.g. a case reserve that is set up and released. In
  floating point arithmetic, the result is often not zero but a value like
  5.6e-17. As the start of a link, it has a huge link ratio without any
  meaning, which inflates $\hat\sigma_j$ and the standard errors, and for
  $\alpha < 1$ the factor as well. A value therefore counts as zero if its
  absolute value is at most 100 times the machine epsilon of its dtype,
  relative to the largest absolute value of its triangle. This is 2.2e-14 for
  Float64, far below any real amount, and 1.2e-5 for Float32, which is one
  reason to use Decimal or Float64 instead. Integer and decimal dtypes have no
  rounding errors, so there only zero is zero. For `alpha`, there is no such tolerance: only an `alpha` of
  exactly 1 lets a link from zero enter the factor.
- **A lag without a link that starts from a positive value has no factor**, as
  a lag without links. It can be given by `factors`.
- **A lag whose factor is given by `factors` needs no estimate.** `fit` neither
  raises nor warns for the links into it. A link that cannot be used is left
  out of the estimate `f_raw`.

### Values that are unknown

A value of null in `y` is a cell whose value is unknown. A link needs both of
its values, so the links into and out of such a cell are left out of
$\hat f_j$ and $\hat\sigma_j$. The estimators stay unbiased, as with the
weights of Mack (1999), as long as the choice of the cells does not depend on
their values. It does if null stands for a period without claims: the link
ratios of 1 are left out then, and the factors are too high.

An origin period whose value on the latest diagonal is unknown is projected
from its latest known value $C_{i,k}$. The recursion of the standard error
starts there, so it includes the process and parameter error of the lags up to
the latest diagonal. The reserve is the ultimate minus $C_{i,k}$ and includes
the claims of these lags. `MackChainLadder` of the R package ChainLadder leaves
out the same links for an `NA`, but takes the predicted value on the latest
diagonal as observed in its standard errors.

A cell before the latest known value of its origin period is not predicted.
The forward projection $\hat f_j \, C_{i,j-1}$ would ignore the later values
of the same origin period, and can contradict them.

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
| A lag with a single link in $\hat\sigma_j$ | $\hat\sigma_j$ is extrapolated from the two lags before with the rule of Mack (1993) |
| A lag with a link from zero to another value, `alpha` other than 2 | $\hat\sigma_j$ is estimated from the other links, see [above](#links-that-start-from-zero). The standard errors do not reflect claims that emerge from zero and may be too low |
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
- Richman, R. and Wüthrich, M. V. (2026). One-shot individual claims reserving.
  [arXiv:2603.11660](https://arxiv.org/abs/2603.11660).
