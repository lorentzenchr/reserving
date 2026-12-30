# Bornhuetter-Ferguson, Benktander and Cape Cod

This page explains what `BornhuetterFerguson` predicts and what its inputs mean.
The [how-to guide](../how_to/bornhuetter_ferguson.md) shows how to use it.

## The method

Chain ladder predicts the ultimate of origin period $i$ from its latest value
alone, $\hat U_i^{\text{CL}} = C_{i,\text{latest}} / z_i$. Here $z_i$ is the
share of the ultimate that is developed at the latest lag according to the
development factors,

$$
z_j = \prod_{k > j} \frac{1}{f_k} .
$$

For a young origin period, $z_i$ is small. A few claims more or less then change
the ultimate a lot, and no claims so far give an ultimate of zero.

Bornhuetter and Ferguson (1972) take the level from outside the triangle: a
*prior* $\mu_i$ of the ultimate, e.g. the premium times the loss ratio that
pricing expects. The triangle only tells how much of it is still to come:

$$
\hat U_i^{\text{BF}} = C_{i,\text{latest}} + (1 - z_i) \, \mu_i .
$$

What has been observed is kept, and what has not is taken from the prior. A
large claim in the latest value is therefore added once and not multiplied.

`BornhuetterFerguson` wraps the estimator of the factors. Both methods are two
readings of the same development pattern, so the pattern is specified and
fitted once.

## Between prior and chain ladder

The prediction is a weighted mean of the chain ladder ultimate and the prior,
with the share developed as weight:

$$
\hat U_i^{\text{BF}} = z_i \, \hat U_i^{\text{CL}} + (1 - z_i) \, \mu_i .
$$

Benktander (1976) and Hovinen (1981) apply the method a second time, with
$\hat U_i^{\text{BF}}$ as prior. Further iterations move on to chain ladder.
After $n$ iterations (parameter `n_iter`), the weight of chain ladder is
$1 - (1 - z_i)^n$:

| Method | Weight of the chain ladder ultimate |
|---|---|
| Prior alone | $0$ |
| Bornhuetter-Ferguson, `n_iter=1` | $z_i$ |
| Benktander-Hovinen, `n_iter=2` | $1 - (1 - z_i)^2$ |
| Chain ladder | $1$ |

All of them trust the triangle more the further an origin period is developed.
In a simple stochastic model, Mack (2000) finds that Benktander-Hovinen almost
always has a smaller mean squared error than the other two.

## Cape Cod

Cape Cod estimates the prior from the triangle and an exposure $e_i$, e.g. the
premium. It assumes one loss ratio for all origin periods and estimates it by
comparing the claims so far with the exposure that is used up so far:

$$
\hat\kappa = \frac{\sum_i C_{i,\text{latest}}}{\sum_i z_i \, e_i},
\qquad \mu_i = \hat\kappa \, e_i .
$$

This only makes sense if the exposures are comparable, e.g. premiums at the same
rate level. The generalised form of Gluck (1997) lets the loss ratio drift
(parameter `decay`): the loss ratio of an origin period weights the others by
$d^{|i-k|}$. With $d = 0$, every origin period stands alone and the result is
chain ladder.

## What the prior has to be

- **The ultimate of the whole origin period,** at the end of development of the
  pattern, including a tail.
- **For the full origin period also during the year.** With annual origin periods
  and quarterly development, the pattern of the current year leads to the
  ultimate of the full year, including the claims of the quarters to come. The
  prior and the premium have to be those of the full year, not the part earned
  so far. The prediction is then a forecast for the year. A closing during the
  year needs the part of it that belongs to the claims that have occurred, which
  the package does not split off yet, see Dahms (2018).
- **Given for the origin periods that need it.** An origin period without a prior
  is not predicted. There is no fallback to chain ladder, because a prior that
  is missing by mistake would then go unnoticed.

## What is not there yet

- **Standard errors.** Mack (2008) gives a formula. It needs a prior for every
  origin period and, by judgement, the standard error of each prior. Mack also
  argues for a development pattern of its own, estimated from the increments per
  prior. The package uses the pattern of the wrapped estimator, as is common
  in practice.
- **Selection of results.** In practice, the ultimate of an origin period is
  chosen among the methods, or as a weighted mean of them, for paid and incurred
  claims. For now this is a join of the predictions, see the how-to guide.
- **Trend and rate changes** for Cape Cod. Adjust the exposure column before.

## References

- Benktander, G. (1976). An approach to credibility in calculating IBNR for
  casualty excess reinsurance. *The Actuarial Review*, April 1976, 7.
- Bornhuetter, R. L., Ferguson, R. E. (1972). The actuary and IBNR.
  *Proceedings of the Casualty Actuarial Society* 59, 181-195.
- Dahms, R. (2018). Chain-ladder method and midyear loss reserving. *ASTIN
  Bulletin* 48(1), 3-24.
- Gluck, S. M. (1997). Balancing development and trend in loss reserve analysis.
  *Proceedings of the Casualty Actuarial Society* 84, 482-532.
- Hovinen, E. (1981). Additive and continuous IBNR. ASTIN Colloquium, Loen.
- Mack, T. (2000). Credible claims reserves: the Benktander method. *ASTIN
  Bulletin* 30(2), 333-347.
- Mack, T. (2008). The prediction error of Bornhuetter/Ferguson. *ASTIN Bulletin*
  38(1), 87-103.
- Wüthrich, M. V., Merz, M. (2008). Stochastic claims reserving methods in
  insurance. Wiley.
