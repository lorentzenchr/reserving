# What smoothing can and cannot do

Development factors of late lags rest on few link ratios and jump around.
Smoothing replaces them by a regular pattern. This page explains what
`WhittakerHenderson` does, why its defaults are what they are, and what to
expect from it. [Smooth the factors and add a tail](../how_to/smoothing_and_tail.md)
shows how to use it.

## The smoother

Whittaker-Henderson smoothing balances two aims: stay close to the estimated
factors $f_j$, and be smooth. The smoothed factors $x_j$ minimise

$$
\sum_j w_j (f_j - x_j)^2 + \lambda \sum_j (\Delta^2 x_j)^2 ,
$$

where $\Delta^2$ is the second difference and $\lambda$ = `lamb` sets the
balance. With $\lambda = 0$ nothing changes, and for large $\lambda$ the
factors approach a straight line. No functional form is assumed, so the
smoother also follows factors that drop below 1 and rise again, as incurred
claims often show.

The weights $w_j$ are the volumes of the lags. A factor that rests on much data
is followed closely, a factor that rests on little is drawn towards its
neighbours. Volume weights also keep a balance: the volume-weighted sum of the
factors does not change. For `alpha=1`, the one-step predictions of the training
cells therefore still add up to the observed total. This holds for the total
only, not per origin period or per lag.

## What to expect

The defaults follow two simulation studies, with backtests on triangles of the R
package ChainLadder and on portfolios of a claims simulator. They covered
yearly lags with 10 to 40 origin periods, and yearly origin periods with
quarterly lags with 39 to 119 factors, among them liability business with up to
30 years of development and incurred claims with factors below 1. The numbers
below are ratios of mean squared errors against the factors as estimated. Below
1 is better.

**Smoothing helps what depends on single factors.** With the best penalty for
each of 30 simulated settings with quarterly lags, smoothing from lag 5 on:

| Target | Ratio |
|---|---|
| Total ultimate | 0.94 |
| Cash flow per quarter | 0.49 |
| Single factors | 0.80 |
| Factors of lags with at most 3 links | 0.06 |

The ultimate is the latest value times a product of many factors, and a product
averages their noise. That leaves little for a smoother to gain. The timing of
the payments and the late factors depend on single factors and gain a lot. The
gain for the ultimate grows with the noise of the triangle, from a ratio of 0.99
for stable to 0.87 for noisy portfolios. On real triangles, no gain for the
ultimate was visible.

**Smoothing all lags is harmful.** While an origin period is still running, its
claims grow with the exposure. The factors are large and drop sharply after the
end of the period. A smoother cannot follow this kink and distorts the factors
around it. With quarterly lags and the penalty chosen by REML, smoothing all
lags made the ultimates per origin period 17 % worse on average and several
times worse in single cases. Starting after two origin periods avoids it, which
is the default `start_dev="auto"`: lag 3 for yearly origin periods with yearly
lags, lag 9 with quarterly lags.

**No rule for the penalty is safe everywhere.** Total ultimate, start after two
origin periods:

| Penalty | Quarterly lags | Yearly lags | Worst case, yearly |
|---|---|---|---|
| Chosen by REML | 0.95 | 1.10 | 4.1 |
| Chosen by cross-validation over origin periods | 0.95 | 1.06 | 1.7 |
| `lamb=0.03` | 0.98 | 0.99 | 1.01 |
| `lamb=0.1` | 0.97 | 0.99 | 1.07 |
| `lamb=1` | 0.96 | 1.36 | 7.2 |

A rule that chooses the penalty from the data needs data. With about 20 or more
smoothed factors, REML works well. With the 8 factors of a triangle of 10 years,
it mostly chooses no smoothing at all, and sometimes it smooths a real feature
of the pattern away. The default `lamb=0.03` is the cautious choice. For the
total ultimate, it was never notably worse than no smoothing in either unit of
the lags. For single origin periods it was worse in some settings, mostly by
a few percent, and by 27 % for one long-tailed portfolio with yearly lags. It
leaves some of the possible gain unused with quarterly lags, which tolerate
values up to about 1. Cross-validation on diagonals with `GridSearchCV` is
possible, but was as often worse as better.

## When not to smooth

- **A pattern within the origin period is no noise.** If more is paid or
  reserved in a certain quarter of every year, the factors show a pattern that
  repeats every four lags. A smoother removes it. In the simulations, this made
  the cash flow per quarter many times worse.
- **A real feature in a short pattern.** A bump in the factors of a small
  triangle cannot be told apart from noise. Compare `f_raw` and `f`.
- **To improve the ultimates of a stable triangle.** There is little to gain.

## What does not help

The studies also tried alternatives. None is in the package.

- Smoothing $\log(f - 1)$ is biased, and impossible for factors below 1.
- Weights by the inverse of the squared standard error of the factors are
  unstable, because these standard errors are noisy themselves.
- Monotone or convex shapes fail for incurred claims, by a factor of 4 to 15.
- Curves such as the exponential decay over all lags are far worse than the
  factors as estimated. They remain useful to extrapolate a tail.
- A penalty in the logarithm of the lag was the best variant for quarterly lags
  and failed on small yearly triangles.

## Standard errors

Smoothed factors keep `sigma` and `se` of the estimated factors. The standard
errors of the predictions are then slightly too small for the smoothed model:
in the simulations, the share of true values within two standard errors went
from 93.7 % to 92.7 % with `lamb=1`.

## Limits of the evidence

The simulations use a noise model of the authors' choice, and the size of the
gains follows the noise. Only valuations at the end of an origin period and
`alpha=1` were simulated. The real evidence for quarterly lags rests on two
triangles.
