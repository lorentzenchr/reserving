# Smoothing studies

Two simulation studies, with backtests on real triangles, stand behind the
defaults of `WhittakerHenderson` (`lamb=0.03`, `start_dev="auto"`). The
documentation summarises them in `docs/explanation/smoothing.md`. This folder
holds the scripts and the recorded reports, so that the studies can be repeated
and improved.

The scripts are not part of the package. They are not in the wheel or the
sdist, and nothing in `src/` imports them.

## Questions

Study 1 (yearly lags):

- Does smoothing the factors improve the predictions?
- Which scale (f, log(f - 1), log f), which weights (volume, none, 1 / se²),
  and where to start?
- Does it matter that volume weights keep the in-sample balance?

Study 2 (yearly origin periods with quarterly lags, and yearly lags again):

- Does smoothing pay with quarterly lags, for long development and for
  incurred claims with factors below 1? For which targets?
- Is it a matter of a good default of `lamb`?
- Do other rules than REML choose `lamb` better, e.g. cross-validation?
- Are there better smoothers than Whittaker-Henderson on f with volume
  weights?
- Is there one default that is safe with yearly and with quarterly lags?

## Layout

```
studies/smoothing/
  README.md
  study1/            scripts of study 1
    results/         recorded reports of the full run (in git)
    data/            triangles exported from R (not in git)
    output/          generated files (not in git); output/smoke for smoke runs
  study2/            scripts of study 2
    results/         recorded report of the full run (in git)
    data/            SPLICE portfolios and a private R library (not in git)
    output/          generated files (not in git); output/smoke for smoke runs
```

Study 2 uses three modules of study 1: its simulator (`simulate.py`), its
loader of the real triangles (`realdata.py`) and its paths. Nothing else is
shared. Each study has its own engine on numpy arrays, because the simulations
need millions of fits. `validate_engine.py` and `validate2.py` check the
engines against the package.

## How to run

The scripts use the installed `reserving` of the pixi environment. Every script
has a docstring with its inputs, outputs and runtime, and `--help`. Every
Python script takes `--smoke`: a small run that reads and writes
`output/smoke/` and leaves the files of a full run alone. A smoke run simulates
the first replicates of the full run (20 or fewer per scenario) and takes a few
of the real triangles and of the SPLICE portfolios. Its numbers are noisy, but
they are the same kind of numbers.

The whole pipeline, small:

```
pixi run python studies/smoothing/study1/run_all.py --smoke   # about 2 minutes
pixi run python studies/smoothing/study2/run_all.py --smoke   # about 5 minutes
```

The full runs, with the recorded settings and seeds:

```
pixi run python studies/smoothing/study1/run_all.py           # roughly 40 minutes
pixi run python studies/smoothing/study2/run_all.py           # roughly 1 hour
```

Both write `output/report.txt` (study 1 also `output/report_extension.txt` and
`output/balance.txt`). Compare them with the files in `results/`. `--jobs`
sets the number of processes (default 7). The runtimes are from a laptop with
7 processes.

Single steps work the same way, e.g.

```
pixi run python studies/smoothing/study2/simulate2.py --smoke
pixi run python studies/smoothing/study2/digest.py rules --smoke
```

Run study 1 first, or at least its `export_data.R`: study 2 reads the real
triangles from `study1/data`, and `report_yearly.py` compares its triangles
with the results of study 1 if they exist.

### R

Two steps need R (`Rscript` on the path):

- `study1/export_data.R` exports the triangles of the R package ChainLadder
  (recorded with version 0.2.21) to `study1/data`. They come from a GPL
  package and are therefore not in git.
- `study2/splice_gen.R` generates portfolios of individual claims with the R
  packages SynthETIC and SPLICE (recorded with versions 1.1.2).

Packages that are missing are installed from CRAN into `data/rlib` next to the
script, never into the R library of the user, and only when the script is run.
`run_all.py` calls the R scripts only if their data are missing. Without R,
`study2/run_all.py --no-r` leaves out the parts that need these data.

## Study 1: yearly lags

- Simulation: Mack's model with `alpha=1` and known factors. 29 scenarios:
  four true patterns (exponential decay, power law, a bump at one lag, factors
  below 1), 10, 20 and 40 origin periods and lags, three levels of noise.
  1000 replicates, 300 for the largest triangles. Seed of scenario i:
  `SeedSequence([20261228, i])`.
- 221 variants: Whittaker-Henderson on three scales, with three kinds of
  weights, 0 to 3 leading factors left as estimated ("skip"), `lamb` by REML
  or fixed; and the exponential decay curve.
- Real data: 24 triangles of R ChainLadder. Backtest with `DiagonalSplit`, and
  the effects on the full triangles.
- Extension: `lamb` chosen with the standard errors of the factors taken as
  known (Mallows' Cp), also with a log link.
- Losses: squared error of the total ultimate against its true conditional
  expectation, mean squared relative error per origin, squared error of
  log f. Reported as ratios against the factors as estimated ("raw"), with
  the standard error of the paired ratio.

| Script | Produces |
|---|---|
| `export_data.R` | `data/*.csv` |
| `validate_engine.py` | engine against the package (stdout) |
| `simulate.py`, `analyse_sim.py` | simulation; tables S0-S8 of `report.txt` |
| `backtest.py`, `analyse_real.py` | real data; tables R0-R5 of `report.txt` |
| `report.py` | `report.txt` |
| `extension.py`, `report_extension.py` | `report_extension.txt`, tables E1-E6 |
| `balance.py` | `balance.txt`: in-sample balance, checked with the package |
| `engine.py`, `realdata.py`, `paths.py` | modules |

## Study 2: quarterly lags, selection rules, alternatives

- Simulation: yearly origin periods, quarterly lags, valuation at the end of a
  year. 41 scenarios. 30 from Mack's model: paid with a short tail, paid
  liability with 15 and with 30 years of development, incurred with a dip
  below 1 and with late factors below 1; 10 to 30 origin years (39 to 119
  factors); three levels of noise. 3 stress scenarios with a pattern within
  the year ("seasonal"). 8 scenarios that are not from Mack's model
  (cross-classified with calendar effects, paid and incurred). 1000
  replicates, 500 for 30 origin years, 600 for the last group. Seed of
  scenario i: `SeedSequence([20261229, i])`.
- About 440 variants per triangle. Whittaker-Henderson families: scale,
  weights, penalty (second and third differences, in the logarithm or square
  root of the lag, with an exponential null space) and start, each with 21
  fixed values of `lamb` and REML. Selection rules: REML, GCV, leave-one-out,
  Cp, cross-validation over origins ("link-level") and on diagonals, fixed
  degrees of freedom. Without a penalty: isotonic, unimodal, convex, pooling
  by the number of links, parametric curves. The same triangle with yearly
  lags.
- Names of variants: `scale|weights|penalty|sK|tuning`. K is the number of
  leading factors left as estimated: `s0` all lags, `s3` = `start_dev=5`,
  `s7` = `start_dev=9` (after two origin years, today's `"auto"`),
  `s11` = `start_dev=13`. `scipy_reml|sK` is
  `WhittakerHenderson(lamb="reml")` with that start. `scipy_reml|s0` was the
  default of the package at the time of the study.
- Oracle: the best fixed `lamb` of a scenario, chosen on the even and judged
  on the odd replicates. It bounds what any rule can reach.
- Independent data: 72 portfolios from the claims simulator SPLICE, paid and
  incurred. Real data: `qpaid` and `qincurred` with quarterly lags and 22
  yearly triangles.
- Yearly lags: the 29 scenarios of study 1 with the candidates of study 2.
- Losses as in study 1, and in addition: old and young origins, the cash flow
  of the next year and per quarter, factors of lags with at most 3 links.

| Script | Part of `report.txt` |
|---|---|
| `verify_headline.py` | A: headline numbers again with the package |
| `validate2.py` | B: engine against the package and scipy |
| `timing.py` | C: runtime per fit |
| `gridsearch_check.py` | D: `GridSearchCV` with `DiagonalSplit` |
| `simulate2.py`, `report2.py` | E: main simulation, tables T0-T8 |
| `digest.py` | F: narrow summaries of E |
| `ext.py --part 1`, `digest_ext.py --part 1` | G: penalty axes, precision weights, designs of the cross-validation |
| `ext.py --part 2`, `digest_ext.py --part 2` | H: start of the smoothing |
| `splice_gen.R`, `splice_eval.py`, `digest_splice.py` | I: SPLICE portfolios |
| `real2.py`, `report_real.py` | J: real triangles |
| `real2.py --late`, `report_real.py --late` | K: real triangles, later start |
| `yearly_study1.py`, `report_yearly.py` | L: yearly lags, one default for both units |
| `independent_check.py` | not in the report: own generator, the package only |
| `engine2.py`, `patterns.py`, `paths2.py` | modules |

In the recorded report, parts G and H name `ext.py` and `ext2.py`. The two are
one script now.

## Headline results

Ratios of mean squared errors against the factors as estimated. Below 1 is
better. Geometric means over scenarios.

Study 1, yearly lags, 29 scenarios (`study1/results/report.txt`, S1 and S5;
`report_extension.txt`, E5):

| Variant | Total | Per origin | Worst scenario, total |
|---|---|---|---|
| f, volume weights, all lags, REML | 0.991 | 1.113 | 1.06 |
| f, volume weights, skip 1, REML | 1.086 | 1.079 | 4.03 |
| f, volume weights, skip 1, `lamb=0.1` | 0.985 | 1.016 | 1.09 |
| f, no weights, all lags, REML | 1.004 | 1.001 | 1.04 |
| f, weights 1 / se², all lags, REML | 8.56 | 18.3 | 417 |
| log(f - 1), weights 1 / se², all lags, REML | 1.67 | 1.51 | 14.2 |
| Exponential decay curve, all lags | 7.68 | 20.4 | 373 |

- Volume weights keep the volume-weighted sum of the factors exactly
  (`balance.txt`). Weights by 1 / se² are unstable, because the standard errors
  are noisy themselves. The log scales are biased.
- On the 24 real triangles, REML on all lags was worse than raw (ratio 1.20
  for the next period), and neutral with one or two leading factors left as
  estimated (1.00).

Study 2, quarterly lags, the 30 scenarios from Mack's model
(`study2/results/report.txt`):

| Target, best fixed `lamb` per scenario, start at lag 5 (part F) | Ratio |
|---|---|
| Total ultimate | 0.94 |
| Cash flow per quarter | 0.49 |
| Single factors | 0.80 |
| Factors of lags with at most 3 links | 0.06 |

- The gain for the total follows the noise: 0.99, 0.97 and 0.87 for the three
  levels. `digest.py` prints this table now. The recorded report does not have
  it.
- With the valuation at the end of a year, raw chain ladder gives the same
  ultimates with quarterly and with yearly lags (part A). Quarterly lags add
  information on the timing only.
- Smoothing all lags with REML: 1.008 for the total and 1.173 per origin,
  worst scenario 1.90 and 5.58 (part F).
- Volume weights beat precision weights also with other penalties. Shape
  constraints fail for incurred claims by a factor of 4 to 15. Curves are far
  worse than raw. The penalty in the logarithm of the lag with REML was the
  best variant with quarterly lags (0.940, no scenario worse) and failed on
  small yearly triangles (parts F, G, L).
- Cross-validation on diagonals with 3 splits: 1.041, as often worse as
  better. `GridSearchCV` with `DiagonalSplit` chooses the same `lamb` as the
  engine (part D).

Total ultimate with the start after two origin periods (parts F, H and L):

| Penalty | Quarterly lags, 30 scenarios | Yearly lags, 29 scenarios | Worst case, yearly |
|---|---|---|---|
| REML | 0.945 | 1.096 | 4.11 |
| Cross-validation over origins (*) | 0.948 | 1.056 | 1.67 |
| `lamb=0.03` | 0.977 | 0.989 | 1.007 |
| `lamb=0.1` | 0.969 | 0.989 | 1.065 |
| `lamb=1` | 0.955 | 1.357 | 7.17 |

(*) Quarterly from part H with 400 replicates, where REML has 0.942.

- REML needs a long sequence. With about 20 or more smoothed factors it works
  well. With the 8 factors of a triangle of 10 years it chooses no smoothing
  in most cases and sometimes smooths a real bump away.
- `lamb=0.03` was never significantly worse than raw for the total, with
  yearly and with quarterly lags. Per origin it was worse in some settings with
  yearly lags: by up to 6 % in the scenarios of study 1, and by 27 % for the
  triangles of study 2 with 30 years of development and yearly lags (L7).
- SPLICE portfolios and real triangles: with the later start, no variant is
  significantly different from raw for the ultimates (parts I, J, K).
- Standard errors with smoothed factors and `sigma` of the estimated factors:
  the share of true values within two standard errors goes from 93.7 % to
  92.7 % with `lamb=1` (part E, table T7).

The yearly numbers of study 1 (1000 replicates) and of part L of study 2 (the
first 500 of the same replicates) differ slightly, e.g. 1.086 and 1.096 for
REML with skip 1.

## Caveats

- The noise model is a choice. The size of the gains follows the noise.
- Only `alpha=1` and valuations at the end of an origin period were simulated.
- Only the seasonal stress scenarios have a pattern within the year. There,
  every smoother without a rule that detects it does harm.
- The oracle is a bound for a fixed `lamb` per scenario, not per triangle.
- The scenarios that are not from Mack's model have no true `sigma`. Their
  "true" factors are ratios of expected values.
- Real quarterly evidence rests on two triangles with overlapping cuts.
- The extension runs of study 2 have 400 replicates, part L has 500.
- Runtimes are from one laptop.

## A rerun with the current package

The recorded reports were made with the package before version 0.1 (study 1:
commit `e3b2fd7`, study 2: `01c945a`). The simulations depend on the package
only through the checks, so their numbers are reproduced by a full run with
the same seeds. Known differences:

- The package now refuses smoothed factors that are not positive. Four of the
  60 cases of `study1/balance.py` are refused and give an empty row. The
  recorded `balance.txt` has all rows.
- Labels: the scripts now name `lamb` and `start_dev` in words, where the
  recorded reports say "default". The default at the time was
  `WhittakerHenderson(lamb="reml", start_dev=None)`.
- `verify_headline.py` and `independent_check.py` print one more variant,
  `lamb=0.03` with `start_dev=9`, today's default with quarterly lags.
- `digest.py` prints one more table, the oracle by noise level.
- The first line of the recorded report of study 2 named folders of the
  machine. It was replaced.
- `timing.py` depends on the machine.
- Tables printed by polars may wrap differently with another version.

## Ideas for a repeat

Skipped, or worth doing better:

- `alpha` other than 1.
- Valuation dates within an origin period. The first factors then mix
  exposure and development in another way.
- Monthly lags, and origin periods shorter than a year.
- A default of `lamb` that scales with `origin_length`. Quarterly lags
  tolerate values up to about 1, yearly lags do not. A penalty on a second
  derivative in units of origin periods would suggest a factor of
  `origin_length ** 3` or `** 4`. Not tested.
- A hybrid: REML only with at least about 20 smoothed factors, a small fixed
  `lamb` otherwise. Not tested.
- More real triangles with quarterly lags.
- The effect of smoothing on `sigma` and `se`, and on the standard errors per
  origin. Only the coverage for the total was looked at.
- A test for a pattern within the origin period, to warn before smoothing.
  Cross-validation over origins and Cp detected it in the simulation.
- The log-lag penalty for long sequences only. It needs its own solver, since
  scipy's `whittaker_henderson` has equally spaced differences.
- Cross-validation over origins with more origin periods than 10. It failed on
  the triangles of 10 years.
- SPLICE portfolios with longer tails and other complexities. The recorded
  ones are developed after about 10 of 15 years.
- A reference implementation of the penalised fit with another package, e.g.
  `mgcv` in R, and trend filtering as another smoother.
