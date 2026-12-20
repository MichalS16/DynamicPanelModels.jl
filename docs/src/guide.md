```@meta
CurrentModule = DynamicPanelModels
```

# Getting Started

## Installation

The package is registered in the Julia General registry (Julia 1.6+):

```julia
using Pkg
Pkg.add("DynamicPanelModels")
```

For the development version, use
`Pkg.add(url="https://github.com/MichalS16/DynamicPanelModels.jl")`.

## Input data

Panel data must be in long format, with one row per individual-period
observation and separate ID and time columns:

| id | time | y   | x1  |
|:--:|:----:|:---:|:---:|
| 1  | 2020 | 5.2 | 0.5 |
| 1  | 2021 | 5.6 | 0.6 |
| 2  | 2020 | 3.1 | 0.2 |

Any [Tables.jl](https://github.com/JuliaData/Tables.jl)-compatible source is
accepted, so a `DataFrame`, a `CSV.File`, or any other Tables.jl source will work.

## Fitting a model

```julia
using DynamicPanelModels
using DataFrames

model = fit(DifferenceGMM(robust=true), df;
            formula = "y ~ lag(y) + x1",
            id_col = :id,
            time_col = :time,
            exog = ["x1"])
```

Three estimators are available: [`DifferenceGMM`](@ref) (Arellano-Bond, 1991),
[`SystemGMM`](@ref) (Blundell-Bond, 1998), and [`AndersonHsiao`](@ref) (1981).
Regressors passed via `exog` are additionally used as their own GMM
instruments. A regressor that is in none of `exog`, `predetermined` and `endogenous` (see below)
is identified only through lags of `y`, and `fit` warns: in a simulation with 200 individuals
its estimate was five times as dispersed.
Setting `time_effects=true` adds period dummies to absorb common time shocks,
and `transform=:fod` switches `DifferenceGMM` or `SystemGMM` from first differences to
forward orthogonal deviations, which handles unbalanced panels better.

## Regressors that are not strictly exogenous

Choose the assumption for each right-hand-side variable:

| Keyword | Assumption | Instruments in differences |
|---|---|---|
| `exog` | uncorrelated with all errors | the variable itself |
| `predetermined` | may react to past errors | `x_{t-1}` and earlier |
| `endogenous` | also correlated with the current error | `x_{t-2}` and earlier |

With `SystemGMM`, `exog` also requires the variable to be uncorrelated with the individual
effect, because it instruments the level equation. That often fails in practice: in a simulation
where a strictly exogenous `x` was correlated with the effect, its coefficient (true value 1)
was estimated at 1.39 and the J test rejected only 13% of the time. Declaring it
`predetermined` removed the bias.

```julia
fit(SystemGMM(robust=true, steps=2), df;
    formula = "n ~ lag(n) + w + k", id_col = :firm, time_col = :year,
    endogenous = ["w"], predetermined = ["k"], collapse = true)
```

These instruments multiply quickly. Keep their number below the number of groups with
`collapse=true` or `max_lag`.

## Which standard errors and J test

Keep `robust=true`, the default; two-step
estimates then carry the Windmeijer correction. Without it a nominal 5% Wald test on two-step
Difference GMM rejected a true hypothesis 22-26% of the time in a simulation, and 8-10% with it
(see [`robust_test`](@ref) below for the alternative). With `SystemGMM`, one-step non-robust
standard errors are usually too small, because the level errors contain the individual
effect.

With `robust=true`, and always with `SystemGMM`, the reported J statistic is Hansen's, from the
two-step weight, also after a one-step fit. One-step `DifferenceGMM` with `robust=false` reports
Sargan's, which assumes homoskedastic errors. In a simulation with valid instruments and strongly
heteroskedastic errors, Sargan's test rejected 98% of the time at the 5% level and Hansen's 4%.

With very persistent series (autoregressive coefficient 0.9 or higher) and short panels the
usual confidence intervals cover far too rarely. Use [`robust_confint`](@ref) (see below), or
at least `collapse=true`, which raised the coverage of System GMM to 90-94% in simulations.

## Conventions

The defaults follow `xtabond2`: System GMM uses every complete level row and the `h(3)`
first-step weight, Difference GMM under `transform=:fod` uses `(Z'Z)^-1`, System GMM under `:fod`
uses `h(3)` built from each individual's observed periods. `xtabond2` builds it once for a
balanced panel, so on unbalanced panels its one-step estimates differ (both are
consistent); `xtdpdgmm` uses the same weight as this package. Serial
correlation is always tested on first-differenced residuals. `min_lag`/`max_lag` are
numbered as in first differences under both transforms. In System GMM `min_lag = a` also moves
the level equation's instruments back, to the difference dated `t - a + 1`. Each `exog` variable is one
instrument column. To use the period dummies as instruments of the level equation only, as in
`xtabond2`'s `iv(yr*, eq(level))`, pass `time_effects=true, time_instruments=:level`.

## Weak instruments and persistent series

With a persistent series, lagged levels predict the differences poorly: estimates are biased
and `confint` is too narrow. [`robust_confint`](@ref) gives a confidence set that stays valid:

```julia
robust_confint(model, "L.y")   # (intervals = [(lower, upper)], truncated = false)
```

In a simulation with 200 individuals and 6 periods, nominal 95% intervals of two-step System
GMM covered the true coefficient 82%, 71% and 64% of the time at 0.8, 0.9 and 0.95; the robust
set covered it 94% of the time in all three. The same held for Difference GMM (93-95% for
coefficients from 0.2 to 0.95). The set is wider, about three times at 0.9 for System GMM, and
may be unbounded, which means the data say little about the coefficient.

[`robust_test`](@ref) tests any linear restrictions in the same way. Prefer it to `wald_test` with
few individuals or many instruments: both coefficients of the model above equal to 0.5 is

```julia
robust_test(model, [1 0; 0 1], [0.5, 0.5])
```

Both use the Kleibergen K test together with a J test. `method=:S` uses the Stock-Wright test,
which the numbers above refer to. In the same simulations the default covered 94-97% of the time
and its sets were usually 20-36% narrower. As a joint test of both coefficients with 100
individuals it rejected the truth 2-4% of the time at the 5% level, `wald_test` 11-22%. With very
weak identification (Difference GMM at 0.9 or higher) both are unbounded.

A `DifferenceGMM` fit in which the lag of `y` is the only endogenous regressor also runs the
test of Montiel Olea and Pflueger (2013): `model.metadata[:first_stage_F]` is the
cluster-robust effective F and `model.metadata[:first_stage_critical]` its 5% critical value
for a worst-case relative bias of 10%. A smaller F raises a warning. The test is derived for
two-stage least squares, so for two-step GMM read it as a diagnostic; `robust_confint` does
not depend on it.

## Comparing with other software

Implementations of System GMM choose different first-step weight matrices and
instruments, so their numbers differ without any of them being wrong. This package
follows `xtabond2`; expect other results from Stata's `xtdpdsys` or R's `plm`. State the
software and its settings when you report estimates.

What has been checked: Difference GMM reproduces model a1 of Table 4 in Arellano and
Bond (1991) as printed in Stata's `xtabond` manual. The one-step robust Difference and System
GMM output of `xtabond2` in Roodman (2009) is reproduced: coefficients and standard errors to
about six decimals, Hansen's J and the AR tests to the two printed ones. The two-step estimator
matches a System GMM output of Stata's `xtdpd` (Kripfganz, 2019) with its first-step weight and
instruments. With collapsed instruments, forward orthogonal deviations, two-step Difference and
System GMM and the incremental Hansen tests agree with the `xtdpdgmm` output in the same slides,
as do Hansen's J and the incremental tests of a System GMM in orthogonal deviations on the
unbalanced panel.
The estimator's Monte Carlo mean and dispersion are close to Table 2a of Blundell
and Bond (1998).

After two-step estimation `ar_test` follows `xtabond2` and R's `plm::mtest`; `xtdpdgmm` uses
another finite-sample variance (AR(1) of -3.33 against -3.23 in that System GMM example).

Two conventions differ from `xtabond2`. Its option `small` scales the standard errors up a
little (1-2% in that output), which this package does not do. Its Sargan statistic divides the
residual sum of squares by ``n``, here by ``n - k`` as in Arellano and Bond (1991).

## Methodology

All three estimators start from the same fixed-effects AR(1) model,
``y_{it} = \alpha y_{i,t-1} + x_{it}'\beta + \eta_i + \varepsilon_{it}``, with
``\eta_i`` an unobserved individual effect correlated with ``y_{i,t-1}`` (so
OLS/within estimation is biased — Nickell, 1981). Differencing removes
``\eta_i``:
``\Delta y_{it} = \alpha \Delta y_{i,t-1} + \Delta x_{it}'\beta + \Delta \varepsilon_{it}``.

- **Difference GMM** ([`DifferenceGMM`](@ref), Arellano & Bond 1991) instruments
  ``\Delta y_{i,t-1}`` with all valid lagged levels
  ``y_{i,t-2}, y_{i,t-3}, \dots``, relying only on no serial correlation in
  ``\varepsilon_{it}``. It performs poorly when ``\alpha`` is close to 1 or
  the ratio ``\mathrm{var}(\eta_i)/\mathrm{var}(\varepsilon_{it})`` is large,
  because lagged levels become weak predictors of ``\Delta y_{i,t-1}`` in
  that regime.
- **System GMM** ([`SystemGMM`](@ref), Blundell & Bond 1998) adds the levels
  equation back in, instrumented with *lagged differences*
  ``\Delta y_{i,t-1}, \Delta x_{i,t-1}`` (not lagged levels — a common point
  of confusion, since simplified treatments sometimes state the
  level-equation moment condition symbolically as
  ``E[(y_{it} - y_{i,t-1}) y_{i,t-1}] = 0``, which is actually the standard
  first-differenced moment condition rewritten in levels, not the level
  equation's own instrument set). This requires the extra mean-stationarity
  assumption ``E[\eta_i \Delta y_{it}] = 0`` and improves efficiency exactly
  where Difference GMM struggles (``\alpha`` near 1).
- **Anderson-Hsiao** ([`AndersonHsiao`](@ref), 1981) instruments each
  lagged-difference regressor ``\Delta y_{i,t-k}`` with a single lagged level
  ``y_{i,t-k-1}`` (so ``y_{i,t-2}`` for the usual one-lag model), giving a
  consistent but less-efficient IV baseline. With three periods it coincides with
  Difference GMM.

Standard errors follow Windmeijer (2005): the naive two-step GMM covariance
understates variability because it ignores the estimation error in the
first-step weighting matrix; the correction restores accurate finite-sample
inference. See [`diagnose`](@ref) for the accompanying Sargan/Hansen and AR
tests that check the instrument and serial-correlation assumptions each
estimator relies on.

## Inspecting results

The fitted model supports the usual StatsAPI accessors:

```julia
println(model)      # Stata-like summary table
coef(model)         # coefficient vector
stderror(model)     # standard errors (Windmeijer-corrected, if applicable)
confint(model)      # confidence intervals
```

## Diagnostics

```julia
diagnose(model)     # Sargan, AR(1), AR(2), and normality tests in one call
sargan_test(model)  # instrument validity (overidentifying restrictions)
ar_test(model, 2)   # serial correlation in the differenced errors
```

A significant AR(1) statistic is expected after first-differencing; a
significant AR(2) statistic instead points to model misspecification.

## Visualization

```julia
using Plots
plot(model)              # four-panel diagnostic dashboard
plot(model, :residuals)  # standardized residuals by observation
```

The [API Reference](@ref) lists every exported function.
