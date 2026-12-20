# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.1] — 2026-12-22

### Changed

- `diff_hansen_test` computes both J statistics with the moment covariance of the larger model, as
  `xtabond2` does, instead of subtracting two separately estimated ones. It cannot come out
  negative any more, unless that covariance is singular (then a warning is given, and a negative
  value is reported as `NaN` instead of `0` with p-value `1`), and equals the four
  statistics printed in Roodman (2009). **These statistics change.**
- The first estimate in a session no longer waits about 6 s for the compiler (now about 0.5 s;
  Julia 1.9 or newer). Installing the package takes some 7 s longer.

### Added

- `SystemGMM` works with `transform=:fod` (forward orthogonal deviations). Its first-step weight
  is that of `xtdpdgmm`; Hansen's J and the incremental tests match a published `xtdpdgmm`
  output. On unbalanced panels `xtabond2` uses another first-step weight.
- Tests against the Difference and System GMM output of Stata's `xtabond2` in Roodman (2009), and against a two-step System
  GMM output of `xtdpd` in Kripfganz (2019).
- `time_instruments=:level`: period dummies instrument only the level equation of System GMM.
- A warning before estimation with more than 5000 instruments (long panels without
  `collapse=true` or `max_lag`), which can take hours.

### Fixed

- Formulas accept column names with any letters, such as `výnos` or `β1`; they used to fail
  with "Cannot parse formula term".
- `@formula(y ~ lag(y) + x)` and `formula(model)` failed as undefined after `using GLM` or
  `using StatsModels`. `lag` and `formula` are now those of StatsModels, so `lag(v)` outside a
  formula shifts a vector (ignoring the panel structure) instead of raising an error.
- `estimate` no longer clashes with the function of that name in Distributions.
- Naming a regressor twice in `exog` no longer skips the weak-instrument check.
- `wald_test` and `robust_test` with no restriction (`R` empty or zero) say so.

## [0.5.0] — 2026-12-20

### Changed

- Julia 1.6 is now supported. Older dependency versions are accepted:
  DataFrames 0.20.1, Distributions 0.23.2, RecipesBase 0.4, Tables 1.0.
- `steps` must be 1 or 2; other values used to run one-step with a wrongly scaled J statistic.
- `SystemGMM` follows `xtabond2`: the level equation uses every complete row, the first-step
  weight is `h(3)`, and one-step fits report Hansen's J. **Estimates change.**
- `sargan_test` returns `NaN` when the model is exactly identified (it returned p = 1).
- `SystemGMM` uses one instrument column per `exog` variable for both equations, as
  `xtabond2` does. **Estimates change.**
- `ar_test` after one-step `DifferenceGMM` with `robust=false` uses the homoskedastic
  variance, matching Stata's `xtabond`. **These z statistics change.**
- `diff_hansen_test` subtracted the J statistics the wrong way round, so it almost always
  returned 0 with p = 1. **Re-run any earlier difference-in-Hansen test.**
- `min_lag`/`max_lag` under `:fod` are numbered as in `xtabond2` (lag 2 is `y_{t-1}`);
  explicit limits shift by one.
- `DifferenceGMM()` and `SystemGMM()` now default to `robust=true`. `robust=false` warns where
  its standard errors are too small (two-step fits, one-step `SystemGMM`). **Default standard
  errors, J and AR statistics change;** `robust=false` gives the old ones.
- `robust_confint`: confidence sets that stay valid with weak instruments (Kleibergen K-J test, or
  the Stock-Wright S test with `method=:S`).
- `DifferenceGMM` reports the Montiel Olea-Pflueger effective first-stage F and warns when it is
  below its critical value.
- `SystemGMM` warns when the dependent variable is very persistent.
- One-step `DifferenceGMM` with `robust=true` reports Hansen's J instead of Sargan's, which
  rejects valid instruments when errors are heteroskedastic. `robust=false` keeps Sargan.
  **These J statistics change.**
- Text periods of unequal length (`"2"`, `"10"`) are an error: they do not sort by time.
- `AndersonHsiao` rejects `min_lag` above 2, which it used to ignore.
- The summary no longer calls uncorrected two-step standard errors homoskedastic.
- The summary says when the J test is not informative (more instruments than groups).
- Missing values in the id or time column are an error.
- A negative, zero or undefined (no residual degrees of freedom) estimated variance in
  degenerate panels gives `NaN` standard errors or Wald statistics instead of an exception.
- `YYYYMM` and `YYYYQ` integers and yearly to daily `Date`s no longer create phantom or
  unnoticed periods (business-day data keeps the observed days).
- A regressor listed in none of `exog`, `predetermined` and `endogenous` raises a warning: only
  lags of the dependent variable identify it, so its estimate can be very imprecise.
- `fit` is 2.2-3.4x faster than in 0.4.0 and allocates 34-58% less memory (simulated panels with
  1000 to 20000 individuals and 8 to 20 periods).

### Added

- Every public function has an example (run by the tests) and, where apt, references.
- The dashboard plot shows one title, and labels the row count `n`.
- `ar_test` rejects `order < 1` and `confint` a `level` outside (0, 1).
- `predetermined` and `endogenous` keywords: regressors instrumented by their own lags.
- `robust_test`: tests `R β = r` at the correct level where `wald_test` rejects too often.
- `coefnames` and `r2` are exported.
- `ar_test(model, order)` computes the test; it used to need `diagnose` first.
- `exog` also accepts terms as written in the formula, e.g. `"lag(x, 0:1)"`.

### Fixed

These change numeric output for panels with gaps and for System GMM AR tests.

- `min_lag` above 2 now also moves the level-equation instruments of `SystemGMM` back, as in
  `xtabond2`. Before, `min_lag=3` with MA(1) errors still used the invalid `Δy_{t-1}`.
  **Those estimates change.**
- Periods that are far apart are no longer treated as adjacent when no row between them is
  usable. It affected the first-step weight and `ar_test`.
- `time_effects=true` works when a period is missing for everyone, and keeps the period 2
  effect in formulas without lags.
- `SystemGMM` uses the level rows of groups with only two observations.
- Coefficients that the instruments do not identify are an error. Nearly identical regressors
  used to share the coefficient arbitrarily, with small standard errors.
- A mistyped period (2701 for 2007) no longer exhausts the memory.
- A period missing for everyone is a gap also when periods are `DateTime`s.
- `diff_hansen_test` rejects models with different data or regressors, instrument sets that are
  not nested, and a Sargan statistic compared with a Hansen one. It used to return a p-value.
- `jarque_bera_test` and the `:histogram`/`:qq` plots after `SystemGMM` use only the
  differenced-equation residuals; the level residuals contain the individual effect. **These
  statistics change.**
- `sargan_test` names the statistic it returns: `"Hansen J-Test"` unless it is Sargan's
  (one-step, `robust=false`); `diagnose` and the summary print the same name.
- `NaN` in the time column is an error; it used to count as a period.
- The error about collinear regressors names the one to remove.
- `SystemGMM` uses the level-equation instruments of `predetermined` variables in two-period panels.
- An exactly identified model no longer prints that the overidentification test is rejected.
- The current value of the dependent variable (`lag(y, 0)`, `log(y)`) is rejected as a regressor.
- `@formula` with a transformed dependent variable no longer loses the weak-instrument and persistence warnings.
- Interaction terms give a readable error, and too few groups for cluster-robust errors now warns.
- Lags follow calendar time, not row position, so a gap no longer yields a wrong lagged value.
- Regular time steps other than 1 (e.g. 2000, 2005, ...) work.
- Arellano-Bond AR tests for `SystemGMM` use only the differenced-equation residuals.
- Columns that allow `missing` are accepted; rows with missing or non-finite values are dropped.
- `:fod` keeps the observations before a gap.
- `wald_test` accepts integer and other real-valued matrices and vectors, counts only
  independent restrictions and rejects contradictory ones.
- `:fod` used the first-difference weighting matrix, and tested serial correlation on
  orthogonal deviations. **All `:fod` results change.**
- `SystemGMM` lost level instruments whenever a differenced row was unusable.
- Results no longer depend on the units of the data.
- With more instruments than groups the two-step estimator uses a generalized inverse
  and warns.

## [0.4.0] — 2026-09-19

### Fixed

Econometric correctness audit (independently verified against R's `plm::pgmm`/
`plm::mtest` on the Arellano-Bond (1991) EmplUK replication, plus targeted
simulated DGPs). These change numeric output — not a patch release.

- **`DifferenceGMM` one-step Sargan/Hansen J-statistic** was computed as
  `N · q` instead of `q / σ_v̂²` (the weight matrix used to obtain β1 was
  arbitrarily N-scaled, which is harmless for β1 and the one-step robust
  sandwich SEs but not for the J-statistic). EmplUK one-step Sargan: was ≈70.9,
  now ≈63.8-64.9 (paper: 65.8).
- **`SystemGMM`/`AndersonHsiao` one-step Sargan J-statistic** likewise
  omitted the `/σ̂²` scaling of the classical Sargan statistic
  `e'Z(Z'Z)⁻¹Z'e / σ̂²` (EmplUK System GMM one-step: was ≈1.2 for 38 df,
  now ≈74).
- **`DifferenceGMM` one-step non-robust (homoskedastic) standard errors** were
  too small by a factor of `2/N` for the same reason. EmplUK: was 0.0169, now
  0.1414 (independently verified formula match).
- **`ar_test` (Arellano-Bond AR(m) test)** used an incorrect variance formula
  (summed squared per-observation products with no instrument/weight term)
  instead of Arellano & Bond (1991) eq. (8)'s per-individual cross moments
  plus the correct delta-method estimation-uncertainty term. Now matches R's
  `plm::mtest` to 3 decimals on EmplUK (one-step and two-step).
- **`SystemGMM` had no level-equation intercept**, biasing estimates whenever
  the fixed effect and/or regressors have nonzero mean (the realistic case for
  levels data, e.g. logs) — confirmed via simulation: ρ̂=0.796 for true ρ=0.5
  became ρ̂=0.497 after adding a `"_cons"` regressor/instrument to the level
  block.
- **`time_effects=true` used a hardcoded `T-2` dummy count**, which is only
  correct for lag-1-only formulas; a formula with a deeper lag (e.g.
  `lag(y, 2)`, as in the AB(1991) replication) produced an unidentified
  (all-zero) dummy column and a spurious collinearity error. Now derives the
  dummy start from the deepest lag actually used.
- **First-differencing subtracted adjacent *rows*, not calendar-adjacent
  *periods*** — an internal gap in an unbalanced panel (e.g. t=2 then t=4,
  missing t=3) was differenced as `y(4) - y(2)` instead of being skipped.
- **`diff_data.n_groups` counted groups with no retained observations**
  (too-short groups, or groups fully dropped by lag/gap requirements),
  inflating the instrument-count/group ratio reported by diagnostics.

With these fixes the package reproduces Arellano & Bond (1991) Table 4 to the
published precision on EmplUK (`examples/example.jl`, now with the paper's
year dummies): two-step n(-1)=0.6287, n(-2)=-0.0652, w=-0.5258, k=0.2784,
ys=0.5919, Hansen J=31.38 (paper 31.4); one-step n(-1)=0.6862 (0.1446),
Sargan 65.82 (paper 65.8); AR(1)/AR(2) equal to R's `plm::mtest` to three
decimals.

### Added

- `AndersonHsiao` now supports multiple lags of the dependent variable: each
  `lag(y, k)` regressor gets its own level instrument `y_{t-k-1}` (FOD:
  `y_{t-k}`), so `y ~ lag(y) + lag(y, 2) + …` is exactly identified instead of
  failing as under-identified. `get_diff_data` exposes the lag orders as
  `y_lag_orders`.
- Versioned git hooks (`.githooks/`, enable via `git config core.hooksPath
  .githooks`): pre-commit formats staged Julia files and blocks accidentally
  staged gitignored artifacts (`Manifest.toml`, `docs/build/`, `*.pdf`,
  `changelog.md`); commit-msg rejects empty/wip/fixup messages on `main`;
  pre-push runs the full test suite.
- Dedicated Aqua quality-checks CI job (previously only ran inside the main
  test job, not separately visible in CI status).
- `.github/dependabot.yml` for GitHub Actions version updates (CompatHelper
  already covered Julia package deps).
- PR template and issue templates (bug report / feature request).
- `CITATION.cff` for machine-readable citation.
- `Makefile` with short aliases (`make test`, `make format`, `make docs`,
  `make example`, `make hooks`) for the long `julia --project=...` commands.
- `CONTRIBUTING.md`.
- `benchmarks/` — ad-hoc `Chairmarks.jl` timing script for the GMM solver on
  larger panels (N=500/5,000/50,000), not wired into CI.
- `test/test_replication.jl` with a bundled copy of the EmplUK data
  (`test/data/`): asserts the Arellano-Bond (1991) Table 4 (a1)/(a2)
  coefficients, SEs, Sargan/Hansen and AR(1)/AR(2) statistics against the
  published values and against `plm`, without network access.

### Changed

- README/docs: the package is registered in General (`Pkg.add("DynamicPanelModels")`),
  not "unregistered"; added a Validation section.

- CI: GitHub Actions bumped (`actions/checkout@v7`, `julia-actions/setup-julia@v3`,
  `julia-actions/cache@v3`, `codecov/codecov-action@v6`).

Each fix has a dedicated regression test (see `test/`) and the reasoning is
recorded in the relevant docstrings (`_one_step_variance`, `ar_test`,
`get_diff_data`, `initial_weight_matrix`).

## [0.3.3] — 2026-08-12

### Changed

- `jarque_bera_test` now computes skewness/kurtosis via `StatsBase.skewness`/
  `StatsBase.kurtosis` instead of hand-rolled moment formulas (identical
  result; `StatsBase.kurtosis` is excess kurtosis, so the `- 3.0` term moved
  into the library call).
- The three residual-standardization plot recipes (`:residuals`, `:histogram`,
  `:qq`) now use `StatsBase.zscore` instead of a repeated
  `(x .- mean(x)) ./ std(x)` expression.
- `StatsAPI.nobs(model; count_groups=true)` removed — it duplicated the
  existing `ngroups(model)` accessor. Use `ngroups(model)` for the number of
  groups; `nobs(model)` now only returns total observations.

## [0.3.2] — 2026-07-15

### Added

- Regression tests for three previously-uncovered defensive branches, found via
  line-coverage inspection rather than code reading alone: `build_instruments`'s
  abstract-model fallback (must raise an informative error, not a generic
  `MethodError`), `ar_test`'s degenerate `total_variance <= 0` guard (all-zero
  residuals), and `wald_test`'s near-singular `R*V*R'` regularization branch.

### Fixed

- `estimate` now rejects collinear regressors (`rank(X) < n_regressors`) with a
  clear error naming the affected columns, instead of failing deep inside the
  GMM solver with an opaque `LinearAlgebra.SingularException`. Found via
  adversarial testing (e.g. a regressor and an exact rescaling of it), not
  previously covered by any test.
- `examples/example.jl`'s diagnostics comment mischaracterized the AR(1)/AR(2)
  results: AR(1) is *expected* to be significant after differencing (not a
  misspecification signal, per the Getting Started guide); only AR(2)
  significance would indicate misspecification. Reworded for precision after
  running the example against live data and checking the actual output.

### Performance

- `calculate_clustered_weight_matrix` and `_ab_h_weight_matrix`'s per-cluster
  accumulation loops used non-mutating `A += ...`, reallocating the full
  `n_instruments × n_instruments` matrix on every individual/cluster instead of
  accumulating in place; changed to `A .+= ...` (identical result, no
  behavior change). Benchmarked on simulated panels: roughly 20-28% less
  memory allocated by `fit` at N=20,000-50,000 (e.g. two-step `DifferenceGMM`
  at N=50,000, T=10: ~4.08 GB → ~2.97 GB), confirming the README's large-N
  performance claim under an actual adversarial/stress-test pass rather than
  just reading the sparse-matrix code.

## [0.3.1] — 2026-07-14

### Added

- `lag` documented in `docs/src/api.md` (it was exported but missing from the
  API reference).
- Behavioral regression tests: `collapse`/`max_lags` are now verified to
  actually change `fit`'s returned coefficients/vcov (not just the
  intermediate instrument-matrix column count), and `SystemGMM(windmeijer=false)`
  is now verified to skip the correction the same way the existing
  `DifferenceGMM` case does.

### Changed

- `DifferenceGMM`/`SystemGMM` are now generated from a shared
  `@dynpanel_spec` macro to remove duplicated boilerplate between the two
  model spec structs; fields and behavior are unchanged.

### Fixed

- `DifferenceGMM`'s one-step weighting matrix used plain `(Z'Z)^-1` instead of
  the Arellano-Bond (1991) `(Z'HZ)^-1` (`H` reflecting the MA(1) structure of
  differenced homoskedastic errors). Coefficients were only mildly affected,
  but the one-step Sargan/Hansen J-statistic was biased downward by roughly a
  factor of the number of groups. Validated against the EmplUK dataset from
  the original paper (Table 4): one-step Sargan chi2(25) now ≈70.9 vs. the
  paper's 65.8, versus ≈0.5 before the fix.
- The new `DifferenceGMM` weighting-matrix code re-densified the sparse
  instrument matrix once per individual instead of once upfront, and called
  `Matrix()` twice on the same slice; fixed to match the existing
  densify-once pattern already used elsewhere in the solver. The
  cluster-boundary-walking loop this needed was also duplicated three times
  across the file; extracted into a shared, memoized `_cluster_ranges` helper
  (results threaded via a `ranges` keyword so callers don't recompute them).
- `calculate_clustered_weight_matrix`/`calculate_windmeijer_correction` now
  guard that an explicitly passed `ranges` keyword argument is actually
  consumed, instead of silently ignoring it.
- Added a genuine (non-tautological) Windmeijer correction regression test
  against a hand-computed expected value, replacing a check that only
  verified internal wiring.
- `_lag_vector`'s `(id, time) => row` index map was rebuilt from scratch for
  every regressor column in `ar_test` (once per column, all with `Any`-typed
  Dict keys causing boxing on every insert/lookup); it is now built once per
  `ar_test` call, concretely typed on `eltype(id)`/`eltype(time)`, and reused
  across all columns.
- `_solve_gmm` densified the instrument matrix `Z` unconditionally, even on
  the one-step, non-robust path where the densified copy is never used
  (`calculate_clustered_weight_matrix` is only called when `steps == 2` or
  `robust`); it is now only densified when actually needed.

## [0.3.0] — 2026-07-08

### Added

- Difference GMM (Arellano-Bond, 1991) and System GMM (Blundell-Bond, 1998)
  estimators, plus Anderson-Hsiao (1981) as a baseline IV estimator; one-step and
  two-step estimation with cluster-robust and Windmeijer (2005) finite-sample
  corrected standard errors.
- Forward orthogonal deviations (`transform=:fod`, Arellano-Bover) for Difference
  GMM, as an alternative to first differencing (better for unbalanced panels).
- `exog` keyword: strictly exogenous regressors are used as their own ("IV-style")
  GMM instruments (Roodman, 2009). A lag of a strictly exogenous covariate may
  itself be exogenous; the dependent variable and its lags may not.
- `time_effects` keyword: adds `T-2` exogenous period dummies to absorb common
  time shocks.
- `xtabond2`-style instrument lag limits (`min_lag`, `max_lag`) and automatic
  dropping of linearly dependent instrument columns (`drop_collinear`, on by default).
- Richer formula syntax: whitelisted transforms (`log`, `log10`, `log2`, `exp`,
  `sqrt`, `abs`) on either side and nested in lags (`log(y) ~ lag(log(y)) + log(x)`);
  explicit and ranged lags (`lag(x, 2)`, `lag(x, 0:1)`).
- StatsModels `@formula` support (`formula = @formula(y ~ lag(y) + x)`) in addition
  to the string form, plus the `lag` formula marker.
- [Tables.jl](https://github.com/JuliaData/Tables.jl) input: `fit`/`get_diff_data`
  accept any Tables-compatible source, not only `DataFrame`.
- Diagnostics: Sargan/Hansen J-test, Arellano-Bond AR(1)/AR(2) tests (with cached
  results, so `ar_test(model, order)` works after `diagnose`), Wald test,
  Jarque-Bera test, pseudo-R², instrument-proliferation check, and
  `diff_hansen_test` (a Durbin-Wu-Hausman-style difference-in-Hansen test for a
  nested instrument subset).
- StatsAPI `RegressionModel` interface (`coef`, `vcov`, `stderror`, `confint`, …),
  Stata-like result printing, and diagnostic plot recipes.
- Aqua.jl quality tests; ~99% line coverage.
- Package infrastructure: GitHub Actions CI (+ CompatHelper, TagBot), Documenter.jl
  docs, `.JuliaFormatter.toml`, `CHANGELOG.md`, `CONTRIBUTING.md`, and integration
  tests against a simulated panel with known parameters.

[Unreleased]: https://github.com/MichalS16/DynamicPanelModels.jl/compare/v0.5.1...HEAD
[0.5.1]: https://github.com/MichalS16/DynamicPanelModels.jl/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/MichalS16/DynamicPanelModels.jl/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/MichalS16/DynamicPanelModels.jl/compare/v0.3.3...v0.4.0
[0.3.3]: https://github.com/MichalS16/DynamicPanelModels.jl/compare/v0.3.2...v0.3.3
[0.3.2]: https://github.com/MichalS16/DynamicPanelModels.jl/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/MichalS16/DynamicPanelModels.jl/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/MichalS16/DynamicPanelModels.jl/releases/tag/v0.3.0
