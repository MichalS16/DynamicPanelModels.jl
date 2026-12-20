# src/interface.jl

# libraries

"""
    StatsAPI.coef(model::DynamicPanelResult)

Return the estimated coefficients of a dynamic panel GMM model.

# Arguments
- `model::DynamicPanelResult`: A fitted dynamic panel GMM model.

# Returns
- `Vector{Float64}`: Coefficient estimates for each regressor.

# Example
```julia
coef(m)
```
"""
StatsAPI.coef(model::DynamicPanelResult) = model.coef

"""
    StatsAPI.vcov(model::DynamicPanelResult)

Return the variance–covariance matrix of the estimated coefficients
from a dynamic panel GMM model.

# Arguments
- `model::DynamicPanelResult`: A fitted dynamic panel GMM model.

# Returns
- `AbstractMatrix{T}`: Variance–covariance matrix of the estimated coefficients.

# Example
```julia
vcov(m)
```
"""
StatsAPI.vcov(model::DynamicPanelResult) = model.vcov

"""
    StatsAPI.residuals(model::DynamicPanelResult)

Return the residuals of a dynamic panel GMM model.

# Arguments
- `model::DynamicPanelResult`: The fitted model containing residuals.

# Returns
- `Vector{Float64}`: Residuals for each observation after model transformation.

# Example
```julia
residuals(m)
```
"""
StatsAPI.residuals(model::DynamicPanelResult) = model.residuals

"""
    StatsAPI.fitted(model::DynamicPanelResult)

Return the fitted values from a dynamic panel GMM model.

# Arguments
- `model::DynamicPanelResult`: A fitted dynamic panel model.

# Returns
- `Vector{Float64}`: Predicted values for each observation.

# Example
```julia
fitted(m)
```
"""
StatsAPI.fitted(model::DynamicPanelResult) = model.fitted

"""
    StatsAPI.nobs(model::DynamicPanelResult)

Return the number of rows used in estimation. For `SystemGMM` this counts the differenced and
the level rows; `xtabond2` reports only the level rows.

Use `ngroups(model)` for the number of groups.

# Arguments
- `model::DynamicPanelResult`: Model result containing observations.

# Returns
- `Int`: Number of observations.

# Example
```julia
nobs(m)
```
"""
StatsAPI.nobs(model::DynamicPanelResult) = model.n_obs

"""
    StatsAPI.coefnames(model::DynamicPanelResult)

Return the names of estimated coefficients for a dynamic panel GMM model.

# Arguments
- `model::DynamicPanelResult`: Model result containing coefficient metadata.

# Returns
- `Vector{String}`: Names of the estimated coefficients.

# Example
```julia
coefnames(m)
```
"""
StatsAPI.coefnames(model::DynamicPanelResult) = model.coef_names

"""
    StatsAPI.predict(model::DynamicPanelResult)

Return the predicted values from a dynamic panel GMM model.

# Arguments
- `model::DynamicPanelResult`: A fitted dynamic panel GMM model result.

# Returns
- `Vector{<:Real}`: Predicted (fitted) values for each observation.

# Example
```julia
predict(m)
```
"""
StatsAPI.predict(model::DynamicPanelResult) = model.fitted

"""
    StatsAPI.stderror(model::DynamicPanelResult)

Compute the standard errors of estimated coefficients from a dynamic panel GMM model,
i.e. `sqrt.(diag(vcov(model)))`. Whether these are homoskedastic, cluster-robust, or
Windmeijer-corrected depends on how the model was fit; see [`is_robust`](@ref) and
[`is_windmeijer`](@ref) to check which applies to a given result.

# Arguments
- `model::DynamicPanelResult`: Model result containing `vcov`.

# Returns
- `Vector{Float64}`: Standard errors. `NaN` where the estimated variance is negative, which can
  happen with far more instruments than groups.

# Example
```julia
stderror(m)
```

# References
- Windmeijer, F. (2005). A finite sample correction for the variance of linear efficient two-step GMM estimators. *Journal of Econometrics*, 126(1), 25-51.
"""
StatsAPI.stderror(model::DynamicPanelResult) = [v < 0 ? NaN : sqrt(v) for v in diag(vcov(model))]

"""
    StatsAPI.dof(model::DynamicPanelResult)

Return the degrees of freedom of a dynamic panel GMM model.

# Arguments
- `model::DynamicPanelResult`: Estimated model object.

# Returns
- `Int`: Number of estimated coefficients.

# Example
```julia
dof(m)
```
"""
StatsAPI.dof(model::DynamicPanelResult) = length(model.coef)

"""
    StatsAPI.dof_residual(model::DynamicPanelResult)

Return the residual degrees of freedom of a dynamic panel GMM model.

# Arguments
- `model::DynamicPanelResult`: Model result containing observations and estimated coefficients.

# Returns
- `Int`: Residual degrees of freedom (`n_obs - n_coef`).

# Example
```julia
dof_residual(m)
```
"""
StatsAPI.dof_residual(model::DynamicPanelResult) = model.n_obs - length(model.coef)

"""
    formula(model::DynamicPanelResult)

Return the formula used for estimation from the model metadata.

This is a method of `StatsModels.formula`.

# Arguments
- `model::DynamicPanelResult`: Model result object.

# Returns
- `Any`: The stored formula from `metadata[:formula]`, or `"N/A"` if not available.

# Example
```julia
formula(m)
```
"""
formula(model::DynamicPanelResult) = get(model.metadata, :formula, "N/A")

"""
    StatsAPI.r2(model::DynamicPanelResult)

Compute the pseudo R² for a dynamic panel GMM model, defined as the squared 
correlation between observed and fitted values.

# Arguments
- `model::DynamicPanelResult`: Model result containing `y` and `fitted` values.

# Returns
- `Float64`: Pseudo R², or `NaN` if `fitted` is empty.

# Example
```julia
r2(m)
```
"""
function StatsAPI.r2(model::DynamicPanelResult)
    # Return NaN if fitted values are empty
    isempty(model.fitted) && return NaN

    return cor(model.y, model.fitted)^2
end

"""
    StatsAPI.confint(model::DynamicPanelResult; level::Real=0.95)

Compute two-sided confidence intervals for coefficients of a dynamic panel GMM model.

# Arguments
- `model::DynamicPanelResult`: Model result containing coefficients and standard errors.
- `level::Real=0.95`: Confidence level (default 0.95).

# Returns
- `Matrix{Float64}`: Two-column matrix with lower and upper bounds of the confidence intervals.

# Example
```julia
confint(m; level=0.9)
```
"""
function StatsAPI.confint(model::DynamicPanelResult; level::Real=0.95)
    0 < level < 1 || throw(ArgumentError("`level` must be between 0 and 1, got $level."))
    # Calculate standard errors and z critical value
    se = stderror(model)
    z = quantile(Normal(), 1.0 - (1.0 - level) / 2.0)
    lower = model.coef .- z .* se
    upper = model.coef .+ z .* se

    return hcat(lower, upper)
end

"""
    StatsAPI.coeftable(model::DynamicPanelResult; level::Real=0.95)

Summarize the coefficients of a dynamic panel GMM model.

# Arguments
- `model::DynamicPanelResult`: Fitted dynamic panel model.
- `level::Real=0.95`: Confidence level for intervals (default 0.95).

# Returns
- `StatsBase.CoefTable`: Table with columns `Estimate`, `Std. Error`, `z value`,
  `Pr(>|z|)`, `Lower`, `Upper`, including significance stars for p-values.

# Example
```julia
coeftable(m)
```
"""
function StatsAPI.coeftable(model::DynamicPanelResult; level::Real=0.95)
    # Coefficients and z scores
    b = coef(model)
    se = stderror(model)
    z_score = b ./ se

    # P-values and confidence intervals
    p_values = 2.0 .* ccdf.(Normal(), abs.(z_score))
    ci = confint(model; level=level)

    return CoefTable(
        hcat(b, se, z_score, p_values, ci[:, 1], ci[:, 2]),
        ["Estimate", "Std. Error", "z value", "Pr(>|z|)", "Lower $(level)", "Upper $(level)"],
        coefnames(model),
        4,
    )
end

"""
    StatsAPI.fit(model_spec::AbstractDynamicPanelModel, data;
                 formula, id_col::Symbol, time_col::Symbol, exog=String[], kwargs...)

Fit a dynamic panel model specified by `model_spec` using `data`.

The data are transformed according to `formula`, individual identifier `id_col`,
and time identifier `time_col`, then the model is estimated via `estimate`.

# Arguments
- `model_spec`: Dynamic panel model specification.
- `data`: Any [Tables.jl](https://github.com/JuliaData/Tables.jl)-compatible table
  (e.g. a `DataFrame`, a named tuple of columns, `CSV.File`, …).

# Keyword Arguments
- `formula`: Model formula, either a string (`"y ~ lag(y) + x"`) or a StatsModels
  `@formula` (`@formula(y ~ lag(y) + x)`). Supports `lag(var[, k|a:b])` for lags and
  the transforms `log, log10, log2, exp, sqrt, abs`. See [`get_diff_data`](@ref).
- `id_col`: Column identifying individuals.
- `time_col`: Column identifying time periods.
- `exog`: Names of right-hand-side regressors that are strictly exogenous; these are
  additionally used as their own ("IV-style") GMM instruments. See [`get_diff_data`](@ref).
- `predetermined`, `endogenous`: Right-hand-side variables instrumented by their own
  lags (from `x_{t-1}` and `x_{t-2}` respectively). See [`get_diff_data`](@ref).
- `time_effects`: If `true`, include period dummies (exogenous). See [`get_diff_data`](@ref).
- `time_instruments`: `:both` (default) or `:level`: the period dummies instrument only the level
  equation (`SystemGMM`). See [`get_diff_data`](@ref).
- `transform`: `:fd` (first differences, default) or `:fod` (forward orthogonal
  deviations, Arellano-Bover). See [`get_diff_data`](@ref).
- `kwargs...`: Additional keyword arguments passed to `estimate` — including `steps`,
  `robust`, `collapse`, `max_lags`, `min_lag`, `max_lag`, and `drop_collinear`.
  `min_lag`/`max_lag` follow `xtabond2` numbering: under `transform=:fod`,
  `min_lag=2` starts at `y_{t-1}`.

# Examples
```julia
fit(DifferenceGMM(robust=true), df; formula = @formula(y ~ lag(y) + x),
    id_col = :id, time_col = :time, exog = ["x"])
```
"""
function StatsAPI.fit(
    model_spec::AbstractDynamicPanelModel,
    data;
    formula::Union{AbstractString,FormulaTerm},
    id_col::Symbol,
    time_col::Symbol,
    exog::AbstractVector{<:AbstractString}=String[],
    time_effects::Bool=false,
    time_instruments::Symbol=:both,
    transform::Symbol=:fd,
    predetermined::AbstractVector{<:AbstractString}=String[],
    endogenous::AbstractVector{<:AbstractString}=String[],
    kwargs...,
)
    # Prepare differenced data (accepts any Tables.jl source and a string or @formula)
    diff_data = get_diff_data(
        data,
        id_col,
        time_col,
        formula,
        model_spec;
        exog=exog,
        time_effects=time_effects,
        time_instruments=time_instruments,
        transform=transform,
        predetermined=predetermined,
        endogenous=endogenous,
    )

    return estimate(model_spec, diff_data; kwargs...)
end

"""
    ngroups(model::DynamicPanelResult)

Return the number of unique cross-sectional groups in a dynamic panel GMM model.

# Arguments
- `model::DynamicPanelResult`: Model result containing group information.

# Returns
- `Int`: Number of groups in the model.

# Example
```julia
ngroups(m)
```
"""
ngroups(model::DynamicPanelResult) = model.n_groups

"""
    ninstruments(model::DynamicPanelResult)

Return the number of instruments used in a dynamic panel GMM model.

# Arguments
- `model::DynamicPanelResult`: Model result containing instrument information.

# Returns
- `Int`: Number of instruments used in the estimation.

# Example
```julia
ninstruments(m)
```
"""
ninstruments(model::DynamicPanelResult) = model.n_instruments

"""
    is_robust(model::DynamicPanelResult)

Check if the dynamic panel GMM estimation used robust (cluster-sandwich) standard
errors, i.e. whether `robust=true` was in effect — this is `true` for one-step
robust fits as well as two-step fits, regardless of whether the Windmeijer
correction (see [`is_windmeijer`](@ref)) was additionally applied.

# Arguments
- `model::DynamicPanelResult`: The estimation result object.

# Returns
- `Bool`: `true` if robust standard errors were used, `false` for homoskedastic/naive SEs.

# Example
```julia
is_robust(m)
```
"""
is_robust(model::DynamicPanelResult) = model.robust

"""
    is_windmeijer(model::DynamicPanelResult)

Check if the Windmeijer (2005) finite-sample correction was applied to the
reported standard errors (only possible for two-step robust estimation).

# Arguments
- `model::DynamicPanelResult`: The estimation result object.

# Returns
- `Bool`: `true` if Windmeijer-corrected standard errors were applied, `false` otherwise.

# Example
```julia
is_windmeijer(m)
```
"""
is_windmeijer(model::DynamicPanelResult) = model.windmeijer

"""
    ar_test(model::DynamicPanelResult, order::Int)

Arellano–Bond test for serial correlation of the given order, with the individuals and periods
of the fitted model. Results are cached in `model.metadata[:ar_tests]`.

# Arguments
- `model::DynamicPanelResult`: Model result containing AR test information.
- `order::Int`: Autocorrelation order to test (e.g., 1 for AR(1), 2 for AR(2)).

# Returns
- `DynamicPanelTest`: The AR(`order`) test result.

# Example
```julia
ar_test(m, 2)  # H0: no second-order serial correlation
```
"""
function ar_test(model::DynamicPanelResult, order::Int)
    ar_tests = get(model.metadata, :ar_tests, Dict{Int,DynamicPanelTest}())
    haskey(ar_tests, order) && return ar_tests[order]
    info = get(model.metadata, :panel_info, nothing)
    info === nothing &&
        error("The model has no panel information; use ar_test(model, $order, id, time).")
    return ar_test(model, order, [r.id for r in info], [r.time for r in info])
end
