# src/diagnostics.jl

"""
    sargan_test(model::DynamicPanelResult) -> DynamicPanelTest

Compute the Hansen/Sargan J-test for overidentifying restrictions in a dynamic panel model.

# Arguments
- `model::DynamicPanelResult`: The fitted dynamic panel model containing coefficient estimates and test statistics.

# Returns
- `DynamicPanelTest`: A struct with the test name (`"Hansen J-Test"` or `"Sargan J-Test"`),
  J-statistic, degrees of freedom, and p-value. Statistic and p-value are `NaN` when the model
  is exactly identified.

The statistic is Hansen's J from the two-step weight, which allows heteroskedastic errors. Only
one-step `DifferenceGMM` and `AndersonHsiao` fits with `robust=false` report Sargan's, which
does not: with heteroskedastic errors it rejects valid instruments far too often.

# Example
```julia
sargan_test(m)  # H0: the instruments are valid
```

# References
- Hansen, L. P. (1982). Large sample properties of generalized method of moments estimators. *Econometrica*, 50(4), 1029-1054.
- Arellano, M., & Bond, S. (1991). Some tests of specification for panel data. *Review of Economic Studies*, 58(2), 277-297.
"""
function sargan_test(model::DynamicPanelResult)
    name = _reports_sargan(model) ? "Sargan J-Test" : "Hansen J-Test"
    df = model.n_instruments - length(model.coef)
    df <= 0 && return DynamicPanelTest(name, NaN, 0, NaN)  # nothing to test
    return DynamicPanelTest(name, model.j_stat, df, model.j_pval)
end

"""
    diff_hansen_test(restricted::DynamicPanelResult, unrestricted::DynamicPanelResult) -> DynamicPanelTest

Difference-in-Hansen (C statistic) test for the validity of a subset of instruments,
following standard GMM dynamic panel practice (Roodman, 2009) — the panel-data
analogue of a Durbin-Wu-Hausman test for GMM instrument subsets.

`restricted` and `unrestricted` must be fit with the **same estimator** (both
`DifferenceGMM` or both `SystemGMM`) on the **same transformed sample** (same
`y`/`X`/`n_obs`) — e.g. the same model fit with and without additional `exog`
instruments, or with different `max_lags`/`collapse` settings. `unrestricted`
must use a strictly larger, nested instrument set. This test is **not** valid
for comparing `DifferenceGMM` against `SystemGMM`: System GMM adds level
equations and therefore changes the estimating equations and sample, not just
the instrument set, so the two are not nested in the required sense.

Under `H0` that the extra instruments used only in `unrestricted` are valid
(exogenous), the test statistic

    C = J_unrestricted - J_restricted

is asymptotically `χ²` distributed with degrees of freedom equal to the
difference in the number of overidentifying restrictions between the two
models. A large, significant `C` statistic indicates that the additional
instruments in `unrestricted` are not valid.

`J_unrestricted` is the J statistic of `unrestricted`. `J_restricted` is not the one that
`restricted` reports: as in `xtabond2`, it is computed with the part of the moment covariance of
`unrestricted` that belongs to the smaller instrument set (Hayashi, 2000), so that `C` cannot be
negative. `C` therefore differs from the difference of the two reported J statistics.

If that covariance is singular, as it always is with more instruments than groups, the test is not
reliable and a warning is given. `C` can then even come out negative; both the statistic and the
p-value are `NaN` in that case.

# Arguments
- `restricted::DynamicPanelResult`: Model estimated with the smaller instrument set.
- `unrestricted::DynamicPanelResult`: Model estimated with the larger (nested) instrument set.

# Returns
- `DynamicPanelTest`: Test name `"Difference-in-Hansen (C)"`, the `C` statistic,
  its degrees of freedom, and p-value.

# Errors
Throws an error if the two models were not fit on the same sample with the same regressors,
if one reports Sargan's statistic and the other Hansen's (see [`sargan_test`](@ref)), or if the
instruments of `restricted` are not a strict subset of those of `unrestricted`.

# Example
```julia
fewer = fit(DifferenceGMM(robust=true, steps=2), df; formula="y ~ lag(y) + x",
    id_col=:id, time_col=:time, exog=["x"], max_lag=2)
diff_hansen_test(fewer, m)  # H0: the additional instruments are valid
```

# References
- Hayashi, F. (2000). *Econometrics*, Sec. 3.6. Princeton University Press.
- Roodman, D. (2009). How to do xtabond2. *Stata Journal*, 9(1), 86-136.
"""
function diff_hansen_test(restricted::DynamicPanelResult, unrestricted::DynamicPanelResult)
    sample(m) = (m.n_obs, m.y, m.X)
    if sample(restricted) != sample(unrestricted)
        error(
            "diff_hansen_test requires both models to be fit on the same sample " *
            "(same estimator, regressors and transformed data); got n_obs=$(restricted.n_obs) " *
            "vs n_obs=$(unrestricted.n_obs). Comparing DifferenceGMM against " *
            "SystemGMM is not a valid use of this test.",
        )
    end
    if unrestricted.n_instruments <= restricted.n_instruments
        error(
            "diff_hansen_test requires 'unrestricted' to have strictly more " *
            "instruments than 'restricted' (nested instrument sets); got " *
            "$(unrestricted.n_instruments) <= $(restricted.n_instruments).",
        )
    end
    _reports_sargan(restricted) == _reports_sargan(unrestricted) || error(
        "diff_hansen_test cannot compare Sargan's statistic (one-step, robust=false) with " *
        "Hansen's. Fit both models with the same settings.",
    )
    # nested: the larger instrument set explains every column of the smaller one
    total = vec(sum(abs2, restricted.Z; dims=1))
    cross = Matrix(unrestricted.Z' * restricted.Z)
    A = _sym_inv(unrestricted.Z' * unrestricted.Z) * cross  # restricted.Z = unrestricted.Z * A
    explained = vec(sum(cross .* A; dims=1))
    all(total .- explained .<= 1e-6 .* total) || error(
        "diff_hansen_test requires nested instrument sets: 'restricted' uses instruments that " *
        "'unrestricted' does not have.",
    )

    df = unrestricted.n_instruments - restricted.n_instruments
    c_stat = unrestricted.j_stat - _j_of_subset(unrestricted, restricted.Z, A)
    # below zero by more than rounding: only possible with a singular covariance, and then there
    # is no test. Zero with p = 1 would read as strong support for the instruments.
    c_stat < -1e-8 * max(1, unrestricted.j_stat) &&
        return DynamicPanelTest("Difference-in-Hansen (C)", NaN, df, NaN)
    c_stat = max(c_stat, 0.0)
    pvalue = ccdf(Chisq(df), c_stat)
    return DynamicPanelTest("Difference-in-Hansen (C)", c_stat, df, pvalue)
end

# J of `model` re-estimated with the instruments Zs = model.Z * A and the matching part A'SA of
# the moment covariance S that the J of `model` uses.
function _j_of_subset(model, Zs, A)
    scale = 1.0
    if _reports_sargan(model)
        S = _sym_inv(model.W)
        g = model.Z' * model.residuals
        scale = model.j_stat / dot(g, model.W * g)  # 1/σ²
    else
        S = calculate_clustered_weight_matrix(
            model.Z,
            model.metadata[:first_step_residuals],
            model.metadata[:panel_info],
            model.n_groups,
        )
    end
    λ = eigvals(Symmetric(_unit_diagonal(S)))
    first(λ) > 1e-12 * last(λ) ||
        @warn "The covariance of the moments is singular (more instruments than groups, or nearly collinear ones), so the difference-in-Hansen test is not reliable. Use fewer instruments, e.g. `collapse=true` or `max_lag`."
    W = _sym_inv(A' * S * A)
    G, y = Zs' * model.X, Zs' * model.y
    g = y - G * (_sym_inv(G' * W * G) * (G' * (W * y)))
    return scale * dot(g, W * g)
end

# One-step fits with `robust=false` report Sargan's statistic, all others Hansen's.
function _reports_sargan(model)
    method = get(model.metadata, :method, "")
    return !model.robust && startswith(method, "1-step") && !occursin("System", method)
end

"""
    ar_test(model::DynamicPanelResult, order::Int, id::Vector, time::Vector)

Perform the Arellano–Bond test for serial correlation of order `order` (AR(order)),
following the `m_k` statistic construction of Arellano & Bond (1991, eq. 8) —
the same general (weight-matrix-agnostic) formula used by Stata's `abar`/`xtabond2`
and R's `plm::mtest`.

Let `ê` be the model residuals and `ê₋ₘ` their `order`-lag (zero where
unavailable, matching each `(id, time)` pair). With `W` the GMM weight matrix
used to obtain the model's coefficients and `V` its reported variance-covariance
matrix (`model.W`/`model.vcov` — whichever step/robustness setting was actually
fit), the test statistic is

    m = (ê'ê₋ₘ) / sqrt(term1 + term2 + term3)

where, summing per-individual (cluster) cross moments `cᵢ = ê_i'ê_{i,-m}`,

    term1 = Σᵢ cᵢ²
    term2 = -2 (ê₋ₘ'X) (X'Z W Z'X)⁻¹ (X'Z) W (Σᵢ Zᵢ'êᵢ · cᵢ)
    term3 = (ê₋ₘ'X) V (X'ê₋ₘ)

`term1` sums squared *individual* cross moments (not squared per-observation
products); `term2`/`term3` use `ê₋ₘ'X` as a single sum over all retained rows. After two-step
estimation `ê` are the two-step residuals, as in `xtabond2`; `xtdpdgmm` corrects for the
estimated weight differently, so its statistic differs somewhat.
For a one-step `DifferenceGMM` fit in first differences with `robust=false` the homoskedastic
version is used, as in Stata's `xtabond`: `term1` and the moment sum in `term2` replace `ê_i ê_i'` by
`σ²H_i`. The formula above is invariant to any positive scalar rescaling of `W` (like `β̂`
and the robust sandwich vcov), so it is unaffected by which arbitrary scale a
one-step weight matrix happens to carry.

# Arguments
- `model::DynamicPanelResult`: Fitted dynamic panel model containing residuals, regressors, and variance-covariance matrix.
- `order::Int`: Order `m` of the autocorrelation test.
- `id::Vector`: Vector of panel identifiers.
- `time::Vector`: Vector of time indices corresponding to each observation.

# Returns
- `DynamicPanelTest`: Test result including the test name, z-statistic, and p-value.

# Example
```julia
ar_test(m, 2, id, time)  # H0: no second-order serial correlation
```

# References
- Arellano, M., & Bond, S. (1991). Some tests of specification for panel data. *Review of Economic Studies*, 58(2), 277-297.
"""
function ar_test(model::DynamicPanelResult, order::Int, id::Vector, time::Vector)
    order >= 1 || throw(ArgumentError("`order` must be at least 1, got $order."))
    # Input validation
    if length(id) != model.n_obs || length(time) != model.n_obs
        error("Length of 'id' and 'time' must match the number of observations in the model.")
    end

    # Extract necessary components
    res = model.residuals
    X = model.X
    Z = model.Z
    W = model.W
    V = model.vcov

    # The test is always run on the equation in first differences. System GMM's level
    # rows are excluded; :fod fits carry the differenced data separately.
    fd = get(model.metadata, :fd, nothing)
    if fd === nothing
        info = get(model.metadata, :panel_info, nothing)
        rows = info === nothing ? (1:model.n_obs) : findall(r -> !get(r, :is_level, false), info)
        e, Xe, e_id, e_time = res[rows], X[rows, :], id[rows], time[rows]
    else
        e, Xe = fd.y - fd.X * model.coef, fd.X
        e_id, e_time = [r.id for r in fd.info], [r.time for r in fd.info]
    end
    # the whole panel's calendar, unless the caller's `time` is coded differently
    calendar = get(model.metadata, :valid_times, nothing)
    period_of = if calendar !== nothing && issubset(e_time, calendar)
        _make_time_map(calendar)
    else
        _period_map(vcat(time, e_time))
    end
    e_lag = _lag_vector(e, e_id, [period_of[t] for t in e_time], order)
    numerator = dot(e, e_lag)

    method = get(model.metadata, :method, "")
    if !model.robust &&
        fd === nothing &&
        startswith(method, "1-step") &&
        occursin("Difference", method)
        # Homoskedastic one-step: Var(Δv_i) = σ²H_i replaces êᵢêᵢ', as in Stata's `xtabond`.
        periods = [period_of[t] for t in e_time]
        h_lag =
            2 .* e_lag .- _lag_vector(e_lag, e_id, periods, 1) .-
            _lag_vector(e_lag, e_id, periods, -1)
        h_lag .*= _per_dof(e, length(e) - size(X, 2)) / 2
        term1 = dot(e_lag, h_lag)
        q = Z' * h_lag
    else
        # Per-individual cross moments cᵢ = êᵢ'ê_{i,-m} (eq. 8 sums squared
        # *cluster* moments, not squared per-observation products).
        cross = Dict{eltype(id),Float64}()
        for i in eachindex(e)
            cross[e_id[i]] = get(cross, e_id[i], 0.0) + e[i] * e_lag[i]
        end
        term1 = sum(abs2, values(cross); init=0.0)
        q = Z' * [get(cross, id[i], 0.0) * res[i] for i in eachindex(id)]
    end

    ZtX = Z' * X
    M = _sym_inv(ZtX' * W * ZtX)
    Xel = Xe' * e_lag  # ê₋ₘ'X, as a column vector
    term2 = -2 * dot(Xel, M * ZtX' * W * q)
    term3 = dot(Xel, V * Xel)
    total_variance = term1 + term2 + term3

    # Handle edge case: non-positive variance
    if total_variance <= 0
        return DynamicPanelTest("Arellano-Bond AR($order)", NaN, 0, NaN)
    end

    # Compute z-statistic and p-value
    z_stat = numerator / sqrt(total_variance)
    pvalue = 2.0 * ccdf(Normal(), abs(z_stat))

    test_result = DynamicPanelTest("Arellano-Bond AR($order)", z_stat, 0, pvalue)
    ar_tests = get!(model.metadata, :ar_tests, Dict{Int,DynamicPanelTest}())
    ar_tests[order] = test_result

    return test_result
end

"""
    wald_test(model::DynamicPanelResult, R::AbstractMatrix{<:Real}, r::AbstractVector{<:Real})

Performs a Wald test on the coefficients of a `DynamicPanelResult` model.

# Arguments
- `model::DynamicPanelResult`: The estimated dynamic panel model containing coefficients and variance-covariance matrix.
- `R::Matrix{Float64}`: Restriction matrix specifying linear constraints on the coefficients.
- `r::Vector{Float64}`: Vector of hypothesized values corresponding to the restrictions.

# Returns
- `DynamicPanelTest`: Struct containing the test name, Wald statistic, degrees of freedom, and p-value.

The test relies on an unbiased estimate and its standard errors, so it rejects true hypotheses
too often in small samples, with many instruments or with weak ones.
[`robust_test`](@ref) does not have this problem.

# Example
```julia
wald_test(m, [1.0 0.0], [0.0])  # H0: the first coefficient is zero
```
"""
function wald_test(model::DynamicPanelResult, R::AbstractMatrix{<:Real}, r::AbstractVector{<:Real})
    R_ind, r_ind = _independent_restrictions(model, R, r)
    k = length(r_ind)
    diff = R_ind * model.coef - r_ind
    RVR = R_ind * model.vcov * R_ind'
    # restrictions without a positive estimated variance cannot be tested (NaN: no residual
    # degrees of freedom)
    all(isfinite, RVR) && eigmin(Symmetric(_unit_diagonal(RVR))) > 1e-12 ||
        return DynamicPanelTest("Wald Test", NaN, k, NaN)
    wald_stat = dot(diff, _sym_inv(RVR) * diff)
    df = k
    pvalue = ccdf(Chisq(df), wald_stat)

    return DynamicPanelTest("Wald Test", wald_stat, df, pvalue)
end

# The same restrictions as `R β = r`, with linearly independent rows.
# `units` rescales the coefficients.
function _independent_restrictions(model, R, r; units=ones(length(model.coef)))
    if size(R) != (length(r), length(model.coef))
        error(
            "Dimension mismatch: R must have $(length(r)) rows and $(length(model.coef)) columns."
        )
    end
    any(!iszero, R) || throw(ArgumentError("`R` has no nonzero element: nothing to test."))
    R = Matrix{Float64}(R) ./ units'
    F = svd(R)
    U = F.U[:, 1:count(>(1e-10 * maximum(F.S)), F.S)]
    isapprox(U * (U' * r), r; atol=1e-8, rtol=1e-8) ||
        throw(ArgumentError("The restrictions in `R β = r` contradict each other."))
    return U' * R, U' * r
end

"""
    goodness_of_fit(model::DynamicPanelResult) -> Float64

Calculates the goodness-of-fit (R²) for a `DynamicPanelResult` model.

# Arguments
- `model::DynamicPanelResult`: The dynamic panel model result object containing observed and fitted values.

# Returns
- `Float64`: The R² value representing the proportion of variance explained by the model.

# Example
```julia
goodness_of_fit(m)  # squared correlation of actual and fitted values
```
"""
function goodness_of_fit(model::DynamicPanelResult)
    return StatsAPI.r2(model)
end

"""
    check_proliferation(model::DynamicPanelResult) -> String

Checks for potential instrument proliferation in a dynamic panel model.

# Arguments
- `model::DynamicPanelResult`: The fitted dynamic panel model containing the number of instruments (`n_instruments`) and groups (`n_groups`).

# Returns
- `String`: A message indicating whether the number of instruments is acceptable or exceeds the number of groups, with a warning if proliferation may bias results.

# Example
```julia
check_proliferation(m)
```

# References
- Roodman, D. (2009). How to do xtabond2. *Stata Journal*, 9(1), 86-136.
"""
function check_proliferation(model::DynamicPanelResult)
    # Compute ratio
    ratio = model.n_instruments / model.n_groups
    msg = "Instruments: $(model.n_instruments), Groups: $(model.n_groups) (Ratio: $(round(ratio, digits=2)))"

    # Warning if instruments exceed groups
    if model.n_instruments > model.n_groups
        return "WARNING: " *
               msg *
               "\n -> Number of instruments exceeds groups. Results might be biased."
    end

    return "OK: " * msg
end

"""
    jarque_bera_test(model::DynamicPanelResult)

Performs the Jarque-Bera test for normality on the residuals of a `DynamicPanelResult` model.
For `SystemGMM` only the residuals of the differenced equation are used: those of the level
equation contain the individual effect.

# Arguments
- `model::DynamicPanelResult`: The fitted dynamic panel model whose residuals are tested.

# Returns
- `DynamicPanelTest`: A structure containing the test name, test statistic, degrees of freedom, and p-value.

# Example
```julia
jarque_bera_test(m)  # H0: normal residuals; a rough guide for panel data
```

# References
- Jarque, C. M., & Bera, A. K. (1980). Efficient tests for normality, homoscedasticity and serial independence of regression residuals. *Economics Letters*, 6(3), 255-259.
"""
function jarque_bera_test(model::DynamicPanelResult)
    e = _diff_residuals(model)
    n = length(e)
    jb_stat = (n / 6.0) * (skewness(e)^2 + 0.25 * kurtosis(e)^2)
    pvalue = ccdf(Chisq(2), jb_stat)

    return DynamicPanelTest("Jarque-Bera", jb_stat, 2, pvalue)
end

# Residuals of the transformed equation; System GMM level residuals contain the individual effect.
function _diff_residuals(model)
    info = get(model.metadata, :panel_info, nothing)
    info === nothing && return model.residuals
    return model.residuals[[!get(r, :is_level, false) for r in info]]
end

"""
Compute the lagged version of a vector within groups identified by `id`.

# Arguments
- `v::Vector`: The input values to lag.
- `id::Vector`: Group identifiers corresponding to each element in `v`.
- `time::Vector`: Time indices corresponding to each element in `v`.
- `k::Int`: The lag amount (number of time steps to shift).

# Returns
- `Vector`: A vector of the same length as `v` with lagged values; entries without a corresponding lag are zero.
"""
function _lag_vector(v::Vector, id::Vector, time::Vector, k::Int)
    idx_map = _id_time_index(id, time)
    return _lag_vector(v, id, time, k, idx_map)
end

"""
    _lag_vector(v, id, time, k, idx_map)

Same as `_lag_vector(v, id, time, k)`, but reuses a precomputed `(id, time) =>
row` index map (see [`_id_time_index`](@ref)) instead of rebuilding it —
callers lagging several columns against the same `(id, time)` (e.g.
`ar_test`'s per-regressor loop) should build the map once and pass it in.
"""
function _lag_vector(v::Vector, id::Vector, time::Vector, k::Int, idx_map::Dict)
    n = length(v)
    v_lagged = zeros(eltype(v), n)
    for i in 1:n
        target = (id[i], time[i] - k)
        if haskey(idx_map, target)
            v_lagged[i] = v[idx_map[target]]
        end
    end
    return v_lagged
end

"""
    _id_time_index(id::Vector, time::Vector)

Build a `(id, time) => row` index map for a panel, concretely typed on
`eltype(id)`/`eltype(time)` (rather than `Any`) so lookups avoid boxing.
"""
function _id_time_index(id::Vector, time::Vector)
    idx_map = Dict{Tuple{eltype(id),eltype(time)},Int}()
    for i in eachindex(id, time)
        idx_map[(id[i], time[i])] = i
    end
    return idx_map
end

"""
    diagnose(model::DynamicPanelResult; id=nothing, time=nothing)

Run GMM diagnostics on a `DynamicPanelResult` object and return a dictionary of results.

# Arguments
- `model::DynamicPanelResult`: The fitted dynamic panel model to diagnose.
- `id`: Optional vector identifying individual units for AR tests.
- `time`: Optional vector identifying time periods for AR tests.

# Returns
- `Dict{Symbol, Any}`: Contains results of Sargan test, AR tests (if `id` and `time` provided), 
  Jarque-Bera test, and pseudo R².

# Example
```julia
diagnose(m; id=id, time=time)
```

# References
- Arellano, M., & Bond, S. (1991). Some tests of specification for panel data. *Review of Economic Studies*, 58(2), 277-297.
"""
function diagnose(model::DynamicPanelResult; id=nothing, time=nothing)
    # Use panel info from metadata if id/time not provided
    if isnothing(id) && haskey(model.metadata, :panel_info)
        id = [row.id for row in model.metadata[:panel_info]]
    end
    if isnothing(time) && haskey(model.metadata, :panel_info)
        time = [row.time for row in model.metadata[:panel_info]]
    end

    # Header
    println("=" ^ 60)
    println("      GMM DIAGNOSTIC REPORT")
    println("=" ^ 60)
    results = Dict{Symbol,Any}()

    # Sargan
    st = sargan_test(model)
    results[:sargan] = st
    @printf("%-28sstat = %8.3f, p-val = %6.4f\n", st.test_name * ":", st.stat, st.pvalue)

    # AR Tests
    if !isnothing(id) && !isnothing(time)
        ar1 = ar_test(model, 1, id, time)
        ar2 = ar_test(model, 2, id, time)
        results[:ar1] = ar1
        results[:ar2] = ar2
        @printf("AR(1) test (serial corr):   stat = %8.3f, p-val = %6.4f\n", ar1.stat, ar1.pvalue)
        @printf("AR(2) test (serial corr):   stat = %8.3f, p-val = %6.4f\n", ar2.stat, ar2.pvalue)
    else
        println("AR tests skipped (provide 'id' and 'time' vectors).")
    end

    # Jarque-Bera
    jb = jarque_bera_test(model)
    results[:jarque_bera] = jb
    @printf("Jarque-Bera (normality):    stat = %8.3f, p-val = %6.4f\n", jb.stat, jb.pvalue)

    # Pseudo R2
    r2 = goodness_of_fit(model)
    results[:pseudo_r2] = r2
    println("-" ^ 60)
    println(check_proliferation(model))
    println("=" ^ 60)

    return results
end

"""
    robust_confint(model, name; level=0.95, method=:KJ, grid=nothing)

Confidence set for the coefficient `name` that stays valid when the instruments are weak, for
example with a very persistent dependent variable, where [`confint`](@ref) covers too rarely.

With `method=:S` it inverts the S test of Stock and Wright (2000): for each value `b` in `grid`
the continuously updated GMM objective with cluster-robust weight is minimised over the other
coefficients, and `b` is kept if the minimum does not exceed the `level` quantile of χ² with
`instruments - coefficients + 1` degrees of freedom.

The objective often has several local minima, possibly at infinity, so it is minimised over
directions on the unit sphere from many deterministic starts. No method can guarantee the
smallest minimum of such a function, but against a brute-force search over all directions on 60
random panels (3060 values, weak and strong instruments) the set was the same every time.

The set has asymptotically at least the stated coverage whether or not the coefficient is well
identified (for the other coefficients see Kleibergen and Mavroeidis, 2009). The price is
width: it can be much wider than `confint`, consist of several pieces, or be unbounded. An
empty set means the overidentifying restrictions are rejected for every value.

The default `method=:KJ` is usually narrower. It combines the K statistic of Kleibergen (2005),
which has one degree of freedom, with `J = S - K`, and keeps `b` if neither rejects. With
`α = 1 - level`, K is tested at `0.8α` and J at `0.2α`; J guards against the spurious
acceptances of K where the objective is flat.

# Arguments
- `model::DynamicPanelResult`: a fitted model with fewer instruments than groups (use
  `collapse=true` or `max_lag` otherwise).
- `name::AbstractString`: a coefficient name, e.g. `"L.y"`.
- `level::Real=0.95`: confidence level.
- `method::Symbol=:KJ`: `:KJ` (Kleibergen) or `:S` (Stock-Wright).
- `grid`: increasing values to test; by default 401 points within 10 standard errors.

# Returns
A `NamedTuple` `(intervals, truncated)`. `intervals` is a vector of `(lower, upper)` pairs, up to
the grid spacing. `truncated` is `true` if the set reaches an end of the grid and may go further.

# Example
```julia
robust_confint(m, "L.y")
```

# References
- Stock, J. H., & Wright, J. H. (2000). GMM with weak identification. *Econometrica*, 68(5), 1055-1096.
- Kleibergen, F. (2005). Testing parameters in GMM without assuming that they are identified.
  *Econometrica*, 73(4), 1103-1123.
- Kleibergen, F., & Mavroeidis, S. (2009). Weak instrument robust tests in GMM and the new
  Keynesian Phillips curve. *Journal of Business & Economic Statistics*, 27(3), 293-311.
"""
function robust_confint(
    model::DynamicPanelResult,
    name::AbstractString;
    level::Real=0.95,
    method::Symbol=:KJ,
    grid=nothing,
)
    j = findfirst(==(name), model.coef_names)
    j === nothing && throw(ArgumentError("No coefficient '$name' in $(model.coef_names)."))
    0 < level < 1 || throw(ArgumentError("`level` must be between 0 and 1, got $level."))
    _check_robust(model, method)
    q, k = model.n_instruments, length(model.coef)
    if grid === nothing
        se = stderror(model)[j]
        grid = range(model.coef[j] - 10se, model.coef[j] + 10se; length=401)
    end
    issorted(grid) && length(grid) > 1 || throw(ArgumentError("`grid` must be increasing."))

    a, B = _cluster_moments(model)
    free = setdiff(1:k, j)
    df_J, α = q - k, 1 - level
    accepts = if method == :S
        (S, K) -> S <= quantile(Chisq(df_J + 1), level)
    elseif df_J == 0  # exactly identified: nothing left for J
        (S, K) -> K <= quantile(Chisq(1), level)
    else
        (S, K) -> K <= quantile(Chisq(1), 1 - 0.8α) && S - K <= quantile(Chisq(df_J), 1 - 0.2α)
    end

    B_free = B[free]
    scatter = _scattered_starts(length(free) + 1)
    accepted = falses(length(grid))
    best = Vector{Any}(nothing, length(grid))
    function try_starts!(i, starts)
        basis = _cue_basis(a - grid[i] * B[j], B_free)
        for start in starts
            # for :S any minimum below the critical value settles the question
            method == :S && accepted[i] && return nothing
            fit = _min_cue(start, zero(a), basis, eachindex(basis))
            (best[i] === nothing || fit.S < best[i].S) || continue
            best[i] = fit
            accepted[i] = accepts(fit.S, _k_statistic(fit, B))
        end
    end
    for i in eachindex(grid)
        starts = [_gmm_start(a - grid[i] * B[j], B_free, model.W)]
        i > 1 && !isempty(free) && push!(starts, best[i - 1].θ)
        # the full search on every tenth value; neighbours pass the good minima on
        i % 10 == 1 && append!(starts, scatter)
        try_starts!(i, starts)
    end
    for i in (isempty(free) ? 0 : length(grid) - 1):-1:1
        try_starts!(i, [best[i + 1].θ])
    end

    intervals = Tuple{Float64,Float64}[]
    for i in eachindex(accepted)
        accepted[i] || continue
        if i > firstindex(accepted) && accepted[i - 1]
            intervals[end] = (intervals[end][1], grid[i])
        else
            push!(intervals, (grid[i], grid[i]))
        end
    end
    isempty(intervals) &&
        @warn "Empty confidence set for '$name': no value in `grid` is consistent with the overidentifying restrictions (see `sargan_test`), or the grid misses the set."
    return (intervals=intervals, truncated=first(accepted) || last(accepted))
end

"""
    robust_test(model, R, r; method=:KJ)

Test the linear restrictions `R β = r` with the moment conditions themselves instead of the
estimate and its standard errors. Unlike [`wald_test`](@ref) it keeps its level when the
estimate is biased or the instruments are weak. It is the test that [`robust_confint`](@ref)
inverts, for one or several coefficients.

With `method=:S` (Stock and Wright, 2000) the statistic is the continuously updated GMM
objective, with cluster-robust weight, minimised over the coefficients that `R β = r` leaves
free. Under H0 it is at most χ² with `instruments - coefficients + restrictions` degrees of
freedom. It also rejects when the instruments are invalid.

With the default `method=:KJ` (Kleibergen, 2005) the statistic is K, which is χ² with as many
degrees of freedom as there are restrictions and usually has more power. It is combined with `J = S - K`:
the p-value is `min(p_K / 0.8, p_J / 0.2)`.

# Arguments
- `model::DynamicPanelResult`: a fitted model with fewer instruments than groups.
- `R::AbstractMatrix`, `r::AbstractVector`: the restrictions, as in `wald_test`.
- `method::Symbol=:KJ`: `:KJ` or `:S`.

# Returns
- `DynamicPanelTest`: test name, statistic, degrees of freedom and p-value.

# Example
```julia
robust_test(m, [1.0 0.0; 0.0 1.0], [0.0, 0.0])  # H0: both coefficients are zero
```

# References
- Stock, J. H., & Wright, J. H. (2000). GMM with weak identification. *Econometrica*, 68(5), 1055-1096.
- Kleibergen, F. (2005). Testing parameters in GMM without assuming that they are identified.
  *Econometrica*, 73(4), 1103-1123.
"""
function robust_test(
    model::DynamicPanelResult,
    R::AbstractMatrix{<:Real},
    r::AbstractVector{<:Real};
    method::Symbol=:KJ,
)
    _check_robust(model, method)
    a, B = _cluster_moments(model)
    # coefficients in units that make all B[l] equally long, so that the null space is well scaled
    units = norm.(B)
    R_ind, r_ind = _independent_restrictions(model, R, r; units=units)
    combine(c) = sum(c[l] / units[l] * B[l] for l in eachindex(B))
    H0 = a - combine(R_ind \ r_ind)
    B_free = [combine(c) for c in eachcol(nullspace(R_ind))]

    basis = _cue_basis(H0, B_free)
    starts = [[_gmm_start(H0, B_free, model.W)]; _scattered_starts(length(basis))]
    fits = [_min_cue(start, zero(a), basis, eachindex(basis)) for start in starts]
    best = fits[argmin([fit.S for fit in fits])]

    n_restrictions, df_J = length(r_ind), model.n_instruments - length(model.coef)
    if method == :S
        df = df_J + n_restrictions
        return DynamicPanelTest("Stock-Wright S", best.S, df, ccdf(Chisq(df), best.S))
    end
    K = _k_statistic(best, B)
    p = ccdf(Chisq(n_restrictions), K)
    if df_J > 0
        p = min(p / 0.8, ccdf(Chisq(df_J), max(best.S - K, 0.0)) / 0.2, 1.0)
    end
    return DynamicPanelTest("Kleibergen K-J", K, n_restrictions, p)
end

function _check_robust(model, method)
    method in (:S, :KJ) || throw(ArgumentError("`method` must be :S or :KJ, got :$method."))
    q = model.n_instruments
    q < model.n_groups || throw(
        ArgumentError(
            "Needs fewer instruments ($q) than groups ($(model.n_groups)); use `collapse=true` or `max_lag`.",
        ),
    )
    return nothing
end

# Cluster moments a_i - B_i θ, with a = [Z_i'y_i] and B[l] = [Z_i'X_i[:, l]]
function _cluster_moments(model)
    ranges = _cluster_ranges(model.metadata[:panel_info])
    Z = Matrix(model.Z)
    moments(v) = reduce(hcat, [view(Z, r, :)' * view(v, r) for r in ranges])
    return moments(model.y), [moments(view(model.X, :, l)) for l in axes(model.X, 2)]
end

# With the tested coefficients fixed the moments are H0 - Σ θ_l B_free[l], so they are
# proportional to -Σ γ_l basis[l] with θ = γ_free/γ_1 (up to the scaling to unit length). S
# ignores the scale of the moments, so γ runs over the unit sphere, which also covers minima
# that lie at infinity in θ.
_cue_basis(H0, B_free) = [[-H0 / norm(H0)]; [Bl / norm(Bl) for Bl in B_free]]

# Unit axes and a deterministic scatter; several local minima are common.
function _scattered_starts(directions)
    axis(m) = [Float64(l == m) for l in 1:directions]
    scatter(n) = [sin(12.9898n + 78.233l) for l in 1:directions]
    return [axis.(1:directions); scatter.(1:(directions == 1 ? 0 : 10directions))]
end

# The direction of the GMM estimate of the free coefficients.
function _gmm_start(H0, B_free, W)
    isempty(B_free) && return [1.0]
    G = reduce(hcat, [vec(sum(Bl; dims=2)) for Bl in B_free])
    θ = _sym_inv(G' * W * G) * (G' * W * vec(sum(H0; dims=2)))
    return [norm(H0); θ .* norm.(B_free)]
end

# Continuously updated GMM objective S = g'(Σ m_i m_i')⁻¹g with m = a - Σ θ_l B_l, minimised
# over the direction of θ[free] by damped Newton (θ is kept at unit length). With
# λ = (Σ m_i m_i')⁻¹g, w = 1 - M'λ, C = [B_l'λ] and D = [B_l w], half the gradient is -D'λ and
# half the Hessian is E'WE - C'C where E = MC - D.
function _min_cue(θ, a, B, free; maxiter::Int=100)
    function evaluate(θ)
        M = copy(a)
        for l in eachindex(B)
            M .-= θ[l] .* B[l]
        end
        g = vec(sum(M; dims=2))
        W = _sym_inv(M * M')
        λ = W * g
        return dot(g, λ), M, W, λ
    end
    θ = θ / norm(θ)
    S, M, W, λ = evaluate(θ)
    length(free) == 1 && return (; S, θ, M, W, λ)  # a point, nothing to search
    for _ in 1:maxiter
        C = reduce(hcat, [B[l]' * λ for l in free])
        weights = 1 .- M' * λ
        D = reduce(hcat, [B[l] * weights for l in free])
        E = M * C - D
        descent = D' * λ
        step = _newton_step(E' * W * E - C' * C, descent)
        dot(step, descent) > 1e-9 || break  # nothing left to gain
        scale, improved = 1.0, false
        while scale > 1e-6
            trial = copy(θ)
            trial[free] .+= scale .* step
            trial ./= norm(trial)
            S_new, M_new, W_new, λ_new = evaluate(trial)
            if S_new < S - 1e-10
                θ, S, M, W, λ, improved = trial, S_new, M_new, W_new, λ_new, true
                break
            end
            scale /= 2
        end
        improved || break
    end
    return (; S, θ, M, W, λ)
end

# H⁻¹r with the eigenvalues of H made positive, so the step always goes downhill.
function _newton_step(H, r)
    d = _scales(H)
    values, vectors = _eigen(H ./ (d .* d'))
    floor = 1e-8 * maximum(abs, values)
    return (vectors * ((vectors' * (r ./ d)) ./ max.(abs.(values), floor))) ./ d
end

# Kleibergen (2005): the score projected on the Jacobian D, adjusted for its correlation with
# the moments. D'λ is (minus half) the gradient of S.
function _k_statistic(fit, B)
    weights = 1 .- fit.M' * fit.λ
    D = reduce(hcat, [Bl * weights for Bl in B])
    score = D' * fit.λ
    return dot(score, _sym_inv(D' * fit.W * D) * score)
end
