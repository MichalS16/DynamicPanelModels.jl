# src/estimation.jl

# `ColumnNorm` appeared in Julia 1.7; 1.6 spells column pivoting `Val(true)`.
const _PIVOT = @static VERSION >= v"1.7" ? ColumnNorm() : Val(true)

"""
    estimate(model::AbstractDynamicPanelModel, diff_data::NamedTuple;
             steps::Int=model.steps, robust::Bool=model.robust,
             collapse::Bool=false, max_lags::Int=999)

Estimate a dynamic panel GMM model (Difference or System GMM).

By default, `steps` and `robust` are taken from the `model` specification
(e.g. `DifferenceGMM(robust=true, steps=2)`); passing them explicitly as
keyword arguments to `estimate`/`fit` overrides the model's settings.

# Arguments
- `model::AbstractDynamicPanelModel`: Either `DifferenceGMM` or `SystemGMM`.
- `diff_data::NamedTuple`: Preprocessed panel data with fields:
    - `y`: Response vector (differenced if needed)
    - `X`: Design matrix
    - `coef_names`: Names of regressors
    - `panel_info`: Row metadata (`id`, `time`, `is_level`)
    - `n_obs`: Number of observations
    - `id_time_to_y`: Dict mapping id => Dict(time => y)
    - `id_time_to_diff_y`: Dict mapping id => Dict(time => Δy)
    - `valid_times`: Vector of observed time periods
- Keyword arguments:
    - `steps::Int`: Number of GMM steps (1 or 2). Defaults to `model.steps`.
    - `robust::Bool`: Use robust (cluster-sandwich) standard errors. Defaults to `model.robust`.
    - `windmeijer::Bool`: When `steps == 2 && robust`, apply the Windmeijer (2005)
      finite-sample correction instead of the naive two-step sandwich. Defaults to
      `model.windmeijer`. Has no effect for one-step estimation.
    - `collapse::Bool=false`: Collapse instruments to one column per lag.
    - `max_lags::Int=999`: Maximum instrument lag count per period.
    - `min_lag::Int=1`, `max_lag::Int=typemax(Int)`: bounds on the instrument lag order.
    - `drop_collinear::Bool=true`: drop linearly dependent instrument columns (as `xtabond2`).

# Returns
- `DynamicPanelResult`: Contains coefficients, standard errors, residuals, fitted values, instruments, and diagnostics.

# Example
```julia
data = get_diff_data(df, :id, :time, "y ~ lag(y) + x", DifferenceGMM(); exog=["x"])
estimate(DifferenceGMM(robust=true), data)
```

# References
- Arellano, M., & Bond, S. (1991). Some tests of specification for panel data. *Review of Economic Studies*, 58(2), 277-297.
- Roodman, D. (2009). How to do xtabond2. *Stata Journal*, 9(1), 86-136.
"""
function estimate(
    model::AbstractDynamicPanelModel,
    diff_data::NamedTuple;
    steps::Int=_model_steps(model),
    robust::Bool=_model_robust(model),
    windmeijer::Bool=_model_windmeijer(model),
    collapse::Bool=false,
    max_lags::Int=999,
    min_lag::Int=1,
    max_lag::Int=typemax(Int),
    drop_collinear::Bool=true,
)
    _validate_steps(steps)
    if model isa SystemGMM && steps == 1 && !robust
        @warn "One-step SystemGMM standard errors without robust=true are usually too small (the level errors contain the individual effect). Use robust=true." maxlog =
            1
    end

    if steps == 2 && !robust
        @warn "Two-step standard errors without robust=true are much too small (no Windmeijer correction). Use robust=true." maxlog =
            1
    end

    # Extract data
    y = diff_data.y
    X = diff_data.X
    coef_names = diff_data.coef_names
    n_obs, n_regressors = size(X)

    # Check sufficient observations
    if n_obs < n_regressors
        error("Insufficient observations ($n_obs) for $n_regressors regressors.")
    end

    # Collinear regressors can't be silently dropped like a redundant
    # instrument column, so this errors instead of calling `_drop_collinear_columns`.
    _check_full_rank(X, coef_names)

    # Build instruments
    Z = build_instruments(
        model, diff_data; collapse=collapse, max_lags=max_lags, min_lag=min_lag, max_lag=max_lag
    )
    _warn_many_instruments(size(Z, 2))
    # Drop linearly dependent instrument columns (as xtabond2 does automatically);
    # collinear instruments add nothing and destabilize the weighting matrix.
    if drop_collinear
        Z = _drop_collinear_columns(Z)
    end
    n_instruments = size(Z, 2)

    # Check identification
    if n_instruments < n_regressors
        error("Model under-identified. Instruments ($n_instruments) < Regressors ($n_regressors).")
    end

    if robust && diff_data.n_groups <= n_regressors
        @warn "Only $(diff_data.n_groups) group(s) for $n_regressors coefficients: cluster-robust standard errors are meaningless." maxlog =
            1
    end

    if steps == 2 && n_instruments > diff_data.n_groups
        @warn "More instruments ($n_instruments) than groups ($(diff_data.n_groups)): the " *
            "two-step weighting matrix is singular and a generalized inverse is used. " *
            "Reduce instruments with `collapse=true` or `max_lag`." maxlog = 1
    end

    # Solve GMM
    result = _solve_gmm(y, X, Z, diff_data, coef_names, steps, robust, windmeijer, model)
    model isa SystemGMM && !collapse && _warn_persistent(result, diff_data)
    model isa DifferenceGMM && _check_first_stage!(result, diff_data)
    return result
end

# Said before the dense q×q work, which can take hours.
function _warn_many_instruments(q)
    q > 5000 &&
        @warn "$q instruments: estimation will be very slow and biased towards OLS. Use `collapse=true` or `max_lag`." maxlog =
            1
    return nothing
end

# Columns of `X` that are lags of the dependent variable.
function _y_lag_columns(result, diff_data)
    haskey(diff_data, :formula) || return Int[]
    # `parse_formula`, not `string`: an `@formula` prints transforms as `:(log(y))`.
    depvar = first(parse_formula(diff_data.formula))
    return [
        i for (i, name) in enumerate(result.coef_names) if
        occursin(r"^L\d*\.", name) && last(split(name, '.'; limit=2)) == depvar
    ]
end

# Many System GMM instruments bias persistent estimates and understate their uncertainty.
function _warn_persistent(result, diff_data)
    lags = _y_lag_columns(result, diff_data)
    persistence = sum(result.coef[lags]; init=zero(eltype(result.coef)))
    if persistence >= 0.9
        @warn "The dependent variable is very persistent ($(round(persistence; digits=2))). System GMM confidence intervals are then too narrow; use `robust_confint` or collapse=true." maxlog =
            1
    end
    return nothing
end

# Effective first-stage F (Montiel Olea & Pflueger, 2013), cluster-robust, with its 5% critical
# value for a worst-case relative bias of 10%. It needs a single endogenous regressor, so it is
# only computed when every regressor other than the lag of y is in `exog`.
function _check_first_stage!(result, diff_data)
    lags = _y_lag_columns(result, diff_data)
    length(lags) == 1 || return nothing
    lag = only(lags)
    exog_idx = get(diff_data, :exog_idx, Int[])
    sort(vcat(lag, exog_idx)) == 1:size(result.X, 2) || return nothing

    # The instruments net of the exogenous regressors W are [Z W] * T, and Q = [Z W] * A is an
    # orthonormal basis of them. Only cross products are formed, not these large matrices.
    # `T` gives the instruments unit length, so that the rank does not depend on units.
    W, x = result.X[:, exog_idx], result.X[:, lag]
    ZW = hcat(result.Z, sparse(W))
    C = Matrix(ZW' * ZW)
    z, w = 1:size(result.Z, 2), (size(result.Z, 2) + 1):size(ZW, 2)
    P = _sym_inv(C[w, w])
    x -= W * (P * (W' * x))
    T = [I; -P * C[w, z]] ./ _scales(C)[z]'
    values, vectors = _eigen(T' * C * T)
    keep = findall(>(1e-10 * maximum(values)), values)
    isempty(keep) && return nothing
    A = T * (vectors[:, keep] * Diagonal(inv.(sqrt.(values[keep]))))
    π = A' * (ZW' * x)
    v = x - ZW * (A * π)
    Ω = A' * calculate_clustered_weight_matrix(ZW, v, diff_data.panel_info, diff_data.n_groups) * A
    trΩ = tr(Ω)
    trΩ > 0 || return nothing

    F = sum(abs2, π) / trΩ
    b = 10.0  # 1 / tolerated relative bias
    Keff = trΩ^2 * (1 + 2b) / (sum(abs2, Ω) + 2b * trΩ * eigmax(Symmetric(Ω)))
    critical = quantile(NoncentralChisq(Keff, b * Keff), 0.95) / Keff
    result.metadata[:first_stage_F] = F
    result.metadata[:first_stage_critical] = critical
    if F < critical
        @warn "Weak instruments: effective first-stage F = $(round(F; digits=1)) is below its critical value $(round(critical; digits=1)). Estimates and the usual confidence intervals are not reliable; use `robust_confint`." maxlog =
            1
    end
    return nothing
end

# Defaults for `steps`/`robust`/`windmeijer` sourced from the model spec.
# DifferenceGMM and SystemGMM carry these fields; estimators without them
# (e.g. AndersonHsiao) fall back to `default` via the abstract-type method.
_model_field(model::Union{DifferenceGMM,SystemGMM}, field::Symbol, default) = getfield(model, field)
_model_field(::AbstractDynamicPanelModel, ::Symbol, default) = default

_model_steps(model::AbstractDynamicPanelModel) = _model_field(model, :steps, 1)
_model_robust(model::AbstractDynamicPanelModel) = _model_field(model, :robust, true)
_model_windmeijer(model::AbstractDynamicPanelModel) = _model_field(model, :windmeijer, true)

"""
    _one_step_variance(model_type, res1, n_obs, n_reg) -> Real

σ² used to scale the one-step non-robust variance (`σ² * bread1`) and the
one-step Sargan J-statistic (`e'ZWZ'e / σ²`, see `_solve_gmm`) for every
estimator — each one-step weight matrix is only a scalar multiple of the
moment covariance inverse, so both quantities need this explicit scale.

For `DifferenceGMM`, `res1` are first-differenced residuals Δv̂, and the
one-step weight `inv(A)` (`A = sum_i Z_i'HZ_i`) is left arbitrarily scaled
(any positive scalar gives the same β1) — so the properly-scaled moment
covariance is `Ω1 = σ_v̂² * A`, not `A` itself. Since `Var(Δv_it) = 2σ_v²`
under the maintained iid-in-levels assumption, `σ_v̂²` carries an extra
factor of 2 relative to the plain residual variance (Arellano & Bond, 1991,
p.280). `SystemGMM` does the same using its transformed rows only;
`AndersonHsiao` and `:fod` use the plain residual variance (no factor of 2).
"""
_one_step_variance(::DifferenceGMM, res1, n_obs, n_reg) = _per_dof(res1, n_obs - n_reg) / 2
_one_step_variance(::AbstractDynamicPanelModel, res1, n_obs, n_reg) = _per_dof(res1, n_obs - n_reg)

# Residual variance; undefined without residual degrees of freedom.
_per_dof(e, dof) = dof > 0 ? dot(e, e) / dof : NaN

_is_fod(diff_data) = get(diff_data, :transform, :fd) == :fod

function _sigma2(model_type, diff_data, res1, n_obs, n_reg)
    if model_type isa SystemGMM
        # σ² of ε comes from the differenced rows only: level residuals also contain
        # the individual effect. The constant is not a parameter of those rows.
        r = res1[[!row.is_level for row in diff_data.panel_info]]
        return _per_dof(r, length(r) - (n_reg - 1)) / (_is_fod(diff_data) ? 1 : 2)
    end
    _is_fod(diff_data) && return _per_dof(res1, n_obs - n_reg)
    return _one_step_variance(model_type, res1, n_obs, n_reg)
end

"""
    _qr_rank(F; tol=1e-9) -> Int

Numerical rank from a pivoted QR factorization `F` (as produced by
`qr(M, _PIVOT)`): the number of `|diag(F.R)|` entries exceeding `tol`
relative to the largest. Shared by `_drop_collinear_columns` (instrument
matrix `Z`: drop the redundant columns) and `estimate`'s regressor check
(matrix `X`: collinearity can't be silently dropped, so it errors instead) —
both apply the same rank-revealing-QR/tolerance convention.
"""
function _qr_rank(F; tol::Real=1e-9)
    d = abs.(diag(F.R))
    isempty(d) && return 0
    return count(>(tol * maximum(d)), d)
end

# Unit-length columns, so that rank detection ignores the units of each variable.
_unit_cols(M) = M ./ map(n -> n == 0 ? one(n) : n, sqrt.(sum(abs2, M; dims=1)))

"""
    _check_full_rank(X, coef_names; tol=1e-9)

Ensure regressor matrix `X` has full column rank, via the same rank-revealing-QR
tolerance convention as `_drop_collinear_columns` (used below for the instrument
matrix `Z`). Collinear regressors can't be silently dropped like a redundant
instrument column — a regressor's coefficient is a target of estimation, not a
disposable moment condition — so this errors instead, naming the redundant
columns, rather than surfacing an opaque `LinearAlgebra.SingularException`
deep inside the GMM solver.
"""
function _check_full_rank(X, coef_names; tol::Real=1e-9)
    n_regressors = size(X, 2)
    F = qr(_unit_cols(X), _PIVOT)
    x_rank = _qr_rank(F; tol=tol)
    if x_rank < n_regressors
        error(
            "Regressors are collinear (rank $x_rank < $n_regressors regressors: " *
            "$(coef_names)). Remove $(join(coef_names[sort(F.p[(x_rank + 1):end])], ", ")). " *
            "A variable that does not change over time drops out of the differenced equation.",
        )
    end
end

"""
    _drop_collinear_columns(Z; tol=1e-9) -> SparseMatrixCSC

Return `Z` with linearly dependent columns removed. Uses a rank-revealing QR with column
pivoting; the retained columns span the same space and keep their original order. This mirrors the automatic
dropping of redundant instruments in Stata's `xtabond2`.
"""
function _drop_collinear_columns(Z::AbstractMatrix; tol::Real=1e-9)
    # Panels with gaps have many empty columns; without them the checks below stay small.
    used = findall(!iszero, vec(sum(abs2, Z; dims=1)))
    length(used) < size(Z, 2) && (Z = Z[:, used])
    p = size(Z, 2)
    p <= 1 && return Z
    # Cheap check first: a smallest singular value above 1e-5 (the Gram matrix squares it)
    # leaves no doubt about full rank, so the dense QR is not needed.
    eigmin(Symmetric(_unit_diagonal(Matrix(Z' * Z)))) > 1e-10 && return Z
    M = Matrix(Z)
    F = qr!(_unit_cols(M), _PIVOT)
    r = _qr_rank(F; tol=tol)
    r == p && return Z                     # full rank: nothing to drop
    keep = sort(F.p[1:r])
    return sparse(M[:, keep])
end

"""
    _solve_gmm(y, X, Z, diff_data, coef_names, steps, robust, windmeijer, model_type)

Internal solver for dynamic panel GMM estimation.

# Arguments
- `y::AbstractVector`: Dependent variable vector.
- `X::AbstractMatrix`: Regressor matrix.
- `Z::AbstractMatrix`: Instrument matrix.
- `diff_data`: Data structure containing panel information and differenced variables.
- `coef_names::Vector{String}`: Names of the coefficients.
- `steps::Int`: Number of GMM steps (1 or 2).
- `robust::Bool`: Whether to compute robust (cluster-sandwich) standard errors.
- `windmeijer::Bool`: When `steps == 2 && robust`, apply the Windmeijer finite-sample
  correction; when `false`, use the naive (uncorrected) two-step sandwich instead.
- `model_type`: Type of GMM model (e.g., difference or system).

# Returns
- `DynamicPanelResult`: Struct containing estimated coefficients, variance-covariance matrix, residuals, fitted values, J-test statistics, and diagnostic information.
"""
function _solve_gmm(y, X, Z, diff_data, coef_names, steps, robust, windmeijer, model_type)
    # Precomputations of dimensions and moments
    n_obs, n_reg = size(X)
    ZtX = Z' * X
    Zty = Z' * y

    # Initial One-Step GMM Estimation
    W1 = initial_weight_matrix(model_type, Z, diff_data)
    G1 = ZtX' * W1  # reused for bread1, β1, and (if one-step robust) the sandwich below
    # `_sym_inv` would turn an unidentified model into arbitrary but precise-looking estimates
    λ = eigvals(Symmetric(_unit_diagonal(G1 * ZtX)))
    first(λ) > 1e-12 * last(λ) ||
        error("The instruments do not identify all coefficients of $coef_names.")
    bread1 = _sym_inv(G1 * ZtX)
    β1 = bread1 * (G1 * Zty)
    res1 = y - X * β1
    β, W, final_bread = β1, W1, bread1
    is_windmeijer = false

    # Computed once and reused by both calculate_clustered_weight_matrix and
    # calculate_windmeijer_correction below (both would otherwise re-walk the
    # same panel_info to find the same cluster boundaries).
    ranges = _cluster_ranges(diff_data.panel_info)

    # Densified at most once and threaded through every call below:
    # calculate_clustered_weight_matrix and calculate_windmeijer_correction
    # would otherwise each independently call Matrix(Z) on the same sparse
    # instrument matrix, paying the conversion twice instead of once. Only
    # computed when actually needed (skipped for one-step, non-robust fits).
    Zd = (steps == 2 || robust || model_type isa SystemGMM) ? _densify(Z) : Z

    # Two-Step GMM
    if steps == 2
        # Second-Step Estimation
        Ω_clustered = calculate_clustered_weight_matrix(
            Zd, res1, diff_data.panel_info, diff_data.n_groups; ranges=ranges
        )
        W2 = _sym_inv(Ω_clustered)
        bread2 = _sym_inv(ZtX' * W2 * ZtX)
        β2 = bread2 * (ZtX' * W2 * Zty)
        β, W, final_bread = β2, W2, bread2

        # Variance-Covariance Matrix
        if robust && windmeijer
            # One-step robust (sandwich) covariance, used in the Windmeijer correction
            V1r = bread1 * (G1 * Ω_clustered * G1') * bread1
            # Windmeijer Finite-Sample Correction
            vcov = calculate_windmeijer_correction(
                Zd, X, res1, β2, ZtX, Zty, W2, bread2, V1r, diff_data.panel_info; ranges=ranges
            )
            is_windmeijer = true
        else
            # Naive (uncorrected) two-step sandwich, whether or not `robust` was
            # requested — without the Windmeijer correction there is no separate
            # "robust" two-step variance to fall back to; `bread2` already comes
            # from the efficient two-step weighting matrix.
            vcov = bread2
        end

    else
        # One-Step Variance
        if robust
            # Clustered Robust SEs
            Ω_clustered = calculate_clustered_weight_matrix(
                Zd, res1, diff_data.panel_info, diff_data.n_groups; ranges=ranges
            )
            vcov = bread1 * (G1 * Ω_clustered * G1') * bread1
        else
            # Homoskedastic SEs
            σ2 = _sigma2(model_type, diff_data, res1, n_obs, n_reg)
            vcov = σ2 * bread1
        end
    end

    # J-test computation (Sargan/Hansen)
    residuals = y - X * β
    fitted = X * β
    Zte = Z' * residuals
    j_stat = (Zte' * W * Zte)[1]
    # Every one-step weight matrix here (inv(A) for DifferenceGMM, (Z'Z)^-1
    # otherwise) is only a scalar multiple of the moment covariance inverse —
    # Ω1 = σ̂² * A or σ̂² * Z'Z under the maintained homoskedasticity — so,
    # unlike the two-step case (whose W2 = inv(Ω_clustered) is an actual
    # covariance estimate), the raw quadratic form above is not yet on the
    # asymptotic chi-squared scale: divide by σ̂² (Arellano & Bond, 1991;
    # the classical Sargan statistic e'Z(Z'Z)^-1Z'e / σ̂² for the (Z'Z)^-1 case).
    if steps == 1 && (robust || model_type isa SystemGMM)
        # Sargan needs homoskedastic errors, which `robust` does not assume and level errors
        # (they contain the individual effect) violate: it would reject correct models. Report
        # Hansen's J from the two-step weight instead, as `xtabond2` does.
        if !robust
            Ω_clustered = calculate_clustered_weight_matrix(
                Zd, res1, diff_data.panel_info, diff_data.n_groups; ranges=ranges
            )
        end
        W2 = _sym_inv(Ω_clustered)
        β2 = _sym_inv(ZtX' * W2 * ZtX) * (ZtX' * W2 * Zty)
        g = Zty - ZtX * β2
        j_stat = dot(g, W2 * g)
    elseif steps == 1
        j_stat /= _sigma2(model_type, diff_data, res1, n_obs, n_reg)
    end

    # Degrees of freedom for J-test = Instruments - Regressors
    df_j = size(Z, 2) - length(β)
    j_pval = df_j > 0 ? ccdf(Chisq(df_j), j_stat) : NaN

    # vcov is mathematically symmetric by construction in every branch above,
    # but chained generic (non-Symmetric-typed) `inv()` calls don't preserve
    # that exactly in floating point — most visible near weak identification
    # (e.g. SystemGMM, ρ close to 1). wald_test and ar_test both read the
    # full matrix (R*V*R', dot(x, V*x)), not just the diagonal, so a stray
    # off-diagonal asymmetry can leak into those statistics. Symmetrize
    # unconditionally; this is a no-op (up to float noise) whenever `vcov` is
    # already symmetric, so it costs nothing on the common path.
    vcov = (vcov + vcov') / 2

    # Compile metadata
    metadata = Dict{Symbol,Any}(
        :method => "$(steps)-step $(typeof(model_type))",
        :formula => get(diff_data, :formula, "N/A"),
        :panel_info => diff_data.panel_info,
        :first_step_residuals => Vector(res1),
        :valid_times => get(diff_data, :valid_times, nothing),
        :ar_tests => Dict{Int,DynamicPanelTest}(),
    )
    # Under :fod the AR tests still need residuals in first differences.
    _is_fod(diff_data) && (metadata[:fd] = diff_data.fd)

    # Return results
    return DynamicPanelResult(
        Vector(β),
        Matrix(vcov),
        Vector(residuals),
        Vector(fitted),
        diff_data.n_obs,
        diff_data.n_groups,
        size(Z, 2),
        coef_names,
        Matrix(X),
        Vector(y),
        Z,
        Matrix(W),
        j_stat,
        j_pval,
        is_windmeijer,
        metadata;
        robust=robust,
    )
end

# Densify once: row-slicing a SparseMatrixCSC per cluster/individual is far more
# expensive (each slice re-copies into a new sparse structure) than a single
# upfront conversion followed by cheap `@view`s into a dense matrix.
_densify(Z) = Z isa AbstractSparseMatrix ? Matrix(Z) : Z

# Ranges of consecutive rows sharing the same `.id`, assuming `panel_info` is
# already grouped by individual (an existing invariant of the pipeline).
function _cluster_ranges(panel_info)
    n_rows = length(panel_info)
    n_rows == 0 && return UnitRange{Int}[]
    ranges = UnitRange{Int}[]
    start_idx = 1
    current_id = panel_info[1].id
    for i in 1:n_rows
        is_last = (i == n_rows)
        next_id = is_last ? nothing : panel_info[i + 1].id
        if is_last || current_id != next_id
            push!(ranges, start_idx:i)
            if !is_last
                current_id = next_id
                start_idx = i + 1
            end
        end
    end
    return ranges
end

"""
    calculate_clustered_weight_matrix(Z, residuals, panel_info, n_groups)

Compute the clustered robust moment matrix for panel data:

    A = Z' Ω Z

where Ω accounts for clustering within groups.

# Arguments
- `Z::AbstractMatrix`: Instrument or regressor matrix.
- `residuals::AbstractVector`: Residuals from the model.
- `panel_info::Vector{<:NamedTuple}`: Metadata with `.id` indicating group membership.
- `n_groups::Integer`: Number of clusters/groups.

# Returns
- `A::Matrix`: Clustered robust moment matrix of size `(size(Z,2), size(Z,2))`.
"""
function calculate_clustered_weight_matrix(
    Z, residuals, panel_info, n_groups; ranges=_cluster_ranges(panel_info)
)
    n_inst = size(Z, 2)
    A = zeros(n_inst, n_inst)
    Zd = _densify(Z)
    for r in ranges
        Zu_i = @view(Zd[r, :])' * @view(residuals[r])
        mul!(A, Zu_i, Zu_i', true, true)   # A += Zu_i * Zu_i', fused, no temporary
    end
    return A
end

"""
    calculate_windmeijer_correction(Z, X, res1, β2, ZtX, Zty, W2, V2, V1r, panel_info)

Compute the Windmeijer (2005) finite-sample corrected variance-covariance matrix
for a two-step (efficient) linear GMM estimator, following the construction used
in Stata's `xtabond2`/`ivreg2`.

The naive two-step variance `V2 = bread2` ignores that the second-step weighting
matrix `W2 = inv(Ω1)` is itself estimated from first-step residuals `res1`, which
are functions of the estimated first-step coefficients `β1`. Windmeijer's
correction propagates this extra source of estimation uncertainty.

Let `û2 = y - X β2` be the two-step residuals and `c = W2 (Z'y - Z'X β2) = W2 Z'û2`.
The `k`-th column of the derivative matrix `D = ∂β2/∂β1` is

    D[:, k] = -V2 (Z'X)' W2 (∂Ω1/∂β1_k) c

where, crucially, `Ω1 = Σ_i (Z_i'u_i)(Z_i'u_i)'` is a sum over *clusters*, so its
derivative preserves the per-cluster structure:

    ∂Ω1/∂β1_k = -Σ_i [ (Z_i'X_i[:, k])(Z_i'u_i)' + (Z_i'u_i)(Z_i'X_i[:, k])' ].

The corrected variance is then

    V_corr = V2 + D V2 + V2 D' + D V1r D'

with `V1r` the one-step *robust* covariance. (Using the outer product of the
summed moments, or `Z'X β2` in place of `Z'û2`, badly inflates the correction —
both are common pitfalls.)

# Arguments
- `Z::AbstractMatrix`: Instrument matrix (rows grouped by cluster, matching `panel_info`).
- `X::AbstractMatrix`: Regressor matrix.
- `res1::AbstractVector`: First-step residuals.
- `β2::AbstractVector`: Second-step coefficient estimates.
- `ZtX`, `Zty`: Precomputed `Z'X` and `Z'y`.
- `W2::AbstractMatrix`: Second-step weighting matrix `inv(Ω1)`.
- `V2::AbstractMatrix`: Naive two-step covariance (`bread2`).
- `V1r::AbstractMatrix`: One-step robust covariance.
- `panel_info`: Row metadata with `.id`, used to delimit clusters.

# Returns
- `V_corr::Matrix`: Windmeijer-corrected variance-covariance matrix.
"""
function calculate_windmeijer_correction(
    Z, X, res1, β2, ZtX, Zty, W2, V2, V1r, panel_info; ranges=_cluster_ranges(panel_info)
)
    n_reg = size(X, 2)
    n_inst = size(Z, 2)

    # c = W2 Z'û2, using the two-step residuals (small by the moment conditions)
    c = W2 * (Zty - ZtX * β2)

    Zd = _densify(Z)

    # Accumulate temp = (∂Ω1/∂β1) applied to c, preserving per-cluster structure.
    # Column k gathers -Σ_i [ (Z_i'u_i · c) Z_i'X_i[:,k] + (Z_i'X_i[:,k] · c) Z_i'u_i ].
    temp = zeros(n_inst, n_reg)
    Zu, ZX, w = zeros(n_inst), zeros(n_inst, n_reg), zeros(n_reg)  # reused for every cluster
    for r in ranges
        Z_i = @view Zd[r, :]
        mul!(Zu, Z_i', @view(res1[r]))
        mul!(ZX, Z_i', @view(X[r, :]))
        s = dot(Zu, c)
        mul!(w, ZX', c)
        temp .-= s .* ZX
        mul!(temp, Zu, w', -1.0, 1.0)   # temp -= Zu * w', fused, no temporary
    end

    # D = ∂β2/∂β1 (K×K); assemble the corrected variance.
    D = -V2 * ZtX' * W2 * temp
    V_corr = V2 + D * V2 + V2 * D' + D * V1r * D'
    return Matrix((V_corr + V_corr') / 2)
end

"""
    _sym_inv(A; rtol=1e-12) -> Matrix

Inverse of a symmetric matrix that does not depend on the units of the data: `A`
is scaled to a unit diagonal, eigenvalues below `rtol` times the largest are
treated as zero (a generalized inverse, needed when there are more instruments
than groups), and the scaling is undone.
"""
function _sym_inv(A; rtol::Real=1e-12)
    d = _scales(Matrix(A))
    scaled = Matrix(A) ./ (d .* d')
    # Cholesky is several times faster, and pivots this large leave no doubt about full rank.
    # Not `inv(F)`: OpenBLAS runs it on all threads, which is slow for small matrices.
    F = cholesky(Symmetric(scaled); check=false)
    if issuccess(F) && all(>(1e-3), diag(F.factors))
        return ldiv!(F, Matrix{Float64}(I, size(scaled))) ./ (d .* d')
    end
    values, vectors = _eigen(scaled)
    tol = rtol * maximum(abs, values)
    λ = [abs(v) > tol ? inv(v) : zero(v) for v in values]
    return (vectors * Diagonal(λ) * vectors') ./ (d .* d')
end

# Eigenvalues and eigenvectors of a symmetric matrix. `eigen` uses LAPACK's syevr, whose vectors
# can be off by 1e-2 when eigenvalues nearly coincide, as in Z'Z, where the instruments of
# different periods are orthogonal. syevd is accurate and fast, but older Julia lacks it.
const _syev! = isdefined(LAPACK, :syevd!) ? LAPACK.syevd! : LAPACK.syev!
_eigen(A) = _syev!('V', 'U', copy(A))

_scales(A) = map(v -> v == 0 ? one(v) : sqrt(abs(v)), diag(A))

# Rank decisions must not depend on the units of the coefficients.
_unit_diagonal(A) = (d=_scales(A); A ./ (d .* d'))

"""
Compute the initial (one-step) GMM weighting matrix.

For `DifferenceGMM`, this is `(Z'HZ)^-1` (Arellano & Bond, 1991, p. 279), where
`H` reflects the MA(1) structure that first-differencing imposes on a
homoskedastic error term: `H_i[t,s] = 2` if `t == s`, `-1` if periods `t` and
`s` are calendar-adjacent, `0` otherwise, summed over each individual's own
differenced-equation rows (handling gaps in unbalanced panels, where
non-adjacent rows get no off-diagonal term). Using plain `(Z'Z)^-1` instead is
a common simplification but is not the efficient one-step weighting matrix
under homoskedasticity and biases the Sargan/Hansen J-statistic downward.

`SystemGMM` uses the analogous `H` for the stacked differenced and level rows
(`xtabond2`'s default `h(3)`); `AndersonHsiao` uses `(Z'Z)^-1`.

# Arguments
- `model::AbstractDynamicPanelModel`: The dynamic panel model.
- `Z`: Instrument matrix.
- `diff_data`: Differenced data; `panel_info` is used for `DifferenceGMM`.

# Returns
- `W::Matrix`: Initial weighting matrix.
"""
function initial_weight_matrix(::AbstractDynamicPanelModel, Z, diff_data)
    return _sym_inv(Matrix(Z' * Z))
end

# Period index of every time value. It comes from the whole panel: the retained rows alone can
# skip periods (2002, 2007), which would then look adjacent.
function _periods(diff_data)
    haskey(diff_data, :valid_times) && return _make_time_map(diff_data.valid_times)
    return _period_map([r.time for r in diff_data.panel_info])
end

function initial_weight_matrix(::SystemGMM, Z, diff_data)
    _is_fod(diff_data) &&
        return _sym_inv(_fod_weight_matrix(Z, diff_data.panel_info, _periods(diff_data)))
    return _sym_inv(_h_weight_matrix(Z, diff_data.panel_info, _periods(diff_data)))
end

function initial_weight_matrix(::DifferenceGMM, Z, diff_data)
    # Forward orthogonal deviations keep iid errors iid, so there is no MA(1) `H`.
    _is_fod(diff_data) && return _sym_inv(Matrix(Z' * Z))
    # Not divided by N or scaled by σ²: that is applied where it matters, in `_solve_gmm`
    # (see `_one_step_variance`).
    return _sym_inv(_h_weight_matrix(Z, diff_data.panel_info, _periods(diff_data)))
end

# Z'HZ for System GMM in forward orthogonal deviations. With iid ε the rows of one individual are
# `D ε`: a level row picks its own ε, a transformed row is the scaled deviation from the mean of
# the later level rows (every complete row has one), so H = DD' (`xtabond2`, `h(3)`). The
# transformed rows of an individual are orthonormal, so only the cross block K of H differs from
# the identity: Z'HZ = Z'Z + Z'KZ + (Z'KZ)'.
function _fod_weight_matrix(Z, panel_info, period_of)
    period = [period_of[r.time] for r in panel_info]
    rows, cols, vals = Int[], Int[], Float64[]
    for range in _cluster_ranges(panel_info)
        levels = [i for i in range if panel_info[i].is_level]
        level_period = period[levels]  # increasing
        for i in range
            panel_info[i].is_level && continue
            later = length(level_period) - searchsortedlast(level_period, period[i])
            c = sqrt(later / (later + 1))
            for (l, p) in zip(levels, level_period)
                p < period[i] && continue
                push!(rows, i)
                push!(cols, l)
                push!(vals, p == period[i] ? c : -c / later)
            end
        end
    end
    K = sparse(rows, cols, vals, length(panel_info), length(panel_info))
    C = Z' * (K * Z)
    return Matrix(Z' * Z + C + C')
end

# Z'HZ, where H is the covariance (up to σ²) of the stacked differenced and level rows of one
# individual with iid ε (`xtabond2`, `h(3)`): Cov(Δε_t, Δε_s) is 2 for t = s and -1 for adjacent
# periods, Cov(ε_t, ε_s) is 1 for t = s, and Cov(Δε_t, ε_s) is 1 for s = t and -1 for s = t - 1.
# Differenced rows alone give the weight of Arellano and Bond (1991, eq. 3-4).
function _h_weight_matrix(Z, panel_info, period_of=_period_map([r.time for r in panel_info]))
    period = [period_of[r.time] for r in panel_info]
    level = [get(r, :is_level, false) for r in panel_info]
    # Σ h_ab z_a z_b' over the pairs of rows a, b of an individual, without forming H or H * Z
    rows_of_Z = sparse(transpose(Z))  # column a is row a of Z
    entry, value = rowvals(rows_of_Z), nonzeros(rows_of_Z)
    A = zeros(size(Z, 2), size(Z, 2))
    for range in _cluster_ranges(panel_info), b in range, a in range
        d = period[a] - period[b]
        h = if level[a] && level[b]
            d == 0 ? 1 : 0
        elseif !level[a] && !level[b]
            d == 0 ? 2 : (abs(d) == 1 ? -1 : 0)
        else
            lead = level[a] ? -d : d  # period of the Δ row minus that of the level row
            lead == 0 ? 1 : (lead == 1 ? -1 : 0)
        end
        h == 0 && continue
        for j in nzrange(rows_of_Z, b), i in nzrange(rows_of_Z, a)
            A[entry[i], entry[j]] += h * value[i] * value[j]
        end
    end
    return A
end
