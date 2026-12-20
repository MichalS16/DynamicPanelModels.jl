# src/instruments.jl

"""
    build_instruments(model::AbstractDynamicPanelModel, diff_data::NamedTuple; kwargs...)

Construct the instrument matrix for a dynamic panel model.

# Arguments
- `model::AbstractDynamicPanelModel`: Estimator object (e.g., `DifferenceGMM`, `SystemGMM`).
- `diff_data::NamedTuple`: Differenced or transformed panel data.
- `kwargs`: Optional keyword arguments:
    - `collapse::Bool=false`: Collapse instruments to one column per lag.
    - `max_lags::Int=Inf`: Maximum number of lags to include as instruments.

# Returns
- `AbstractMatrix`: Instrument matrix specific to the model.

# Example
```julia
data = get_diff_data(df, :id, :time, "y ~ lag(y) + x", DifferenceGMM(); exog=["x"])
Z = build_instruments(DifferenceGMM(), data; collapse=true)
```

# References
- Arellano, M., & Bond, S. (1991). Some tests of specification for panel data. *Review of Economic Studies*, 58(2), 277-297.
- Roodman, D. (2009). How to do xtabond2. *Stata Journal*, 9(1), 86-136.
"""
function build_instruments(model::AbstractDynamicPanelModel, diff_data; kwargs...)
    return error("Instrument generation not implemented for $(typeof(model)).")
end

"""
    append_exog_instruments(Z, diff_data)

Append one "IV-style" instrument column per strictly exogenous regressor
(`diff_data.exog_idx`, set via the `exog` keyword of `get_diff_data`/`fit`): the
regressor itself, in the form it takes in each row (transformed in the
differenced equation, level in the level equation). `SystemGMM` therefore uses a
single column for both equations, as `xtabond2`'s `iv()` does (Roodman, 2009). With
`time_instruments=:level` the period dummies are zero in the differenced rows.

Returns `Z` unchanged if `diff_data` has no `exog_idx` field or it is empty.
"""
function append_exog_instruments(Z, diff_data)
    exog_idx = get(diff_data, :exog_idx, Int[])
    isempty(exog_idx) && return Z
    columns = diff_data.X[:, exog_idx]  # a copy
    if get(diff_data, :time_instruments, :both) == :level
        # "=" cannot occur in the name of a variable, so these are the period dummies
        dummies = startswith.(diff_data.coef_names[exog_idx], "t=")
        differenced = [!r.is_level for r in diff_data.panel_info]
        columns[differenced, dummies] .= 0
    end
    return hcat(Z, columns)
end

# Map each panel time period to its 1-based index in the sorted `valid_times`.
_make_time_map(all_times) = Dict(t => i for (i, t) in enumerate(all_times))

# Look up `lag_time` for individual `c_id` in `values_by_id` (a Dict{id, Dict{time, val}}
# as built by get_diff_data); if present and nonzero/non-NaN, push (row, col, value) into
# the sparse-matrix triplet vectors. Shared by the three build_instruments methods below,
# which otherwise repeat this exact guard.
function _push_instrument!(rows, cols, vals, values_by_id, c_id, lag_time, i, col)
    haskey(values_by_id, c_id) || return nothing
    indiv_data = values_by_id[c_id]
    haskey(indiv_data, lag_time) || return nothing
    val = indiv_data[lag_time]
    if isfinite(val) && val != 0.0
        push!(rows, i)
        push!(cols, col)
        push!(vals, val)
    end
    return nothing
end

"""
    build_instruments(model::DifferenceGMM, diff_data::NamedTuple; collapse=false, max_lags=999)

Construct the Arellano-Bond (1991) instrument matrix for Difference GMM.

# Arguments
- `model::DifferenceGMM`: Difference GMM estimator.
- `diff_data::NamedTuple`: Differenced panel data containing:
    - `panel_info`: Vector of observation metadata (`id`, `time`, optional `is_level`).
    - `n_obs`: Total number of observations.
    - `id_time_to_y`: Dict mapping `(id, time)` to response values.
    - `valid_times`: Vector of time periods.
- `collapse::Bool=false`: Collapse instruments to one column per lag.
- `max_lags::Int=999`: Maximum number of lags (count) per period.
- `min_lag::Int=1`: Minimum instrument lag order.
- `max_lag::Int=typemax(Int)`: Maximum instrument lag order.

# Returns
- `SparseMatrixCSC{Float64}`: Sparse instrument matrix for GMM estimation.
"""
function build_instruments(
    model::DifferenceGMM,
    diff_data::NamedTuple;
    collapse::Bool=false,
    max_lags::Int=999,
    min_lag::Int=1,
    max_lag::Int=typemax(Int),
)
    Z = _build_ab_instruments(
        diff_data; collapse=collapse, max_lags=max_lags, min_lag=min_lag, max_lag=max_lag
    )
    return append_exog_instruments(Z, diff_data)
end

"""
    _build_ab_instruments(diff_data; collapse=false, max_lags=999, min_lag=1, max_lag=typemax(Int))

Build the standard Arellano-Bond GMM-style instrument block (lagged levels of
`y` as instruments for the transformed equation), without appending any
"IV-style" exogenous-regressor instrument columns. Shared by the `DifferenceGMM`
and `SystemGMM` methods of `build_instruments`.

`min_lag`/`max_lag` bound the instrument lag *order* (relative to the current
period), and `max_lags` caps the *count* of lags per period (shallowest first) —
together giving `xtabond2`-style lag limits. As in `xtabond2`, the numbers mean the same
under `:fod` as under `:fd`: lag 2 of `y` is `y_{t-2}` in first differences and `y_{t-1}`
under forward orthogonal deviations.
"""
function _build_ab_instruments(
    diff_data::NamedTuple;
    collapse::Bool=false,
    max_lags::Int=999,
    min_lag::Int=1,
    max_lag::Int=typemax(Int),
)
    min_lag > max_lag && error("min_lag ($min_lag) must be <= max_lag ($max_lag).")
    max_lags < 1 && error("max_lags must be >= 1, got $max_lags.")

    # Instrument timing depends on the transform: first differences use lags from
    # y_{t-2} (offset 1), forward orthogonal deviations from y_{t-1} (offset 0).
    offset = get(diff_data, :transform, :fd) == :fod ? 0 : 1
    block(values, shift) = _gmm_block(
        diff_data,
        values,
        offset,
        shift;
        collapse=collapse,
        max_lags=max_lags,
        min_lag=min_lag,
        max_lag=max_lag,
    )
    Z = block(diff_data.id_time_to_y, 0)
    for v in get(diff_data, :gmm, ())
        Z = hcat(Z, block(v.levels, v.shift))
    end
    return Z
end

# GMM-style block for one variable: lagged levels as instruments for the transformed
# equation. `l` counts lags from the first valid one (`l = 1`); `shift = -1` moves a
# predetermined variable one period closer. `min_lag`, `max_lag`, `max_lags` bound `l`.
function _gmm_block(diff_data, values, offset, shift; collapse, max_lags, min_lag, max_lag)
    n_obs = diff_data.n_obs
    all_times = diff_data.valid_times
    time_map = _make_time_map(all_times)
    T_max = length(all_times)
    lo = max(1, min_lag - 1)
    # A contiguous range, so no allocation in the per-observation loop.
    used_ls(t) = lo:min(t - 1 - offset - shift, max_lag - 1, lo + max_lags - 1)

    col_offsets = zeros(Int, T_max)
    if collapse
        n_cols = max(0, length(used_ls(T_max)))
    else
        n_cols = 0
        for t in 1:T_max
            col_offsets[t] = n_cols + 1
            n_cols += length(used_ls(t))
        end
    end

    rows, cols, vals = Int[], Int[], Float64[]
    for (i, row_info) in enumerate(diff_data.panel_info)
        get(row_info, :is_level, false) && continue
        t_idx = time_map[row_info.time]
        for (pos, l) in enumerate(used_ls(t_idx))
            lag_time = all_times[t_idx - offset - shift - l]
            col = collapse ? l - lo + 1 : col_offsets[t_idx] + pos - 1
            _push_instrument!(rows, cols, vals, values, row_info.id, lag_time, i, col)
        end
    end

    return sparse(rows, cols, vals, n_obs, n_cols)
end

"""
    build_instruments(model::SystemGMM, diff_data::NamedTuple; collapse::Bool=false, max_lags::Int=999)

Construct the System GMM (Blundell-Bond) instrument matrix by combining:

1. Difference equation: lagged levels of `y` and of the `predetermined`/`endogenous` variables.
2. Level equation: their lagged differences (`Δy_{t-1}`, `Δx_{t-1}` endogenous,
   `Δx_t` predetermined). `min_lag = a` above 2 moves them back by `a - 2` periods.
3. `exog` variables, one column each, shared by both equations.

# Arguments
- `model::SystemGMM`: System GMM estimator object.
- `diff_data::NamedTuple`: Panel data in differenced form with:
    - `panel_info`: Vector of observation metadata (`id`, `time`, `is_level`).
    - `n_obs`: Total number of observations.
    - `id_time_to_diff_y`: Dict mapping `id => Dict(time => Δy)` for level instruments.
    - `valid_times`: Vector of time periods.
- `collapse::Bool=false`: Whether to collapse instruments across periods.
- `max_lags::Int=999`: Maximum number of lags for difference instruments.

# Returns
- `SparseMatrixCSC{Float64}`: Combined instrument matrix for difference and level equations.
"""
function build_instruments(
    model::SystemGMM,
    diff_data::NamedTuple;
    collapse::Bool=false,
    max_lags::Int=999,
    min_lag::Int=1,
    max_lag::Int=typemax(Int),
)
    # Build Difference Equation Instruments
    Z_diff = _build_ab_instruments(
        diff_data; collapse=collapse, max_lags=max_lags, min_lag=min_lag, max_lag=max_lag
    )

    # Level equation: lagged differences. Δy_{t-1} for the dependent variable and
    # endogenous regressors, Δx_t for predetermined ones. With `min_lag = a` above 2 the
    # difference is dated t - a + 1, as in `xtabond2`: the same serial correlation that rules
    # out y_{t-2} in the differenced equation rules out Δy_{t-1} here.
    deeper = max(1, min_lag - 1) - 1
    Z_level = _level_block(diff_data, diff_data.id_time_to_diff_y, deeper, collapse)
    for v in get(diff_data, :gmm, ())
        Z_level = hcat(Z_level, _level_block(diff_data, v.diffs, v.shift + deeper, collapse))
    end
    return append_exog_instruments(hcat(Z_diff, Z_level), diff_data)
end

function _level_block(diff_data, diffs, shift, collapse)
    all_times = diff_data.valid_times
    time_map = _make_time_map(all_times)
    rows, cols, vals = Int[], Int[], Float64[]
    for (i, row_info) in enumerate(diff_data.panel_info)
        get(row_info, :is_level, false) || continue
        k = time_map[row_info.time] - 1 - shift  # period of the instrumenting difference
        k >= 2 || continue
        col = collapse ? 1 : k - 1
        _push_instrument!(rows, cols, vals, diffs, row_info.id, all_times[k], i, col)
    end
    n_cols = collapse ? 1 : max(0, length(all_times) - 2 - shift)
    return sparse(rows, cols, vals, diff_data.n_obs, n_cols)
end

"""
    build_instruments(model::AndersonHsiao, diff_data::NamedTuple; kwargs...)

Construct the instrument matrix for the Anderson-Hsiao estimator: one lagged
*level* of `y` per lagged-dependent-variable regressor. Under first differences
the regressor `Δy_{i,t-k}` (formula term `lag(y, k)`) is instrumented by
`y_{i,t-k-1}`; under forward orthogonal deviations the timing shifts by one, to
`y_{i,t-k}` (the same `offset` convention as `_build_ab_instruments`). A formula
with no lagged dependent variable falls back to the classic single `y_{i,t-2}`.

# Arguments
- `model::AndersonHsiao`: Anderson-Hsiao dynamic panel model object.
- `diff_data::NamedTuple`: Preprocessed panel data from `get_diff_data`. Any regressors
  named in `exog` (see `get_diff_data`) are appended as additional instrument columns.
- `min_lag`: above 2 it is an error, because the instrument is fixed at lag `k + 1`.
- `kwargs...`: The other instrument options of the GMM estimators have no effect.
  `predetermined`/`endogenous` instruments are a GMM feature and are rejected here.

# Returns
- `SparseMatrixCSC{Float64, Int}`: Instrument matrix with one column per
  `lag(y, k)` regressor (`diff_data.y_lag_orders`), plus one column per strictly
  exogenous regressor.
"""
function build_instruments(model::AndersonHsiao, diff_data::NamedTuple; min_lag::Int=1, kwargs...)
    min_lag <= 2 ||
        throw(ArgumentError("`min_lag` above 2 needs DifferenceGMM; AndersonHsiao uses y_{t-2}."))
    isempty(get(diff_data, :gmm, ())) ||
        throw(ArgumentError("`predetermined`/`endogenous` need DifferenceGMM or SystemGMM."))
    # Unpack diff_data
    panel_info = diff_data.panel_info
    n_obs = diff_data.n_obs
    id_time_to_y = diff_data.id_time_to_y
    all_times = diff_data.valid_times
    time_map = _make_time_map(all_times)
    offset = get(diff_data, :transform, :fd) == :fod ? 0 : 1
    orders = get(diff_data, :y_lag_orders, Int[])
    isempty(orders) && (orders = [1])
    rows, cols, vals = Int[], Int[], Float64[]

    # Loop over observations
    for (i, row_info) in enumerate(panel_info)
        # Only differenced observations
        get(row_info, :is_level, false) && continue
        c_id, c_time = row_info.id, row_info.time
        t_idx = time_map[c_time]
        for (col, k) in enumerate(orders)
            lag_idx = t_idx - k - offset
            lag_idx >= 1 || continue
            _push_instrument!(rows, cols, vals, id_time_to_y, c_id, all_times[lag_idx], i, col)
        end
    end

    Z = sparse(rows, cols, vals, n_obs, length(orders))
    return append_exog_instruments(Z, diff_data)
end
