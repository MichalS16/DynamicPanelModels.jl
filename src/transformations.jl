# src/transformations.jl

"""
    parse_formula(formula::AbstractString) -> Tuple{String, Vector{String}}

Parse a simple regression formula of the form `"y ~ x1 + x2 + ..."`.
Only additive terms are supported; the sole transformation recognized is
`lag(var)` for a lagged regressor. Interactions are not supported. A
`FormulaTerm` from StatsModels' `@formula` is also accepted (see the
`parse_formula(::FormulaTerm)` method).

# Arguments
- `formula::AbstractString`: Regression formula with `~` separating dependent and independent variables, and `+` separating regressors.

# Returns
- `Tuple{String, Vector{String}}`: 
  - First element: dependent variable name
  - Second element: vector of independent variable names in order

# Errors
Throws an error if:
- the formula is empty or malformed,
- `~` is missing or appears more than once,
- no valid regressors are provided,
- duplicate regressors are present,
- the dependent variable appears on the right-hand side.

# Example
```julia
parse_formula("y ~ lag(y, 1:2) + x")
```
"""
function parse_formula(formula::AbstractString)
    # Trim whitespace
    clean_formula = strip(formula)
    if isempty(clean_formula)
        error("Formula string cannot be empty. Please provide a valid formula. e.g., 'y ~ x1 + x2'")
    end

    # Check for '~'
    if !occursin("~", clean_formula)
        error("Invalid formula. Missing '~'.")
    end

    # Split into parts and validate parts
    parts = split(clean_formula, "~")
    if length(parts) > 2
        error("Invalid formula. Too many '~' symbols found.")
    end

    # Dependent variable
    y_name = strip(String(parts[1]))
    if isempty(y_name)
        error("Missing dependent variable (left side of ~).")
    end

    # Independent variables
    ind_string = strip(String(parts[2]))
    if isempty(ind_string)
        error("Missing independent variables (right side of ~).")
    end

    # Parse independent variables
    x_names = String[]
    for term in split(ind_string, "+")
        term = strip(String(term))
        if isempty(term)
            continue
        end
        if term in x_names
            error("Duplicate independent variable found: '$term'.")
        end
        push!(x_names, term)
    end

    # Validate independent variables
    if isempty(x_names)
        error("No valid independent variables found.")
    end

    # Check for dependent variable in independent variables
    if y_name in x_names
        error("Variable '$y_name' appears on both sides of the formula.")
    end

    return (y_name, x_names)
end

# String representation of a single StatsModels term, matching the string-formula syntax.
_term_string(t::Term) = string(t.sym)
_term_string(t::FunctionTerm) = string(t.exorig)
function _term_string(t)
    return error("Unsupported formula term '$t' (no interactions). Add it as a column of the data.")
end

"""
    parse_formula(f::FormulaTerm) -> Tuple{String, Vector{String}}

Parse a StatsModels `@formula` (e.g. `@formula(y ~ lag(y) + x)`) into the same
`(dependent, regressors)` form as the string parser. Intercept terms are dropped
(dynamic panel GMM has no intercept in the differenced equation). Delegates to
the string [`parse_formula`](@ref) for validation, so the same rules apply.
"""
function parse_formula(f::FormulaTerm)
    y_name = _term_string(f.lhs)
    rhs = f.rhs isa Tuple ? f.rhs : (f.rhs,)
    x_terms = String[]
    for t in rhs
        (t isa ConstantTerm || t isa InterceptTerm) && continue
        push!(x_terms, _term_string(t))
    end
    isempty(x_terms) && error("Missing independent variables (right side of ~).")
    return parse_formula("$y_name ~ " * join(x_terms, " + "))
end

# Every calendar period from first to last, so a position in the result is a period
# index. The step is the smallest observed one (2000, 2005, ... steps by 5).
# Monthly, quarterly and yearly `Date`s and `YYYYMM` integers are counted in months,
# `YYYYQ` integers in quarters, weekly and seven-day daily `Date`s in days.
# shortcut: business-day data keeps the observed days (holidays are not gaps), so a
# trading day missing for *every* individual is not seen as a gap either.
function _time_grid(times::AbstractVector{T}) where {T}
    u = sort(unique(times))::Vector{T}
    # `Union{Missing,Int}` or `Any` columns hide the element type the rules below need
    v = identity.(u)
    typeof(v) == typeof(u) || return convert(Vector{T}, _time_grid(v))
    length(u) > 1 || return u
    if eltype(u) <: DateTime && all(t -> t == DateTime(Date(t)), u)
        return DateTime.(_time_grid(Date.(u)))
    end
    if eltype(u) <: AbstractString
        # "10" sorts before "2"
        all(t -> length(t) == length(u[1]), u) ||
            error("Text periods of unequal length do not sort by time. Use numbers or dates.")
        return u
    end
    if eltype(u) <: Date &&
        (length(unique(dayofmonth.(u))) == 1 || all(d -> d == lastdayofmonth(d), u))
        shift = length(unique(dayofmonth.(u))) == 1 ? identity : lastdayofmonth
        m = _time_grid([12 * year(d) + month(d) for d in u])
        return [shift(u[1] + Month(k - m[1])) for k in m]
    end
    if eltype(u) <: Date
        step = minimum(Dates.value.(diff(u)))
        weekly = step == 7 && all(d -> Dates.value(d - u[1]) % 7 == 0, u)
        daily = step == 1 && issubset((6, 7), dayofweek.(u))
        return weekly || daily ? collect(u[1]:Day(step):u[end]) : u
    end
    eltype(u) <: Real || return u
    if all(v -> isinteger(v) && 150001 <= v <= 250012 && 1 <= mod(v, 100) <= 12, u)
        # months since year 0; already-counted months never fall in this range
        m = _time_grid([12 * div(Int(v), 100) + Int(mod(v, 100)) - 1 for v in u])
        return [convert(eltype(u), 100 * div(k, 12) + mod(k, 12) + 1) for k in m]
    end
    if all(v -> isinteger(v) && 15001 <= v <= 25004 && 1 <= mod(v, 10) <= 4, u)
        # quarters since year 0
        q = _time_grid([4 * div(Int(v), 10) + Int(mod(v, 10)) - 1 for v in u])
        return [convert(T, 10 * div(k, 4) + mod(k, 4) + 1) for k in q]
    end
    step = minimum(diff(u))
    pos = (u .- u[1]) ./ step
    all(p -> isapprox(p, round(p); atol=1e-6), pos) || return u
    pos[end] < 100 * length(u) || error(
        "Periods run from $(u[1]) to $(u[end]), but only $(length(u)) occur. Check the time column.",
    )
    grid = [convert(eltype(u), u[1] + step * i) for i in 0:round(Int, pos[end])]
    grid[round.(Int, pos) .+ 1] = u
    return grid
end

function _period_map(times::AbstractVector{T}) where {T}
    return Dict{T,Int}(t => i for (i, t) in enumerate(_time_grid(times)::Vector{T}))
end

# Whitelisted unary transformations usable in formulas (no `eval`, for safety).
const _TRANSFORMS = Dict{String,Function}(
    "log" => log, "log10" => log10, "log2" => log2, "exp" => exp, "sqrt" => sqrt, "abs" => abs
)

# A column name: letters of any alphabet, digits and `_`, not starting with a digit.
const _NAME = raw"[\p{L}_][\p{L}\p{M}\p{N}_]*"

# Parse a base expression `var` or `f(var)` into (var::Symbol, label::String, fn::Function).
function _parse_expr(expr::AbstractString)
    e = strip(String(expr))
    m = match(Regex("^($_NAME)\\(($_NAME)\\)\$"), e)
    if m !== nothing
        fname, var = m.captures[1], m.captures[2]
        haskey(_TRANSFORMS, fname) || error(
            "Unsupported transformation '$fname'. Supported: " *
            join(sort(collect(keys(_TRANSFORMS))), ", ") *
            ".",
        )
        return (var=Symbol(var), label="$fname($var)", fn=_TRANSFORMS[fname])
    end
    occursin(Regex("^$_NAME\$"), e) || error("Cannot parse formula term '$e'.")
    return (var=Symbol(e), label=e, fn=identity)
end

# Parse a lag spec ("2" or "0:1") into a vector of non-negative lag orders.
function _parse_lagspec(spec::AbstractString)
    s = strip(String(spec))
    lags = if occursin(':', s)
        p = split(s, ':')
        length(p) == 2 || error("Invalid lag range '$s'.")
        collect(parse(Int, strip(p[1])):parse(Int, strip(p[2])))
    else
        [parse(Int, s)]
    end
    any(<(0), lags) && error("Lag orders must be non-negative (got '$s').")
    isempty(lags) && error("Empty lag range '$s'.")
    return lags
end

"""
    _parse_term(term) -> Vector{NamedTuple}

Parse one right-hand-side formula term into one or more specs
`(var::Symbol, label::String, fn::Function, lag::Int)`. Supports:
`var`, `f(var)`, `lag(EXPR)`, `lag(EXPR, k)`, `lag(EXPR, a:b)` where `EXPR` is
`var` or a whitelisted `f(var)`, and `lag(EXPR)` defaults to `lag(EXPR, 1)`.
A range (`a:b`) expands to one spec per lag order.
"""
function _parse_term(term::AbstractString)
    t = strip(String(term))
    m = match(r"^lag\((.*)\)$"s, t)
    if m !== nothing
        inner = strip(m.captures[1])
        ci = findfirst(==(','), inner)  # transforms are unary, so any comma is the lag spec
        expr, lags = if ci === nothing
            (inner, [1])
        else
            (strip(inner[1:(ci - 1)]), _parse_lagspec(inner[(ci + 1):end]))
        end
        base = _parse_expr(expr)
        return [(var=base.var, label=base.label, fn=base.fn, lag=k) for k in lags]
    end
    base = _parse_expr(t)
    return [(var=base.var, label=base.label, fn=base.fn, lag=0)]
end

# Display name for a coefficient given its parsed spec.
function _coef_name(s)
    s.lag == 0 && return s.label
    s.lag == 1 && return "L.$(s.label)"
    return "L$(s.lag).$(s.label)"
end

"""
    get_diff_data(data, id_col::Symbol, time_col::Symbol, formula, model::AbstractDynamicPanelModel; exog=String[])

Prepare panel data for dynamic panel GMM estimation by constructing lagged regressors, applying first differences, and optionally stacking level equations for System GMM. Observations invalid due to lagging or differencing are removed.

# Arguments
- `data`: Panel dataset as any Tables.jl-compatible source (e.g. a `DataFrame`).
- `id_col::Symbol`: Column identifying individuals.
- `time_col::Symbol`: Column identifying time periods: numbers, `YYYYMM` or `YYYYQ`
  integers, or `Date`s (yearly, quarterly, monthly, weekly or daily; also `DateTime`s at
  midnight). Missing periods are detected as gaps, except in business-day data. In text
  periods such as `"2001Q1"` a period missing for everyone is not detected.
- `formula`: Model formula as a string (`"y ~ lag(y) + x"`) or a StatsModels
  `@formula`. Supported term syntax:
    - `lag(var)` / `lag(var, k)` — first / `k`-th lag; `lag(var, a:b)` expands to one
      regressor per lag order in the range (e.g. `lag(x, 0:1)` → `x` and `L.x`).
    - Whitelisted transforms `log, log10, log2, exp, sqrt, abs`, usable on either side
      and nested in a lag, e.g. `log(y) ~ lag(log(y)) + log(x)`.
- `model::AbstractDynamicPanelModel`: GMM estimator type (Difference or System GMM).
- `exog`: Names of right-hand-side regressors (as in `coef_names`, e.g. `"x1"` or `"L.x1"`,
  or as in the formula, e.g. `"lag(x1, 0:1)"`) that are strictly exogenous (for `SystemGMM` also uncorrelated with the individual effect,
  see [`SystemGMM`](@ref)). These are appended to the instrument matrix as
  their own ("IV-style") instrument column, following standard practice for GMM dynamic
  panel estimators (Roodman, 2009); this is in addition to using them directly as
  regressors. The dependent variable (or its lag) may not be marked exogenous.
- `predetermined`: Right-hand-side variables (e.g. `"k"`) uncorrelated with the
  current and future errors but possibly correlated with past ones. They are
  instrumented by their own lags (GMM-style): `x_{t-1}` and earlier.
- `endogenous`: Variables also correlated with the current error. Instrumented by
  `x_{t-2}` and earlier, like the dependent variable.
- `time_effects`: If `true`, add period dummies (as exogenous regressors) for every
  period identified in the transformed sample; the earliest periods are the reference
  (unidentified), where "earliest" depends on the deepest lag used anywhere in the
  formula, not just 2 (a lag-`L` regressor leaves no valid transformed row before
  period index `L + 2`, so a dummy for an earlier period would be identically zero).
  Dummies not identified because some period has no usable row are left out.
- `time_instruments`: With `:level` (`SystemGMM` only) the period dummies instrument the level
  equation only, like `xtabond2`'s `iv(..., eq(level))`; with the default `:both` also the
  differenced equation.

# Returns
A `NamedTuple` with:
- `y`: Response vector.
- `X`: Regressor matrix.
- `coef_names`: Names of coefficients aligned with `X`.
- `panel_info`: `(id, time, is_level)` metadata per observation.
- `n_obs`: Number of valid observations.
- `n_groups`: Number of individuals/groups.
- `id_time_to_y`: Mapping of level values for instruments.
- `id_time_to_diff_y`: Mapping of differenced values (System GMM).
- `valid_times`: Sorted vector of panel time periods.
- `time_instruments`: As passed in.
- `exog_idx`: Column indices of `X` (aligned with `coef_names`) that are strictly exogenous.
- `fd`: First-differenced `(y, X, info)`, used by `ar_test` under `:fod`.
- `gmm`: Data for the `predetermined`/`endogenous` instruments.

# Example
```julia
data = get_diff_data(df, :id, :time, "y ~ lag(y) + x", DifferenceGMM(); exog=["x"])
data.y, data.X, data.coef_names
```

# References
- Arellano, M., & Bond, S. (1991). Some tests of specification for panel data. *Review of Economic Studies*, 58(2), 277-297.
"""
function get_diff_data(
    data,
    id_col::Symbol,
    time_col::Symbol,
    formula::Union{AbstractString,FormulaTerm},
    model::AbstractDynamicPanelModel;
    exog::AbstractVector{<:AbstractString}=String[],
    time_effects::Bool=false,
    time_instruments::Symbol=:both,
    transform::Symbol=:fd,
    predetermined::AbstractVector{<:AbstractString}=String[],
    endogenous::AbstractVector{<:AbstractString}=String[],
)
    transform in (:fd, :fod) || throw(
        ArgumentError(
            "`transform` must be :fd (first difference) or :fod (forward orthogonal deviations).",
        ),
    )
    time_instruments in (:both, :level) ||
        throw(ArgumentError("`time_instruments` must be :both or :level."))
    (time_instruments == :level && !(time_effects && model isa SystemGMM)) &&
        throw(ArgumentError("`time_instruments=:level` needs SystemGMM and `time_effects=true`."))
    # Accept any Tables.jl-compatible source; work with a DataFrame internally.
    Tables.istable(data) ||
        throw(ArgumentError("`data` must be a Tables.jl-compatible table (e.g. a DataFrame)."))
    df = data isa DataFrame ? data : DataFrame(data)

    # Input Validations
    if nrow(df) == 0
        error("Input DataFrame is empty.")
    end
    if !(id_col in propertynames(df))
        error("ID column ':$id_col' not found.")
    end
    if !(time_col in propertynames(df))
        error("Time column ':$time_col' not found.")
    end
    # Duplicate (id, time) rows silently corrupt the lag/difference construction
    # below (arbitrary sub-ordering within a group), so reject them up front.
    # `allunique` on the zip iterator avoids materializing an intermediate vector.
    if !allunique(zip(df[!, id_col], df[!, time_col]))
        error(
            "Duplicate (id, time) pairs found in `data`. Each individual/period " *
            "combination must be unique; check for duplicated rows before fitting.",
        )
    end

    # Parse formula into a response spec and (range-expanded) regressor specs.
    y_name, x_terms = parse_formula(formula)
    y_spec = only(_parse_term(y_name))
    y_spec.lag == 0 || error("The dependent variable cannot be lagged.")
    x_specs = isempty(x_terms) ? NamedTuple[] : reduce(vcat, _parse_term.(x_terms))
    any(s -> s.var == y_spec.var && s.lag == 0, x_specs) && error(
        "The current value of '$(y_spec.var)' cannot be a regressor; use lags of order 1 or higher.",
    )

    # Check base-variable existence & numeric type
    base_vars = unique([y_spec.var; [s.var for s in x_specs]])
    for v in base_vars
        v in propertynames(df) || error("Variable '$v' missing in DataFrame.")
        nonmissingtype(eltype(df[!, v])) <: Number || error("Variable '$v' must be numeric.")
    end

    # Coefficient names from the parsed specs
    coef_names = String[_coef_name(s) for s in x_specs]

    # Resolve exogenous regressors: match against coefficient names. Any regressor
    # (including a lag of a strictly exogenous covariate) may be exogenous, but the
    # dependent variable and its lags may not.
    exog_idx = Int[]
    written(e) = startswith(strip(e), "lag(") ? _coef_name.(_parse_term(e)) : [e]
    for e in reduce(vcat, written.(exog); init=String[])
        idx = findfirst(==(e), coef_names)
        idx === nothing &&
            error("Exogenous regressor '$e' is not a right-hand-side term in the formula.")
        x_specs[idx].var == y_spec.var &&
            error("'$e' is (a lag/transform of) the dependent variable and cannot be exogenous.")
        push!(exog_idx, idx)
    end
    unique!(exog_idx)

    # Variables instrumented by their own lags. `shift` is the extra lag needed
    # relative to a predetermined variable: the dependent variable and endogenous
    # regressors need one more.
    gmm_specs = Tuple{NamedTuple,Int}[]
    for (names, shift) in ((endogenous, 0), (predetermined, -1)), name in names
        s = _parse_expr(name)
        any(x -> x.label == s.label, x_specs) ||
            error("'$name' is not a right-hand-side variable of the formula.")
        s.var == y_spec.var &&
            error("'$name' is the dependent variable; it is already instrumented.")
        any(i -> x_specs[i].label == s.label, exog_idx) &&
            error("'$name' cannot be both exogenous and endogenous/predetermined.")
        any(g -> g[1].label == s.label, gmm_specs) && error("'$name' is listed twice.")
        push!(gmm_specs, (s, shift))
    end

    bare = [
        coef_names[i] for (i, s) in enumerate(x_specs) if
        s.var != y_spec.var && !(i in exog_idx) && !any(g -> g[1].label == s.label, gmm_specs)
    ]
    isempty(bare) ||
        @warn "No instruments of their own for $(join(bare, ", ")): only lags of the dependent variable identify them, so estimates can be very imprecise. List each in `exog`, `predetermined` or `endogenous`." maxlog =
            1

    absent(v) = ismissing(v) || (v isa Number && isnan(v))
    any(absent, df[!, id_col]) && error("ID column '$id_col' has missing values.")
    any(absent, df[!, time_col]) && error("Time column '$time_col' has missing values.")

    # Sort DataFrame by ID and Time
    df_sorted = sort(df, [id_col, time_col])
    observed_times = sort(unique(df_sorted[!, time_col]))
    observed_times isa Vector || error(
        "Time column '$time_col' must hold plain numbers or dates, not $(typeof(observed_times)).",
    )
    valid_times = _time_grid(observed_times)::typeof(observed_times)
    period_of = Dict(t => i for (i, t) in enumerate(valid_times))

    # Time-effect dummies, treated as exogenous regressors instrumented by
    # themselves. In the first-differenced equation, the earliest retained row
    # needs period index `max_lag_order + 2` (a lag-L regressor NaNs out rows
    # 1..L, so the first valid *differenced* pair needs row L+2); a dummy for
    # any earlier period would be identically zero across the retained sample
    # (unidentified / rank-deficient), not just "one degree of freedom" short.
    max_lag_order = maximum(s.lag for s in x_specs)
    dummy_periods = if time_effects
        filter(in(Set(observed_times)), valid_times[(max_lag_order + 2):end])
    else
        eltype(valid_times)[]
    end
    n_x = length(x_specs)
    n_dummy = length(dummy_periods)
    # SystemGMM's level equation needs its own intercept (dynamic panel GMM
    # otherwise has none, since differencing removes it): a column that is
    # always 1.0 at the raw-data level, so it differences to exactly 0 in the
    # transformed equation (no intercept there) but appears as 1 in the level
    # equation, exactly as standard System GMM practice requires.
    has_level_const = model isa SystemGMM
    n_cols = n_x + n_dummy + (has_level_const ? 1 : 0)
    for p in dummy_periods
        push!(coef_names, "t=$(p)")
    end
    append!(exog_idx, (n_x + 1):(n_x + n_dummy))
    if has_level_const
        push!(coef_names, "_cons")
        push!(exog_idx, n_x + n_dummy + 1)
    end

    # Columns are pulled out of the DataFrame once and handed to a function barrier,
    # so the per-row loop works on concretely typed vectors.
    levels(s) = s.fn.(Float64.(coalesce.(df_sorted[!, s.var], NaN)))
    times = df_sorted[!, time_col]
    panel = _transform_panel(
        df_sorted[!, id_col],
        times,
        Int[period_of[t] for t in times],
        levels(y_spec),
        Vector{Float64}[levels(s) for s in x_specs],
        Int[s.lag for s in x_specs],
        dummy_periods,
        Vector{Float64}[levels(g[1]) for g in gmm_specs],
        n_cols,
        model isa SystemGMM,
        transform,
    )
    y_final, X_mat, panel_info = panel.y, panel.X, panel.panel_info
    id_time_to_y, id_time_to_diff_y = panel.levels, panel.diffs
    n_obs = length(y_final)
    if n_obs == 0
        error("No valid observations generated. Check data quality or panel length.")
    end
    gmm = [(levels=m.levels, diffs=m.diffs, shift=g[2]) for (m, g) in zip(panel.gmm, gmm_specs)]
    X_fd = panel.fd.X
    drop = _redundant_dummies(X_mat, (n_x + 1):(n_x + n_dummy), has_level_const ? [n_cols] : Int[])
    if !isempty(drop)
        kept = setdiff(1:n_cols, drop)
        X_mat, X_fd, coef_names = X_mat[:, kept], X_fd[:, kept], coef_names[kept]
        exog_idx = [findfirst(==(i), kept) for i in exog_idx if i in kept]
    end

    # Return results
    return (
        y=y_final,
        X=X_mat,
        coef_names=coef_names,
        panel_info=panel_info,
        n_obs=n_obs,
        # Only groups that actually contribute a retained row (not every id,
        # which also counts groups dropped for being too short or fully NaN'd
        # out by lags/gaps) — this feeds instrument-count/group diagnostics.
        n_groups=length(Set(r.id for r in panel_info)),
        id_time_to_y=id_time_to_y,
        id_time_to_diff_y=id_time_to_diff_y,
        valid_times=valid_times,
        formula=formula,
        exog_idx=exog_idx,
        transform=transform,
        time_instruments=time_instruments,
        fd=(y=panel.fd.y, X=X_fd, info=panel.fd.info),
        gmm=gmm,
        # Lag orders of the dependent variable appearing as regressors
        # (e.g. [1, 2] for `y ~ lag(y) + lag(y, 2) + x`); AndersonHsiao needs
        # one level instrument per such lag.
        y_lag_orders=[s.lag for s in x_specs if s.var == y_spec.var && s.lag > 0],
    )
end

# Dummies that are zero or collinear with later ones (and the constant) in the retained rows,
# because some period has no usable row. The effects of such periods are not identified.
function _redundant_dummies(X, dummies, constant)
    isempty(dummies) && return Int[]
    # the triangular factor has the same collinear columns as X and only a few rows
    R = qr(X[:, [constant; dummies]]).R
    rank_of(cols) = _qr_rank(qr(_unit_cols(R[:, cols]), _PIVOT))
    rank_of(axes(R, 2)) == size(R, 2) && return Int[]
    kept = collect(eachindex(constant))
    for j in size(R, 2):-1:(length(constant) + 1)
        rank_of([kept; j]) > length(kept) && push!(kept, j)
    end
    return [dummies[j - length(constant)] for j in setdiff(axes(R, 2), kept)]
end

# Per-individual transformation of concretely typed, (id, time)-sorted columns.
function _transform_panel(
    ids::AbstractVector,
    times::AbstractVector,
    periods::Vector{Int},
    y::Vector{Float64},
    x::Vector{Vector{Float64}},
    lags::Vector{Int},
    dummy_periods::AbstractVector,
    w::Vector{Vector{Float64}},
    n_cols::Int,
    system::Bool,
    transform::Symbol,
)
    ID, TIME = eltype(ids), eltype(times)
    Map = Dict{ID,Dict{TIME,Float64}}
    lev_map, diff_map = Map(), Map()
    gmm = [(levels=Map(), diffs=Map()) for _ in w]
    y_out, X_out = Float64[], Float64[]  # X_out holds the rows one after another
    panel_info = NamedTuple{(:id, :time, :is_level),Tuple{ID,TIME,Bool}}[]
    fd_y, fd_X = Float64[], Float64[]
    fd_info = NamedTuple{(:id, :time),Tuple{ID,TIME}}[]
    n_x, n_dummy = length(x), length(dummy_periods)

    # Differences of `v` between consecutive periods, keyed by the later time.
    function differences(v, rows)
        d = Dict{TIME,Float64}()
        for r in (first(rows) + 1):last(rows)
            periods[r] - periods[r - 1] == 1 || continue
            isfinite(v[r] - v[r - 1]) && (d[times[r]] = v[r] - v[r - 1])
        end
        return d
    end

    start = 1
    while start <= length(ids)
        stop = start
        while stop < length(ids) && isequal(ids[stop + 1], ids[start])
            stop += 1
        end
        rows, start = start:stop, stop + 1
        n_t = length(rows)
        id, offset = ids[first(rows)], first(rows) - 1
        group_periods = view(periods, rows)

        # Regressor levels, lagged by calendar period; dummies; level constant.
        X = zeros(n_t, n_cols)
        for j in 1:n_x, k in 1:n_t
            target = group_periods[k] - lags[j]
            src = searchsortedfirst(group_periods, target)
            found = src <= n_t && group_periods[src] == target
            X[k, j] = found ? x[j][offset + src] : NaN
        end
        for (jd, p) in enumerate(dummy_periods), k in 1:n_t
            X[k, n_x + jd] = times[offset + k] == p
        end
        system && (X[:, n_cols] .= 1.0)

        group_y = view(y, rows)
        lev_map[id] = Dict{TIME,Float64}(times[r] => y[r] for r in rows)
        for (m, v) in zip(gmm, w)
            m.levels[id] = Dict{TIME,Float64}(times[r] => v[r] for r in rows)
            m.diffs[id] = differences(v, rows)
        end

        # A row of first differences is usable if it has no gap and no missing value.
        usable_diff(k) =
            group_periods[k] - group_periods[k - 1] == 1 &&
            isfinite(group_y[k] - group_y[k - 1]) &&
            all(j -> isfinite(X[k, j] - X[k - 1, j]), 1:n_cols)
        function push_diff!(yy, XX, k)
            push!(yy, group_y[k] - group_y[k - 1])
            for j in 1:n_cols
                push!(XX, X[k, j] - X[k - 1, j])
            end
        end

        # The level equation's instrument Δy exists whether or not the
        # regressors of that differenced row do.
        diff_map[id] = differences(y, rows)
        if transform == :fd
            for k in 2:n_t
                usable_diff(k) || continue
                push_diff!(y_out, X_out, k)
                push!(panel_info, (id=id, time=times[offset + k], is_level=false))
            end
        else
            for k in 2:n_t  # first differences, kept only for the AR tests
                usable_diff(k) || continue
                push_diff!(fd_y, fd_X, k)
                push!(fd_info, (id=id, time=times[offset + k]))
            end
            # Forward orthogonal deviations (Arellano-Bover, 1995). Means run over
            # the *usable* future rows only; running sums keep it O(T).
            stars = Tuple{Int,Float64,Vector{Float64}}[]
            y_sum, x_sum, Tf = 0.0, zeros(n_cols), 0
            for k in n_t:-1:1
                isfinite(group_y[k]) && all(isfinite, view(X, k, :)) || continue
                if Tf > 0
                    c = sqrt(Tf / (Tf + 1))
                    push!(stars, (k, c * (group_y[k] - y_sum / Tf), c .* (X[k, :] .- x_sum ./ Tf)))
                end
                y_sum += group_y[k]
                x_sum .+= view(X, k, :)
                Tf += 1
            end
            for (k, y_star, x_star) in reverse!(stars)
                push!(y_out, y_star)
                append!(X_out, x_star)
                push!(panel_info, (id=id, time=times[offset + k], is_level=false))
            end
        end

        # Level equation (System GMM): every row with complete data, as `xtabond2`.
        system || continue
        for k in 1:n_t
            isfinite(group_y[k]) && all(isfinite, view(X, k, :)) || continue
            push!(y_out, group_y[k])
            append!(X_out, view(X, k, :))
            push!(panel_info, (id=id, time=times[offset + k], is_level=true))
        end
    end

    as_matrix(v) = permutedims(reshape(v, n_cols, length(v) ÷ n_cols))
    return (
        y=y_out,
        X=as_matrix(X_out),
        panel_info=panel_info,
        levels=lev_map,
        diffs=diff_map,
        fd=(y=fd_y, X=as_matrix(fd_X), info=fd_info),
        gmm=gmm,
    )
end
