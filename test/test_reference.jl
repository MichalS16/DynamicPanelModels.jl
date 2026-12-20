# An independent implementation, written from the formulas with dense matrices, against `fit` on
# random unbalanced panels and options. It shares no code with the package: H comes from the
# transformation matrices, instruments are reduced to an orthonormal basis, and the derivative in
# the Windmeijer correction is numerical.
using Test
using DynamicPanelModels
using DataFrames
using LinearAlgebra
using Random

# Y, X: individuals × periods, NaN where missing. `nothing` if the case is not well posed.
function reference_fit(Y, X, o)
    N, T = size(Y)
    regressors = Function[(i, t) -> t > l ? Y[i, t - l] : NaN for l in o.y_lags]
    push!(regressors, (i, t) -> X[i, t])
    n_main = length(regressors)
    system = o.kind in (:system, :sysfod)
    fod = o.kind in (:fod, :sysfod)
    system && push!(regressors, (i, t) -> 1.0)
    o.time_effects && append!(regressors, [(i, t) -> Float64(t == p) for p in T:-1:1])

    # rows: transformed y and regressors; D holds each row's error as a combination of ε_1..ε_T
    y, Xr, D, info = Float64[], Vector{Float64}[], Vector{Float64}[], Tuple{Int,Int,Bool}[]
    fd = Tuple{Float64,Vector{Float64},Int,Int}[]  # first differences, for the AR tests
    for i in 1:N
        R = [r(i, t) for t in 1:T, r in regressors]
        complete = [isfinite(Y[i, t]) && all(isfinite, R[t, :]) for t in 1:T]
        unit(t) = Float64.(1:T .== t)
        function add!(d, t, level)
            at = findall(!iszero, d)
            push!(y, dot(d[at], Y[i, at]))
            push!(Xr, vec(d[at]' * R[at, :]))
            push!(D, d)
            return push!(info, (i, t, level))
        end
        for t in 2:T
            complete[t] && complete[t - 1] || continue
            push!(fd, (Y[i, t] - Y[i, t - 1], R[t, :] - R[t - 1, :], i, t))
            fod || add!(unit(t) - unit(t - 1), t, false)
        end
        for t in 1:(fod ? T - 1 : 0)
            later = [s for s in (t + 1):T if complete[s]]
            complete[t] && !isempty(later) || continue
            n = length(later)
            add!(sqrt(n / (n + 1)) * (unit(t) - sum(unit, later) / n), t, false)
        end
        system && foreach(t -> complete[t] && add!(unit(t), t, true), 1:T)
    end
    (isempty(y) || isempty(fd)) && return nothing
    rows(v) = permutedims(reduce(hcat, v))
    X_all = rows(Xr)
    kept = Int[]
    for k in axes(X_all, 2)
        rank(X_all[:, [kept; k]]; rtol=1e-9) > length(kept) && push!(kept, k)
    end
    1:n_main ⊆ kept || return nothing
    Xt, k, n = X_all[:, kept], length(kept), length(y)

    # instruments: lags `a` in xtabond2 numbering, one column per lag (and period)
    columns = Dict{Any,Vector{Float64}}()
    set!(key, row, v) = isfinite(v) && (get!(() -> zeros(n), columns, key)[row] = v)
    first_lag = max(2, o.min_lag)
    variables = [(:y, Y, 0)]
    o.role == :endogenous && push!(variables, (:x, X, 0))
    o.role == :predetermined && push!(variables, (:x, X, 1))
    for (row, (i, t, level)) in enumerate(info), (name, V, closer) in variables
        if level
            s = t - first_lag + 1 + closer
            s >= 2 && set!((name, :level, o.collapse || t), row, V[i, s] - V[i, s - 1])
        else
            for a in first_lag:min(o.max_lag, T)
                s = t - a + closer + fod
                s >= 1 && set!((name, a, o.collapse || t), row, V[i, s])
            end
        end
    end
    own = [j for (j, c) in enumerate(kept) if c > n_main || (c == n_main && o.role == :exog)]
    Z = reduce(hcat, [collect(values(columns)); [Xt[:, j] for j in own]]; init=zeros(n, 0))
    size(Z, 2) == 0 && return nothing
    F = svd(Z ./ map(c -> max(norm(c), 1e-300), eachcol(Z))')
    q = count(>(1e-9 * F.S[1]), F.S)
    Z = F.U[:, 1:q]
    ids = first.(info)
    groups = [findall(==(g), ids) for g in unique(ids)]
    k <= q < length(groups) && length(groups) >= 25 || return nothing

    # one-step and two-step GMM
    H(g) = o.kind == :fod ? Matrix(1.0I, length(g), length(g)) : rows(D[g]) * rows(D[g])'
    S, s = Z' * Xt, Z' * y
    W1 = inv(sum(Z[g, :]' * H(g) * Z[g, :] for g in groups))
    cond(S' * W1 * S) < 1e8 || return nothing
    solve(W) = (S' * W * S) \ (S' * W * s)
    moments(b) = reduce(hcat, [Z[g, :]' * (y - Xt * b)[g] for g in groups])
    Ω(b) = moments(b) * moments(b)'
    b1 = solve(W1)
    cond(Ω(b1)) < 1e10 || return nothing
    W2 = inv(Ω(b1))
    b2 = solve(W2)
    B1, B2 = inv(S' * W1 * S), inv(S' * W2 * S)
    V1 = B1 * S' * W1 * Ω(b1) * W1 * S * B1
    e1 = (y - Xt * b1)[.!last.(info)]
    σ2 = sum(abs2, e1) / ((length(e1) - (k - system)) * (fod ? 1 : 2))
    J = dot(s - S * b2, W2 * (s - S * b2))
    if o.steps == 1
        b, W, B, V = b1, W1, B1, o.robust ? V1 : σ2 * B1
        o.robust || system || (J = dot(s - S * b1, W1 * (s - S * b1)) / σ2)
    else
        b, W, B, V = b2, W2, B2, B2
        if o.robust
            h = 1e-3 * sqrt.(diag(V1))  # in units of the estimate's own uncertainty
            two(b) = solve(inv(Ω(b)))
            slope(j, h) = (d=h .* (1:k .== j); (two(b1 + d) - two(b1 - d)) / 2h)
            # Richardson extrapolation of the central difference
            dB = reduce(hcat, [(4 * slope(j, h[j] / 2) - slope(j, h[j])) / 3 for j in 1:k])
            V = B2 + dB * B2 + B2 * dB' + dB * V1 * dB'
        end
    end

    # Arellano-Bond tests on first differences
    e = first.(fd) - rows(getindex.(fd, 2))[:, kept] * b
    position = Dict((f[3], f[4]) => r for (r, f) in enumerate(fd))
    ar = map(1:2) do m
        e_lag = [
            haskey(position, (f[3], f[4] - m)) ? e[position[(f[3], f[4] - m)]] : 0.0 for f in fd
        ]
        a = rows(getindex.(fd, 2))[:, kept]' * e_lag
        project = W * S * B * a
        if o.kind == :fd && o.steps == 1 && !o.robust
            σe = [(g, sum(abs2, e) / (2 * (length(e) - k)) * H(g) * e_lag[g]) for g in groups]
            own_part = sum(dot(e_lag[g], h) for (g, h) in σe)
            cross = sum(dot(project, Z[g, :]' * h) for (g, h) in σe)
        else
            c = [
                sum(e[r] * e_lag[r] for r in eachindex(fd) if fd[r][3] == ids[g[1]]; init=0.0) for
                g in groups
            ]
            own_part, cross = sum(abs2, c), dot(c, moments(b)' * project)
        end
        variance = own_part - 2cross + dot(a, V * a)
        return variance > 0 ? dot(e, e_lag) / sqrt(variance) : NaN
    end
    main = 1:n_main
    return (coef=b[main], se=sqrt.(diag(V)[main]), J=q > k ? J : NaN, size=(n, q, k), ar=ar)
end

function random_panel(rng)
    N, T = rand(rng, (40, 80, 150)), rand(rng, 4:8)
    Y, X = fill(NaN, N, T), fill(NaN, N, T)
    for i in 1:N
        η, scale = randn(rng), exp(0.5 * randn(rng))
        y, x = 2η, 0.0
        for t in -8:T
            e = scale * randn(rng)
            x = 0.5x + randn(rng) + 0.3e + 0.3η
            y = 0.5y + 0.5x + η + e + (t == 3)
            t >= 1 && ((Y[i, t], X[i, t]) = (y, x))
        end
    end
    absent = rand(rng, N, T) .< rand(rng, (0.0, 0.1, 0.25))
    rand(rng) < 0.15 && (absent[:, rand(rng, 2:(T - 1))] .= true)  # a period nobody reports
    Y[absent] .= NaN
    X[absent] .= NaN
    X[rand(rng, 1:N), rand(rng, 1:T)] = NaN
    cell(v) = isnan(v) ? missing : v
    df = DataFrame([
        (id=i, t=t, y=cell(Y[i, t]), x=cell(X[i, t])) for i in 1:N for t in 1:T if !absent[i, t]
    ])
    return Y, X, df
end

@testset "an independent implementation gives the same numbers" begin
    compared = 0
    Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        for seed in 1:200
            rng = MersenneTwister(seed)
            Y, X, df = random_panel(rng)
            o = (
                kind=rand(rng, (:fd, :fod, :system, :sysfod)),
                y_lags=rand(rng, (1:1, 1:1, 1:2)),
                role=rand(rng, (:none, :exog, :predetermined, :endogenous)),
                time_effects=rand(rng) < 0.4,
                collapse=rand(rng, Bool),
                steps=rand(rng, 1:2),
                robust=rand(rng, Bool),
                min_lag=rand(rng, (1, 1, 2, 3)),
                max_lag=rand(rng, (100, 100, 4, 3)),
            )
            expected = reference_fit(Y, X, o)
            expected === nothing && continue
            M = o.kind in (:system, :sysfod) ? SystemGMM : DifferenceGMM
            m = fit(
                M(; robust=o.robust, steps=o.steps),
                df;
                formula="y ~ lag(y, $(first(o.y_lags)):$(last(o.y_lags))) + x",
                id_col=:id,
                time_col=:t,
                transform=o.kind in (:fod, :sysfod) ? :fod : :fd,
                time_effects=o.time_effects,
                collapse=o.collapse,
                min_lag=o.min_lag,
                max_lag=o.max_lag,
                (o.role == :none ? () : (o.role => ["x"],))...,
            )
            compared += 1
            main = eachindex(expected.coef)
            @test (nobs(m), ninstruments(m), length(coef(m))) == expected.size
            @test coef(m)[main] ≈ expected.coef rtol = 1e-6
            @test stderror(m)[main] ≈ expected.se rtol = 1e-5
            @test isnan(expected.J) ? isnan(m.j_pval) : isapprox(m.j_stat, expected.J; rtol=1e-6)
            @test [ar_test(m, j).stat for j in 1:2] ≈ expected.ar rtol = 1e-5 nans = true
        end
    end
    @test compared > 80
end
