# Random estimators, options, gaps and missing values: a fit either works or fails with a
# readable error, and does not depend on row order, id type or the origin of time.
using Test
using DynamicPanelModels
using DataFrames
using Random

function fuzz_case(rng)
    N, T = rand(rng, (1, 2, 3, 8, 30, 80)), rand(rng, 2:9)
    d = DataFrame(; id=repeat(1:N; inner=T), t=repeat(1:T, N))
    d.y, d.x, d.z = randn(rng, N * T), randn(rng, N * T), randn(rng, N * T)
    d = d[rand(rng, N * T) .> rand(rng, (0.0, 0.1, 0.3)), :]
    if rand(rng) < 0.2 && nrow(d) > 0
        d.x = Vector{Union{Missing,Float64}}(d.x)
        d.x[rand(rng, 1:nrow(d))] = missing
    end
    M = rand(rng, (DifferenceGMM, SystemGMM, AndersonHsiao))
    formula = rand(
        rng,
        (
            "y ~ lag(y)",
            "y ~ lag(y) + x",
            "y ~ lag(y,1:2) + x",
            "y ~ lag(y) + lag(x,0:1) + z",
            "y ~ x",
        ),
    )
    kw = Dict{Symbol,Any}(:formula => formula, :id_col => :id, :time_col => :t)
    rand(rng) < 0.3 && (kw[:collapse] = true)
    rand(rng) < 0.25 && (kw[:time_effects] = true)
    rand(rng) < 0.2 && M === DifferenceGMM && (kw[:transform] = :fod)
    occursin("x", formula) &&
        rand(rng) < 0.4 &&
        (kw[rand(rng, (:exog, :endogenous, :predetermined))] = ["x"])
    rand(rng) < 0.15 && (kw[:max_lag] = rand(rng, 1:4))
    rand(rng) < 0.15 && (kw[:min_lag] = rand(rng, 1:4))
    rand(rng) < 0.1 && (kw[:max_lags] = rand(rng, 1:3))
    model = M === AndersonHsiao ? M() : M(; robust=rand(rng, Bool), steps=rand(rng, 1:2))
    return d, model, kw
end

function fit_and_diagnose(d, model, kw)
    m = fit(model, d; kw...)
    info = m.metadata[:panel_info]
    id, t = [r.id for r in info], [r.time for r in info]
    foreach(order -> ar_test(m, order, id, t), 1:2)
    sargan_test(m)
    jarque_bera_test(m)
    confint(m)
    k = length(m.coef)
    wald = wald_test(m, [i == j for i in 1:k, j in 1:k] .* 1.0, zeros(k))
    all(isfinite, m.vcov) || @test isnan(wald.stat)
    sprint(show, m)
    return m
end

# the outcome of a case: the fit, a readable error, or a failure of the test
function try_fit(d, model, kw)
    try
        return fit_and_diagnose(d, model, kw)
    catch e
        e isa Union{ErrorException,ArgumentError} || rethrow()
        return nothing
    end
end

@testset "random options and data" begin
    fitted = 0
    Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        for seed in 1:300
            rng = MersenneTwister(seed)
            d, model, kw = fuzz_case(rng)
            nrow(d) == 0 && continue
            m = try_fit(d, model, kw)
            m === nothing && continue
            fitted += 1
            # compare numbers only where they are well determined
            k = length(m.coef)
            wellposed = k <= m.n_instruments < m.n_groups && m.n_groups >= 30
            other = d[shuffle(rng, 1:nrow(d)), :]
            other.id = ["f" * lpad(81 - i, 3, '0') for i in other.id]
            other.t = other.t .+ 1990
            m2 = try_fit(other, model, kw)
            @test m2 !== nothing
            m2 === nothing && continue
            @test (nobs(m2), ninstruments(m2)) == (nobs(m), ninstruments(m))
            wellposed && @test isapprox(m2.coef, m.coef; rtol=1e-4, atol=1e-8)
            wellposed && @test isapprox(stderror(m2), stderror(m); rtol=1e-3, atol=1e-8, nans=true)
        end
    end
    @test fitted > 100
end
