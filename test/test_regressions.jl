using Dates
using DynamicPanelModels
using SparseArrays
using DataFrames
using Random
using RecipesBase
using Test

@testset "Regressions" begin
    rng = MersenneTwister(1)
    rows = NamedTuple[]
    for i in 1:500
        η = randn(rng)
        y = 2η + randn(rng)   # stationary start: η / (1 - 0.5)
        for t in -9:6
            x = randn(rng)
            y = 0.5y + 0.8x + η + 0.5randn(rng)
            t >= 1 && push!(rows, (id=i, t=t, y=y, x=x))
        end
    end
    df = DataFrame(rows)
    kw = (formula="y ~ lag(y) + x", id_col=:id, time_col=:t, exog=["x"])
    prep(d) = get_diff_data(d, :id, :t, "y ~ lag(y) + x", DifferenceGMM())

    @testset "lags follow calendar time across a gap" begin
        gap = df[(df.id .== 1) .& (df.t .!= 4), :]
        # t=4 missing: Δ at t=4, 5 impossible, and t=6 needs L.y at t=5, which needs y4.
        @test [r.time for r in prep(gap).panel_info] == [3]
    end

    @testset "time may step by more than one" begin
        spaced = copy(df)
        spaced.t = 2000 .+ 5 .* spaced.t
        @test fit(DifferenceGMM(), spaced; kw...).coef ≈ fit(DifferenceGMM(), df; kw...).coef
    end

    @testset "missing values" begin
        typed = copy(df)
        typed.x = Vector{Union{Missing,Float64}}(typed.x)
        @test fit(DifferenceGMM(), typed; kw...).coef ≈ fit(DifferenceGMM(), df; kw...).coef
        typed.x[3] = missing
        # a missing x at t=3 removes exactly the differences at t=3 and t=4 of that individual
        with_missing = fit(DifferenceGMM(), typed; kw...)
        @test nobs(with_missing) == nobs(fit(DifferenceGMM(), df; kw...)) - 2
        @test all(isfinite, with_missing.coef)
    end

    @testset "non-finite transforms drop rows" begin
        d = copy(df)
        d.x = abs.(d.x)
        d.x[3] = 0.0
        m = fit(DifferenceGMM(), d; formula="y ~ lag(y) + log(x)", id_col=:id, time_col=:t)
        @test nobs(m) == 500 * 4 - 2  # log(0) at t=3 removes two differences
        @test all(isfinite, m.coef)
    end

    @testset "FOD keeps observations before a gap" begin
        gap = df[(df.id .== 1) .& (df.t .!= 5), :]
        d = get_diff_data(gap, :id, :t, "y ~ lag(y) + x", DifferenceGMM(); transform=:fod)
        @test [r.time for r in d.panel_info] == [2, 3]
    end

    @testset "System GMM AR(2) ignores level residuals" begin
        m = fit(SystemGMM(; robust=true, steps=2), df; kw...)
        info = m.metadata[:panel_info]
        ar2 = ar_test(m, 2, [r.id for r in info], [r.time for r in info])
        @test abs(ar2.stat) < 3
    end

    @testset "only one or two steps" begin
        @test_throws ArgumentError DifferenceGMM(; steps=3)
        @test_throws ArgumentError fit(DifferenceGMM(), df; kw..., steps=3)
    end

    @testset "wald_test takes integer restrictions" begin
        m = fit(DifferenceGMM(), df; kw...)
        @test wald_test(m, [1 0], [0]).dof == 1
    end

    @testset "results do not depend on the units of the data" begin
        for M in (DifferenceGMM, SystemGMM, AndersonHsiao), unit in (1e-7, 1e6)
            d = copy(df)
            d.y .*= unit
            d.x .*= unit
            @test fit(M(), d; kw...).coef[1] ≈ fit(M(), df; kw...).coef[1] rtol = 1e-6
        end
        first_stage(d) = fit(DifferenceGMM(), d; kw...).metadata[:first_stage_F]
        d = copy(df)
        d.x .*= 1e6
        @test first_stage(d) ≈ first_stage(df) rtol = 1e-6
        d = copy(df)
        d.x .*= 1e11   # not collinear, only large
        @test fit(DifferenceGMM(), d; kw...).coef[1] ≈ fit(DifferenceGMM(), df; kw...).coef[1]
    end

    @testset "more instruments than groups" begin
        small = df[df.id .<= 4, :]
        one = fit(DifferenceGMM(; robust=true), small; kw...)
        @test ninstruments(one) > ngroups(one)
        two = @test_logs (:warn, r"More instruments") match_mode = :any fit(
            DifferenceGMM(; robust=true, steps=2), small; kw...
        )
        @test all(isfinite, two.coef)
        @test !isapprox(two.j_stat, ngroups(two); atol=1e-3)
    end

    @testset "System GMM level instrument survives an unusable differenced row" begin
        d = get_diff_data(df, :id, :t, "y ~ lag(y)", SystemGMM())
        # Δy of period 2 has no lagged regressor, yet instruments the level row of period 3.
        @test haskey(d.id_time_to_diff_y[1], 2)
        m = fit(SystemGMM(), df; formula="y ~ lag(y)", id_col=:id, time_col=:t)
        @test ninstruments(m) == 10 + 4 + 1
    end

    @testset "wald_test counts independent restrictions" begin
        m = fit(DifferenceGMM(; robust=true), df; kw...)
        once = wald_test(m, [1 0], [0.4])
        twice = wald_test(m, [1 0; 2 0], [0.4, 0.8])
        @test twice.dof == once.dof == 1
        @test twice.stat ≈ once.stat
        @test_throws ArgumentError wald_test(m, [1 0; 1 0], [0.4, 0.5])
    end
end

# `pydynpd` 0.2.2 and an independent NumPy implementation of the Roodman (2009)
# formulas give these numbers for :fod on the EmplUK data.
@testset "FOD matches an independent implementation" begin
    df = load_empluk()
    kw = (formula="n ~ lag(n) + w + k", id_col=:firm, time_col=:year, exog=["w", "k"])
    for (steps, b, se, ar) in (
        (1, [0.39711, -0.52231, 0.43529], [0.13367, 0.10366, 0.07562], [-3.2544, -0.5745]),
        (2, [0.33316, -0.47443, 0.46606], [0.12929, 0.10104, 0.08354], [-1.6162, -0.5756]),
    )
        m = fit(DifferenceGMM(; robust=true, steps=steps), df; kw..., transform=:fod)
        id = [r.id for r in m.metadata[:panel_info]]
        t = [r.time for r in m.metadata[:panel_info]]
        @test coef(m) ≈ b atol = 1e-4
        @test stderror(m) ≈ se atol = 1e-4
        @test [ar_test(m, o, id, t).stat for o in 1:2] ≈ ar atol = 2e-3
    end
end

# Two-step numbers from `pydynpd` 0.2.2 (a port of `xtabond2`) on EmplUK.
@testset "System GMM and GMM-style regressors match pydynpd" begin
    df = load_empluk()
    two_step(M, f; kw...) =
        fit(M(; robust=true, steps=2), df; formula=f, id_col=:firm, time_col=:year, kw...)
    function check(m, b, se, ni, ar)
        id = [r.id for r in m.metadata[:panel_info]]
        t = [r.time for r in m.metadata[:panel_info]]
        @test ninstruments(m) == ni
        @test coef(m) ≈ b atol = 1e-4
        @test stderror(m) ≈ se atol = 1e-4
        @test [ar_test(m, o, id, t).stat for o in 1:2] ≈ ar atol = 2e-3
    end

    m = two_step(SystemGMM, "n ~ lag(n)")
    check(m, [1.14905, -0.16905], [0.06932, 0.06936], 36, [-2.1876, -1.4558])
    @test m.j_stat ≈ 85.6294 atol = 1e-3

    # Endogenous w, predetermined k: instrumented by their own lags.
    f = "n ~ lag(n) + w + k"
    kw = (endogenous=["w"], predetermined=["k"])
    check(
        two_step(DifferenceGMM, f; kw...),
        [0.37775, -0.83419, 0.43927],
        [0.0793, 0.12614, 0.08072],
        91,
        [-2.7958, -0.9463],
    )
    check(
        two_step(SystemGMM, f; kw..., collapse=true),
        [0.40898, -1.01394, 0.32161, 3.93009],
        [0.11847, 0.18253, 0.10263, 0.59197],
        26,
        [-2.4568, -0.9557],
    )
    check(
        two_step(DifferenceGMM, f; kw..., transform=:fod),
        [0.36366, -0.89799, 0.41182],
        [0.08139, 0.14942, 0.08497],
        91,
        [-2.7416, -0.9216],
    )
    @test_throws ErrorException two_step(DifferenceGMM, f; endogenous=["ys"])
    @test_throws ErrorException two_step(DifferenceGMM, f; endogenous=["n"])
    @test_throws ErrorException two_step(DifferenceGMM, f; exog=["w"], endogenous=["w"])
    @test_throws ErrorException fit(
        AndersonHsiao(), df; formula=f, id_col=:firm, time_col=:year, endogenous=["ys"]
    )
    @test_throws ArgumentError fit(
        AndersonHsiao(), df; formula=f, id_col=:firm, time_col=:year, endogenous=["w"]
    )
end

@testset "exog is one instrument shared by both equations (pydynpd)" begin
    df = load_empluk()
    m = fit(
        SystemGMM(; robust=true, steps=2),
        df;
        formula="n ~ lag(n) + w + k",
        id_col=:firm,
        time_col=:year,
        exog=["w", "k"],
    )
    @test coef(m) ≈ [0.64674, -0.24569, 0.28342, 1.22978] atol = 1e-4
    @test stderror(m) ≈ [0.08425, 0.09123, 0.06264, 0.33852] atol = 1e-4
    @test ninstruments(m) == 38
    @test m.j_stat ≈ 61.4664 atol = 1e-3
end

@testset "a period missing for every individual is a gap" begin
    grid = DynamicPanelModels._time_grid
    @test grid([202011, 202012, 202101, 202103]) == [202011, 202012, 202101, 202102, 202103]
    @test grid([Date(2020, 1, 31), Date(2020, 2, 29), Date(2020, 4, 30)]) ==
        [Date(2020, 1, 31), Date(2020, 2, 29), Date(2020, 3, 31), Date(2020, 4, 30)]
    @test grid([Date(2020, 1, 1), Date(2020, 4, 1), Date(2020, 10, 1)]) ==
        [Date(2020, m, 1) for m in (1, 4, 7, 10)]
end

@testset "FOD lag limits are numbered as in xtabond2 (pydynpd)" begin
    df = load_empluk()
    m = fit(
        DifferenceGMM(; robust=true, steps=2),
        df;
        formula="n ~ lag(n) + w",
        id_col=:firm,
        time_col=:year,
        exog=["w"],
        transform=:fod,
        min_lag=2,
        max_lag=3,
    )
    @test coef(m) ≈ [0.78198, -0.57413] atol = 1e-4
    @test ninstruments(m) == 14
end

@testset "time effects, gaps, diff-in-Hansen, Wald and Anderson-Hsiao on EmplUK" begin
    # Reference values: pydynpd 0.2.2; Anderson-Hsiao computed from its IV formula.
    df = sort!(load_empluk(), [:firm, :year])
    two_step(M, data; kw...) = fit(
        M(; robust=true, steps=2),
        data;
        formula="n ~ lag(n) + w + k",
        id_col=:firm,
        time_col=:year,
        exog=["w", "k"],
        kw...,
    )

    m = two_step(DifferenceGMM, df; time_effects=true)
    @test coef(m)[1:4] ≈ [0.2617, -0.36811, 0.28401, -0.02524] atol = 1e-4
    @test m.j_stat ≈ 40.0905 atol = 1e-3

    # drop one interior year from every third firm
    drop = Set(
        (g.firm[1], g.year[div(nrow(g), 2) + 1]) for g in groupby(df, :firm) if g.firm[1] % 3 == 0
    )
    gaps = df[[!((r.firm, r.year) in drop) for r in eachrow(df)], :]
    g = two_step(SystemGMM, gaps)
    @test coef(g) ≈ [0.54987, -0.26603, 0.36058, 1.44723] atol = 1e-4
    @test stderror(g) ≈ [0.11671, 0.10406, 0.09226, 0.40262] atol = 1e-4

    full = two_step(DifferenceGMM, df)
    fewer = two_step(DifferenceGMM, df; max_lag=4)
    @test wald_test(full, [0 1 0; 0 0 1], [0, 0]).stat ≈ 49.6487 atol = 1e-3

    ah = fit(
        AndersonHsiao(), df; formula="n ~ lag(n) + w", id_col=:firm, time_col=:year, exog=["w"]
    )
    @test coef(ah) ≈ [1.19769, -0.5864] atol = 1e-4
    @test stderror(ah) ≈ [0.20862, 0.27397] atol = 1e-4
    @test jarque_bera_test(ah).stat ≈ 3095.2428 atol = 1e-2
end

@testset "Arellano-Bond (1991) Table 4, model a1, as printed in Stata's xtabond manual" begin
    df = load_empluk()
    a1(robust) = fit(
        DifferenceGMM(; robust=robust),
        df;
        formula="n ~ lag(n, 1:2) + lag(w, 0:1) + lag(k, 0:2) + lag(ys, 0:2)",
        id_col=:firm,
        time_col=:year,
        exog=["w", "L.w", "k", "L.k", "L2.k", "ys", "L.ys", "L2.ys"],
        time_effects=true,
    )
    for (robust, se, ar, J) in (
        (false, [0.1486163, 0.0444365, 0.0657694], [-3.9394, -0.54239], 65.81806),
        (true, [0.1445943, 0.0560155, 0.1782055], [-3.5996, -0.51603], 31.38142),  # Hansen
    )
        m = a1(robust)
        @test coef(m)[1:3] ≈ [0.6862261, -0.0853582, -0.6078208] atol = 1e-6
        @test stderror(m)[1:3] ≈ se atol = 1e-6
        @test m.j_stat ≈ J atol = 1e-4
        info = m.metadata[:panel_info]
        id, t = [r.id for r in info], [r.time for r in info]
        @test [ar_test(m, o, id, t).stat for o in 1:2] ≈ ar atol = 1e-4
    end
end

@testset "System GMM reproduces the Blundell-Bond (1998) Monte Carlo" begin
    # Table 2a, N = 200, T = 4, alpha = 0.8: two-step SYS mean 0.805 (sd 0.12).
    rng = MersenneTwister(1998)
    alpha = 0.8
    estimates = map(1:200) do _
        id, t, y = Int[], Int[], Float64[]
        for i in 1:200
            eta = randn(rng)
            v = eta / (1 - alpha) + randn(rng) / sqrt(1 - alpha^2)
            for s in 1:4
                s > 1 && (v = alpha * v + eta + randn(rng))
                push!(id, i)
                push!(t, s)
                push!(y, v)
            end
        end
        df = DataFrame(; id, t, y)
        model = SystemGMM(; robust=true, steps=2)
        coef(fit(model, df; formula="y ~ lag(y)", id_col=:id, time_col=:t))[1]
    end
    @test sum(estimates) / 200 ≈ 0.805 atol = 0.035
end

@testset "docstring examples run" begin
    sandbox = Module()
    Core.eval(
        sandbox,
        quote
            using DynamicPanelModels, DataFrames, Random
            rng = MersenneTwister(1)
            df = DataFrame(; id=repeat(1:40; inner=7), time=repeat(1:7, 40))
            df.x = randn(rng, 280)
            df.y = randn(rng, 280)
            m = fit(
                DifferenceGMM(robust=true, steps=2),
                df;
                formula="y ~ lag(y) + x",
                id_col=:id,
                time_col=:time,
                exog=["x"],
            )
            id = [r.id for r in m.metadata[:panel_info]]
            time = [r.time for r in m.metadata[:panel_info]]
        end,
    )
    ran = 0
    for file in readdir(joinpath(@__DIR__, "..", "src"); join=true)
        text = replace(read(file, String), "\r\n" => "\n")
        for example in eachmatch(r"^# Example\n```julia\n(.*?)^```"ms, text)
            code = example.captures[1]
            @test (include_string(sandbox, code); true)
            ran += 1
        end
    end
    @test ran >= 20
end

@testset "quarter codes, weekly and daily dates" begin
    grid = DynamicPanelModels._time_grid
    @test grid([20203, 20204, 20212]) == [20203, 20204, 20211, 20212]
    weeks = [Date(2024, 1, 3), Date(2024, 1, 10), Date(2024, 1, 24)]
    @test grid(weeks) == Date(2024, 1, 3):Day(7):Date(2024, 1, 24)
    # Sat 6 and Sun 7 January present: calendar data, so the 9th is a gap
    days = [Date(2024, 1, d) for d in (5, 6, 7, 8, 10)]
    @test grid(days) == Date(2024, 1, 5):Day(1):Date(2024, 1, 10)
    # business days: the weekend is not a gap
    business = [Date(2024, 1, d) for d in (4, 5, 8, 9)]
    @test grid(business) == business
end

@testset "SystemGMM is robust by default and warns on persistent data" begin
    @test SystemGMM().robust
    @test DifferenceGMM().robust
    rng = MersenneTwister(5)
    id, t, y = Int[], Int[], Float64[]
    for i in 1:200
        eta = randn(rng)
        v = 20 * eta + 3 * randn(rng)
        for s in 1:6
            v = 0.95 * v + eta + randn(rng)
            push!(id, i)
            push!(t, s)
            push!(y, v)
        end
    end
    df = DataFrame(; id, t, y)
    kw = (formula="y ~ lag(y)", id_col=:id, time_col=:t)
    @test_logs (:warn, r"persistent") match_mode = :any fit(SystemGMM(), df; kw...)
    @test_logs min_level = Base.CoreLogging.Warn fit(SystemGMM(), df; kw..., collapse=true)
end

function ar1_panel(rho; N=200, T=6)
    rng = MersenneTwister(11)
    id, t, y = Int[], Int[], Float64[]
    for i in 1:N
        eta = randn(rng)
        v = eta / (1 - rho) + randn(rng) / sqrt(1 - rho^2)
        for s in 1:T
            v = rho * v + eta + randn(rng)
            push!(id, i)
            push!(t, s)
            push!(y, v)
        end
    end
    return DataFrame(; id, t, y, x=randn(rng, N * T))
end

@testset "effective first-stage F (Montiel Olea & Pflueger)" begin
    kw = (formula="y ~ lag(y)", id_col=:id, time_col=:t)
    weak = @test_logs (:warn, r"Weak instruments") match_mode = :any fit(
        DifferenceGMM(), ar1_panel(0.95); kw...
    )
    @test weak.metadata[:first_stage_F] < weak.metadata[:first_stage_critical]
    strong = fit(DifferenceGMM(), ar1_panel(0.2; N=2000); kw...)
    @test strong.metadata[:first_stage_F] > strong.metadata[:first_stage_critical]

    # independent formula: |Q'x|² over the trace of the cluster-robust variance of Q'v
    x, Z = strong.X[:, 1], Matrix(strong.Z)
    Q = Matrix(qr(Z).Q)
    v = x - Q * (Q' * x)
    ids = [r.id for r in strong.metadata[:panel_info]]
    meat = sum(sum(abs2, Q[ids .== i, :]' * v[ids .== i]) for i in unique(ids))
    @test strong.metadata[:first_stage_F] ≈ sum(abs2, Q' * x) / meat

    # one instrument: the published 5% critical value for a 10% relative bias is 23.1
    one = fit(DifferenceGMM(), ar1_panel(0.5); kw..., collapse=true, max_lag=2)
    @test one.n_instruments == 1
    @test one.metadata[:first_stage_critical] ≈ 23.11 atol = 0.01

    # more than one endogenous regressor: the test does not apply
    two = fit(DifferenceGMM(), ar1_panel(0.5); kw..., formula="y ~ lag(y) + x")
    @test !haskey(two.metadata, :first_stage_F)
end

@testset "identification-robust confidence sets (Stock & Wright S test)" begin
    df = ar1_panel(0.8)
    kw = (id_col=:id, time_col=:t)
    # brute-force S(θ) = g'(Σ mᵢmᵢ')⁻¹g
    function S(m, θ)
        u = m.y - m.X * θ
        ids = [r.id for r in m.metadata[:panel_info]]
        M = reduce(hcat, [Matrix(m.Z)[ids .== i, :]' * u[ids .== i] for i in unique(ids)])
        g = vec(sum(M; dims=2))
        return dot(g, (M * M') \ g)
    end

    m = fit(DifferenceGMM(; robust=true, steps=2), df; formula="y ~ lag(y)", kw...)
    grid = -0.5:0.05:1.5
    critical = quantile(Chisq(m.n_instruments), 0.95)
    set = robust_confint(m, "L.y"; method=:S, grid=grid)
    inside = [b for b in grid if any(lo <= b <= hi for (lo, hi) in set.intervals)]
    @test inside == [b for b in grid if S(m, [b]) <= critical]

    # with a nuisance coefficient the objective is minimised over it
    m = fit(DifferenceGMM(; robust=true, steps=2), df; formula="y ~ lag(y) + x", exog=["x"], kw...)
    critical = quantile(Chisq(m.n_instruments - 1), 0.95)
    for b in (0.5, 0.7, 0.8, 0.95, 1.2)
        smallest = minimum(S(m, [b, c]) for c in -0.5:0.002:0.5)
        set = robust_confint(m, "L.y"; method=:S, grid=[b, b + 1e-9])
        @test !isempty(set.intervals) == (smallest <= critical)
    end

    @test_throws ArgumentError robust_confint(m, "z")
    @test_throws ArgumentError robust_confint(m, "L.y"; level=1.5)
    few = fit(DifferenceGMM(), ar1_panel(0.5; N=5); formula="y ~ lag(y)", kw...)
    @test_throws ArgumentError robust_confint(few, "L.y")

    system = fit(SystemGMM(; steps=2), ar1_panel(0.95); formula="y ~ lag(y)", kw..., collapse=true)
    set = robust_confint(system, "L.y")
    @test any(lo <= 0.95 <= hi for (lo, hi) in set.intervals)
end

@testset "loosely typed time column" begin
    # period 4 is missing for everyone, so only the step between periods reveals the gap
    d = DataFrame(;
        id=repeat(1:20; inner=8), time=repeat(1:8, 20), y=sin.(1:160), x=cos.((1:160) .^ 2)
    )
    d = d[d.time .!= 4, :]
    rows(d) = length(get_diff_data(d, :id, :time, "y ~ lag(y) + x", DifferenceGMM()).y)
    for T in (Union{Missing,Int}, Any)
        e = copy(d)
        e.time = convert(Vector{T}, e.time)
        @test rows(e) == rows(d) == 60
    end
    e = copy(d)
    e.time = convert(Vector{Union{Missing,Int}}, e.time)
    e.time[1] = missing
    @test_throws ErrorException rows(e)
end

@testset "effective F partials out exogenous regressors" begin
    df = ar1_panel(0.5; N=500)
    df.y .+= 0.5 .* df.x
    m = fit(DifferenceGMM(), df; formula="y ~ lag(y) + x", id_col=:id, time_col=:t, exog=["x"])
    W = m.X[:, 2]
    partial(v) = v - W * (W \ v)
    Z = Matrix(m.Z)
    Zr = mapslices(partial, Z[:, [norm(partial(Z[:, j])) > 1e-8 for j in axes(Z, 2)]]; dims=1)
    Q = Matrix(qr(Zr).Q)
    x = partial(m.X[:, 1])
    v = x - Q * (Q' * x)
    ids = [r.id for r in m.metadata[:panel_info]]
    meat = sum(sum(abs2, Q[ids .== i, :]' * v[ids .== i]) for i in unique(ids))
    @test m.metadata[:first_stage_F] ≈ sum(abs2, Q' * x) / meat
    @test occursin("Effective F:", sprint(show, m))
end

@testset "robust sets: K statistic, truncation, empty set" begin
    df = ar1_panel(0.8)
    fitted = fit(
        DifferenceGMM(; robust=true, steps=2), df; formula="y ~ lag(y)", id_col=:id, time_col=:t
    )
    # K from a numerical derivative of the brute-force objective: K = d'(D'WD)^-1 d, d = -S'/2
    ids = [r.id for r in fitted.metadata[:panel_info]]
    Z, X, y = Matrix(fitted.Z), fitted.X[:, 1], fitted.y
    M(b) = reduce(hcat, [Z[ids .== i, :]' * (y - b * X)[ids .== i] for i in unique(ids)])
    function S(b)
        m = M(b)
        g = vec(sum(m; dims=2))
        return dot(g, (m * m') \ g)
    end
    function K(b)
        m = M(b)
        W = inv(m * m')
        λ = W * vec(sum(m; dims=2))
        B = -(M(b + 1.0) - m)  # moments are linear in b
        D = B * (1 .- m' * λ)
        return (-(S(b + 1e-6) - S(b - 1e-6)) / 4e-6)^2 / dot(D, W * D)
    end
    q = fitted.n_instruments
    for b in (0.3, 0.6, 0.8, 0.9, 1.1)
        expected = K(b) <= quantile(Chisq(1), 0.96) && S(b) - K(b) <= quantile(Chisq(q - 1), 0.99)
        set = robust_confint(fitted, "L.y"; method=:KJ, grid=[b, b + 1e-9])
        @test !isempty(set.intervals) == expected
    end
    inside = robust_confint(fitted, "L.y"; grid=[0.79, 0.8, 0.81])
    @test inside.truncated && inside.intervals == [(0.79, 0.81)]
    # with instruments as weak as above the set may rightly reach this far
    strong = fit(
        DifferenceGMM(), ar1_panel(0.2; N=2000); formula="y ~ lag(y)", id_col=:id, time_col=:t
    )
    outside = @test_logs (:warn, r"Empty confidence set") robust_confint(
        strong, "L.y"; grid=[5.0, 6.0]
    )
    @test isempty(outside.intervals) && !outside.truncated
    @test_throws ArgumentError robust_confint(fitted, "L.y"; method=:LM)
    @test_throws ArgumentError robust_confint(fitted, "L.y"; grid=[1.0, 0.0])
end

@testset "input validation and warnings" begin
    df = ar1_panel(0.5)
    kw = (formula="y ~ lag(y) + x", id_col=:id, time_col=:t)
    m = fit(DifferenceGMM(), df; kw...)
    @test_throws ArgumentError confint(m; level=1.0)
    info = m.metadata[:panel_info]
    @test_throws ArgumentError ar_test(m, 0, [r.id for r in info], [r.time for r in info])
    @test_throws ErrorException fit(DifferenceGMM(), df; kw..., endogenous=["x", "x"])
    @test_throws ErrorException fit(DifferenceGMM(), df; kw..., endogenous=["z"])
    d = copy(df)
    d.id = convert(Vector{Union{Missing,Int}}, d.id)
    d.id[1] = missing
    @test_throws ErrorException fit(DifferenceGMM(), d; kw...)
    @test_logs (:warn, r"One-step SystemGMM") match_mode = :any fit(
        SystemGMM(; robust=false), df; kw...
    )
end

@testset "robust sets find the global minimum (EmplUK, several local minima)" begin
    df = load_empluk()
    m = fit(
        SystemGMM(; steps=2),
        df;
        formula="n ~ lag(n) + w + k",
        id_col=:firm,
        time_col=:year,
        endogenous=["w"],
        predetermined=["k"],
        collapse=true,
    )
    ids = [r.id for r in m.metadata[:panel_info]]
    moments(v) = reduce(hcat, [Matrix(m.Z)[ids .== i, :]' * v[ids .== i] for i in unique(ids)])
    a, B = moments(m.y), [moments(m.X[:, l]) for l in 1:4]
    q, rng = m.n_instruments, MersenneTwister(3)
    grid = 0.0:0.1:1.0
    # reference: many random starts on the sphere of directions
    expected = map(grid) do b
        H0 = a - b * B[1]
        basis = [[-H0 / norm(H0)]; [B[l] / norm(B[l]) for l in 2:4]]
        fits = [DynamicPanelModels._min_cue(randn(rng, 4), zero(a), basis, 1:4) for _ in 1:200]
        best = fits[argmin([f.S for f in fits])]
        K = DynamicPanelModels._k_statistic(best, B)
        K <= quantile(Chisq(1), 0.96) && best.S - K <= quantile(Chisq(q - 4), 0.99)
    end
    set = robust_confint(m, "L.n"; method=:KJ, grid=grid)
    @test [any(lo <= b <= hi for (lo, hi) in set.intervals) for b in grid] == expected
    @test any(expected) && !all(expected)
end

@testset "degenerate fits give NaN, not a crash" begin
    X = [1.0 0.0; 0.0 1.0; 1.0 1.0]
    y, Z = [1.0, 2.0, 3.0], spzeros(3, 2)
    degenerate = DynamicPanelResult(
        [0.5, 0.2],
        [0.04 0.0; 0.0 -3e-16],
        zeros(3),
        y,
        3,
        1,
        2,
        ["a", "b"],
        X,
        y,
        Z,
        [1.0 0.0; 0.0 1.0],
        0.0,
        1.0,
    )
    @test isequal(stderror(degenerate), [0.2, NaN])
    @test isnan(wald_test(degenerate, [1 0; 0 1], [0, 0]).pvalue)
    @test wald_test(degenerate, [1 0], [0]).stat ≈ 0.25 / 0.04
end

@testset "SystemGMM: exog correlated with the individual effect must not be declared exog" begin
    rng = MersenneTwister(8)
    id, t, y, x = Int[], Int[], Float64[], Float64[]
    for i in 1:500
        eta = randn(rng)
        v, w = 2eta, eta
        for s in 1:37
            w = 0.5w + 0.5eta + randn(rng)  # strictly exogenous, correlated with eta
            v = 0.5v + w + eta + randn(rng)
            s > 30 && (push!(id, i); push!(t, s - 30); push!(y, v); push!(x, w))
        end
    end
    df = DataFrame(; id, t, y, x)
    slope(; kw...) = coef(
        fit(SystemGMM(; steps=2), df; formula="y ~ lag(y) + x", id_col=:id, time_col=:t, kw...)
    )[2]
    @test slope(; exog=["x"]) > 1.2
    @test slope(; predetermined=["x"]) ≈ 1 atol = 0.1
end

@testset "formula edge cases" begin
    df = load_empluk()
    df.w = exp.(df.n)
    kw = (id_col=:firm, time_col=:year)
    spec = DifferenceGMM()
    # `@formula` with a transformed lhs must still get the weak-instrument diagnostic
    a = fit(spec, df; formula=@formula(log(w) ~ lag(log(w)) + k), exog=["k"], kw...)
    b = fit(spec, df; formula="log(w) ~ lag(log(w)) + k", exog=["k"], kw...)
    @test a.metadata[:first_stage_F] == b.metadata[:first_stage_F]
    @test_throws ErrorException fit(spec, df; formula="n ~ lag(n, 0:1) + k", kw...)
    @test_throws ErrorException fit(spec, df; formula="w ~ lag(w) + log(w)", kw...)
    @test_throws ErrorException fit(spec, df; formula=@formula(n ~ lag(n) + w & k), kw...)
    @test_logs (:warn, r"meaningless") match_mode = :any fit(
        DifferenceGMM(; robust=true), df[df.firm .== 1, :]; formula="n ~ lag(n) + k", kw...
    )
end

@testset "calendar, lag limits and short groups" begin
    # y = 0.5 L.y + x + effect + MA(1) error; `shock` is a period effect
    function panel(rng; N, T, θ=0.0, ρ=0.5, shock=zeros(T))
        rows = NamedTuple{(:id, :t, :y, :x),Tuple{Int,Int,Float64,Float64}}[]
        for i in 1:N
            η, u_lag = randn(rng), randn(rng)
            y = η / (1 - ρ)
            for t in -20:T
                x, u = randn(rng), randn(rng)
                y = ρ * y + η + x + u + θ * u_lag + (t >= 1 ? shock[t] : 0.0)
                u_lag = u
                t >= 1 && push!(rows, (id=i, t=t, y=y, x=x))
            end
        end
        return DataFrame(rows)
    end
    kw = (formula="y ~ lag(y) + x", id_col=:id, time_col=:t, exog=["x"])

    # With MA(1) errors only lags from 3 are valid, in the level equation Δy_{t-2} and earlier.
    ma = panel(MersenneTwister(1); N=4000, T=8, θ=0.6)
    @test fit(SystemGMM(), ma; kw..., min_lag=3).coef[1] ≈ 0.5 atol = 0.06
    @test fit(SystemGMM(), ma; kw...).coef[1] > 0.6  # Δy_{t-1} is invalid
    data = get_diff_data(ma, :id, :t, kw.formula, SystemGMM(); exog=["x"])
    # columns: lags 3 to 7 of y, the level-equation difference, x, _cons
    Z = build_instruments(SystemGMM(), data; min_lag=3, collapse=true)
    y_at = Dict((r.id, r.t) => r.y for r in eachrow(ma))
    level = findall(r -> r.is_level && r.time == 5, data.panel_info)
    @test length(level) == 4000
    @test all(level) do i
        id = data.panel_info[i].id
        Z[i, end - 2] ≈ y_at[(id, 3)] - y_at[(id, 2)]
    end

    # Usable rows only in 2002 and 2007: not adjacent, so no MA(1) term and no AR(1) pairs.
    blocks = panel(MersenneTwister(2); N=100, T=8)
    blocks.t .+= 1999
    blocks = blocks[in.(blocks.t, Ref([2000, 2001, 2002, 2005, 2006, 2007])), :]
    m = fit(DifferenceGMM(; robust=true), blocks; kw...)
    @test inv(m.W) ≈ 2 * Matrix(m.Z' * m.Z)
    info = m.metadata[:panel_info]
    @test isnan(ar_test(m, 1, [r.id for r in info], [r.time for r in info]).stat)

    # A period missing for everyone leaves some dummies unidentified; they are left out.
    hole = panel(MersenneTwister(3); N=100, T=10)
    hole = hole[hole.t .!= 6, :]
    @test fit(DifferenceGMM(), hole; kw..., time_effects=true).coef_names ==
        ["L.y", "x", "t=3", "t=4", "t=5", "t=9", "t=10"]
    @test fit(SystemGMM(), hole; kw..., time_effects=true).coef_names ==
        ["L.y", "x", "t=3", "t=4", "t=5", "t=8", "t=9", "t=10", "_cons"]
    fod = fit(DifferenceGMM(), hole; kw..., time_effects=true, transform=:fod)
    @test size(fod.metadata[:fd].X, 2) == length(fod.coef)

    # Without lags the first identified effect is period 2.
    static = panel(MersenneTwister(4); N=300, T=5, ρ=0.0, shock=[0.0, 5, 0, 0, 0])
    m = fit(DifferenceGMM(), static; kw..., formula="y ~ x", time_effects=true)
    @test m.coef_names == ["x", "t=2", "t=3", "t=4", "t=5"]
    @test m.coef[1:2] ≈ [1, 5] atol = 0.3

    # Groups with two observations still have a complete level row.
    short = panel(MersenneTwister(5); N=60, T=6)
    short = short[.!((short.id .> 40) .& (short.t .< 5)), :]
    m = fit(SystemGMM(), short; kw...)
    @test m.n_groups == 60
    @test count(r -> r.is_level, m.metadata[:panel_info]) == 40 * 5 + 20

    # Exactly identified: nothing is tested, so nothing is rejected.
    text = sprint(show, fit(AndersonHsiao(), short; kw...))
    @test occursin("exactly identified", text) && !occursin("rejected", text)
end

@testset "SystemGMM with min_lag=3 matches pydynpd" begin
    df = load_empluk()
    d = get_diff_data(df, :firm, :year, "n ~ lag(n) + w + k", SystemGMM(); exog=["w", "k"])
    # pydynpd 0.2.2, `n L1.n w k | gmm(n, 3:4) iv(w k)`, leaves out the first usable years
    keep = findall(r -> r.time >= (r.is_level ? 1978 : 1979), d.panel_info)
    s = merge(d, (y=d.y[keep], X=d.X[keep, :], panel_info=d.panel_info[keep], n_obs=length(keep)))
    m = DynamicPanelModels.estimate(SystemGMM(; steps=2), s; min_lag=3, max_lag=4)
    @test m.n_instruments == 20
    @test m.coef ≈ [0.8713090, -0.1307057, 0.1203733, 0.5586799] atol = 1e-6
    @test stderror(m) ≈ [0.0727453, 0.0551293, 0.0553240, 0.2468389] atol = 1e-6
    @test m.j_stat ≈ 49.6735822 atol = 1e-5
end

@testset "J test under heteroskedasticity, unidentified models, awkward inputs" begin
    # y = 0.5 L.y + x + effect + s_i * e, with s_i very different across individuals
    function panel(seed; N=300, T=6)
        rng = MersenneTwister(seed)
        rows = NamedTuple{(:id, :t, :y, :x),Tuple{Int,Int,Float64,Float64}}[]
        for i in 1:N
            η, s = randn(rng), exp(randn(rng))
            y = 2η
            for t in -10:T
                x = randn(rng)
                y = 0.5y + η + x + s * randn(rng)
                t >= 1 && push!(rows, (id=i, t=t, y=y, x=x))
            end
        end
        return DataFrame(rows)
    end
    kw = (formula="y ~ lag(y) + x", id_col=:id, time_col=:t, exog=["x"])
    rejections(robust) =
        count(s -> fit(DifferenceGMM(; robust=robust), panel(s); kw...).j_pval < 0.05, 1:60)
    @test rejections(true) <= 8     # nominal 3 of 60
    @test rejections(false) >= 40   # Sargan is not valid here

    df = panel(1)
    m = fit(DifferenceGMM(; robust=true), df; kw...)

    # nearly identical regressors: an error, not an arbitrary split of the coefficient
    df.x2 = df.x .+ 1e-7 .* randn(MersenneTwister(2), nrow(df))
    @test_throws ErrorException fit(
        DifferenceGMM(), df; kw..., formula="y ~ lag(y) + x + x2", exog=["x", "x2"]
    )

    # period 4 missing for everyone is a gap whatever the type of the dates
    hole = df[df.t .!= 4, :]
    as(f) = (d=copy(hole); d.t=f.(d.t); fit(DifferenceGMM(), d; kw...))
    @test as(t -> DateTime(2000 + t)).coef == as(t -> Date(2000 + t)).coef == as(identity).coef
    # text periods: "10" sorts before "2"
    long = panel(1; N=50, T=10)
    expected = fit(DifferenceGMM(), long; kw...).coef
    long.t = string.(long.t)
    @test_throws ErrorException fit(DifferenceGMM(), long; kw...)
    long.t = lpad.(long.t, 2, '0')
    @test fit(DifferenceGMM(), long; kw...).coef == expected

    # `exog` as written in the formula
    lags(names) = fit(DifferenceGMM(), df; kw..., formula="y ~ lag(y) + lag(x, 0:1)", exog=names)
    @test lags(["lag(x, 0:1)"]).coef == lags(["x", "L.x"]).coef

    # tests that need no extra arguments, or refuse a comparison of different data
    info = m.metadata[:panel_info]
    @test ar_test(m, 2).stat == ar_test(m, 2, [r.id for r in info], [r.time for r in info]).stat
    fewer = fit(DifferenceGMM(; robust=true), panel(2); kw..., collapse=true)
    @test_throws ErrorException diff_hansen_test(fewer, m)

    @test_throws ArgumentError fit(AndersonHsiao(), df; kw..., min_lag=3)

    # standard errors and the J test are labelled for what they are
    kw2 = merge(kw, (steps=2,))
    naive = @test_logs (:warn, r"Two-step standard errors") match_mode = :any fit(
        DifferenceGMM(; robust=false), df; kw2...
    )
    @test occursin("uncorrected", sprint(show, naive))
    @test occursin("corrected", sprint(show, fit(DifferenceGMM(; robust=true), df; kw2...)))
    small = fit(SystemGMM(), df[df.id .<= 12, :]; kw...)
    @test occursin("Not informative", sprint(show, small))
    @test !occursin("Not informative", sprint(show, m))

    # a mistyped period must not exhaust the memory
    typo = copy(df)
    typo.t[6] = 600
    @test fit(DifferenceGMM(), typo; kw...).n_instruments == m.n_instruments
    typo.t[6] = 60_000
    @test_throws ErrorException fit(DifferenceGMM(), typo; kw...)

    # two periods: the level equation has the instrument Δx_t of a predetermined regressor
    two = panel(3; N=3000)
    two = two[two.t .<= 2, :]
    two.y = two.x .+ (two.id .% 7) .+ randn(MersenneTwister(4), nrow(two))
    s = fit(SystemGMM(), two; kw..., formula="y ~ x", exog=String[], predetermined=["x"])
    @test s.coef[1] ≈ 1 atol = 0.2
end

@testset "robust_test: restrictions tested with the moment conditions" begin
    df = ar1_panel(0.8)
    df.y .+= 0.5 .* df.x
    kw = (formula="y ~ lag(y) + x", id_col=:id, time_col=:t, exog=["x"])
    m = fit(DifferenceGMM(; steps=2), df; kw...)

    # all coefficients fixed: the brute-force statistic
    ids = [r.id for r in m.metadata[:panel_info]]
    θ = [0.7, 0.4]
    u = m.y - m.X * θ
    M = reduce(hcat, [Matrix(m.Z)[ids .== i, :]' * u[ids .== i] for i in unique(ids)])
    g = vec(sum(M; dims=2))
    joint = robust_test(m, [1 0; 0 1], θ; method=:S)
    @test joint.stat ≈ dot(g, (M * M') \ g)
    @test joint.dof == m.n_instruments
    @test robust_test(m, [1 1; 1 -1], [1.1, 0.3]; method=:S).stat ≈ joint.stat  # the same hypothesis

    # one coefficient: the test that `robust_confint` inverts
    for method in (:S, :KJ), b in (0.5, 0.7, 0.8, 0.95, 1.2)
        set = robust_confint(m, "L.y"; method=method, grid=[b, b + 1e-9])
        @test !isempty(set.intervals) == (robust_test(m, [1 0], [b]; method=method).pvalue >= 0.05)
    end

    # a combination of coefficients, with the minimum found by a fine search
    function value(c)
        u = m.y - m.X * [c, 1.2 - c]
        M = reduce(hcat, [Matrix(m.Z)[ids .== i, :]' * u[ids .== i] for i in unique(ids)])
        g = vec(sum(M; dims=2))
        return dot(g, (M * M') \ g)
    end
    combined = robust_test(m, [1 1], [1.2]; method=:S)
    @test combined.stat ≈ minimum(value, 0.0:0.001:1.2) atol = 1e-2
    @test combined.dof == m.n_instruments - 1

    # units do not matter
    scaled = copy(df)
    scaled.x .*= 1e6
    ms = fit(DifferenceGMM(; steps=2), scaled; kw...)
    @test robust_test(ms, [1 1e6], [1.2]; method=:S).stat ≈ combined.stat rtol = 1e-5

    @test_throws ArgumentError robust_test(m, [1 0], [0.5]; method=:LM)
    @test_throws ArgumentError robust_test(m, [1 0; 1 0], [0.5, 0.6])

    # few individuals, many instruments: Wald rejects the truth far too often, these do not
    wald, S, KJ = 0, 0, 0
    for seed in 1:150
        rng = MersenneTwister(seed)
        d = DataFrame(; id=repeat(1:100; inner=7), t=repeat(1:7, 100), x=randn(rng, 700))
        d.y = zeros(700)
        for i in 1:100
            η, scale = randn(rng), exp(randn(rng))
            y = 2η
            for r in (7i - 6):(7i)
                y = 0.5y + η + 0.5 * d.x[r] + scale * randn(rng)
                d.y[r] = y
            end
        end
        fitted = fit(DifferenceGMM(; steps=2), d; kw...)
        wald += wald_test(fitted, [1 0; 0 1], [0.5, 0.5]).pvalue < 0.05
        S += robust_test(fitted, [1 0; 0 1], [0.5, 0.5]; method=:S).pvalue < 0.05
        KJ += robust_test(fitted, [1 0; 0 1], [0.5, 0.5]; method=:KJ).pvalue < 0.05
    end
    @test max(S, KJ) <= 15 < wald  # nominal 7.5
end

@testset "_sym_inv is accurate when eigenvalues nearly coincide" begin
    # instruments of different periods are orthogonal, the last column correlates with all of them
    rng = MersenneTwister(1)
    worst = maximum(1:2000) do _
        A = Matrix(1.0I, 12, 12)
        A[:, 12] .+= 0.03 .* randn(rng, 12)
        A .+= 2e-17 .* randn(rng, 12, 12)
        A = Matrix(Symmetric(A))
        values, vectors = DynamicPanelModels._eigen(A)
        max(
            norm(DynamicPanelModels._sym_inv(A) * A - I),
            norm(vectors * Diagonal(values) * vectors' - A),
        )
    end
    @test worst < 1e-12
    # a singular matrix still gets the generalized inverse
    A = [1.0 1.0 0.0; 1.0 1.0 0.0; 0.0 0.0 4.0]
    @test DynamicPanelModels._sym_inv(A) ≈ [0.25 0.25 0.0; 0.25 0.25 0.0; 0.0 0.0 0.25]
end

@testset "misuse that used to give plausible numbers" begin
    df = ar1_panel(0.5)
    df.fixed = Float64.(df.id)
    run(spec; formula="y ~ lag(y) + x", options...) =
        fit(spec, df; formula=formula, id_col=:id, time_col=:t, options...)
    two = DifferenceGMM(; steps=2)
    all_lags = run(two; exog=["x"])

    @testset "diff_hansen_test needs comparable, nested models" begin
        @test diff_hansen_test(run(two; exog=["x"], max_lag=2), all_lags).dof ==
            ninstruments(all_lags) - ninstruments(run(two; exog=["x"], max_lag=2))
        # a collapsed column is the sum of the period columns, so it is nested
        @test diff_hansen_test(run(two; exog=["x"], collapse=true), all_lags).dof > 0
        # lag 2 is in the smaller set only
        @test_throws ErrorException diff_hansen_test(
            run(two; exog=["x"], collapse=true, max_lag=2), run(two; exog=["x"], min_lag=3)
        )
        @test_throws ErrorException diff_hansen_test(
            run(two; formula="y ~ lag(y)", collapse=true), all_lags
        )
        sargan = run(DifferenceGMM(; robust=false); exog=["x"], max_lag=2)
        @test_throws ErrorException diff_hansen_test(sargan, all_lags)
        @test diff_hansen_test(sargan, run(DifferenceGMM(; robust=false); exog=["x"])).dof > 0
    end

    @testset "a regressor without instruments of its own warns" begin
        bare = r"No instruments of their own for x:"
        data(; options...) = get_diff_data(df, :id, :t, "y ~ lag(y) + x", two; options...)
        @test_logs (:warn, bare) data()
        for role in (:exog, :predetermined, :endogenous)
            @test_logs data(; role => ["x"])
        end
        @test_logs (:warn, r"for L\.x:") get_diff_data(
            df, :id, :t, "y ~ lag(y) + lag(x, 0:1)", two; exog=["x"]
        )
        @test_logs get_diff_data(df, :id, :t, "y ~ lag(y, 1:2)", two; time_effects=true)
    end

    nan_time = copy(df)
    nan_time.t = Float64.(df.t)
    nan_time.t[3] = NaN
    @test_throws ErrorException fit(
        two, nan_time; formula="y ~ lag(y) + x", id_col=:id, time_col=:t, exog=["x"]
    )

    collinear = try
        run(two; formula="y ~ lag(y) + x + fixed", exog=["x"])
    catch e
        sprint(showerror, e)
    end
    @test occursin("Remove fixed.", collinear)

    for test in (wald_test, robust_test),
        (R, r) in (([1.0 0.0 0.0], [0.5]), ([1.0 0.0], [0.5, 1.0]))

        @test_throws ErrorException test(all_lags, R, r)
    end
end

@testset "the J test is named after the statistic it reports" begin
    df = ar1_panel(0.5)
    name(spec) = sargan_test(fit(spec, df; formula="y ~ lag(y)", id_col=:id, time_col=:t)).test_name
    @test name(DifferenceGMM(; robust=false)) == "Sargan J-Test"
    @test name(DifferenceGMM()) == "Hansen J-Test"
    @test name(DifferenceGMM(; steps=2)) == "Hansen J-Test"
    @test name(SystemGMM(; robust=false)) == "Hansen J-Test"
end

@testset "Jarque-Bera after System GMM leaves out the level rows" begin
    m = fit(SystemGMM(), ar1_panel(0.5); formula="y ~ lag(y)", id_col=:id, time_col=:t)
    e = residuals(m)[[!r.is_level for r in m.metadata[:panel_info]]]
    moment(k) = sum((e .- sum(e) / length(e)) .^ k) / length(e)
    skew, excess = moment(3) / moment(2)^1.5, moment(4) / moment(2)^2 - 3
    @test jarque_bera_test(m).stat ≈ length(e) / 6 * (skew^2 + excess^2 / 4)
end

@testset "robust_confint agrees with a brute-force search over all directions" begin
    S_at(γ, basis) = (
        M=sum(γ[l] .* basis[l] for l in eachindex(γ));
        g=vec(sum(M; dims=2));
        dot(g, DynamicPanelModels._sym_inv(M * M') * g)
    )
    for (seed, rho) in ((1, 0.5), (2, 0.9))
        df = ar1_panel(rho)
        df.x = df.x .+ 0.3 .* df.y  # correlated with y, so the coefficient of x matters
        m = fit(
            DifferenceGMM(; steps=2),
            df;
            formula="y ~ lag(y) + x",
            id_col=:id,
            time_col=:t,
            exog=["x"],
            collapse=true,
        )
        grid = range(coef(m)[1] - 6stderror(m)[1], coef(m)[1] + 6stderror(m)[1]; length=13)
        set = robust_confint(m, "L.y"; method=:S, grid=grid)
        a, B = DynamicPanelModels._cluster_moments(m)
        critical = quantile(Chisq(m.n_instruments - 1), 0.95)
        for b in grid
            basis = DynamicPanelModels._cue_basis(a - b * B[1], B[2:2])
            brute = minimum(S_at([cos(φ), sin(φ)], basis) for φ in range(0, π; length=4000))
            @test any(lo <= b <= hi for (lo, hi) in set.intervals) == (brute <= critical)
        end
    end
end

@testset "no residual degrees of freedom: NaN variance and Wald test" begin
    # found by fuzzing: one differenced row for one coefficient
    d = DataFrame(; id=[1, 1, 1, 2, 2, 3, 3], t=[1, 2, 3, 2, 3, 1, 3])
    d.y = [-1.6988, -1.063, -0.6523, 0.0662, 0.1884, -1.6758, 0.091]
    m = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        fit(DifferenceGMM(; robust=false), d; formula="y ~ lag(y)", id_col=:id, time_col=:t)
    end
    @test nobs(m) == 1
    @test isnan(only(stderror(m)))
    @test isnan(wald_test(m, ones(1, 1), [0.0]).stat)
end

@testset "normality plots of System GMM leave out the level residuals" begin
    d = ar1_panel(0.5; N=200)
    m = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        fit(SystemGMM(), d; formula="y ~ lag(y)", id_col=:id, time_col=:t, collapse=true)
    end
    n_diff = count(r -> !r.is_level, m.metadata[:panel_info])
    @test n_diff < nobs(m)
    for pt in (:histogram, :qq)
        recipes = RecipesBase.apply_recipe(Dict{Symbol,Any}(), m, Val(pt))
        @test length(first(recipes).args[end]) == n_diff
    end
end

@testset "non-ASCII column names in formulas" begin
    d = ar1_panel(0.5; N=50)
    d.x = randn(MersenneTwister(1), nrow(d))
    e = DataFrame(; id=d.id, t=d.t, výnos=d.y, β1=d.x)
    f(data, formula, x) = fit(DifferenceGMM(), data; formula, id_col=:id, time_col=:t, exog=[x])
    a = f(d, "y ~ lag(y) + x", "x")
    b = f(e, "výnos ~ lag(výnos) + β1", "β1")
    @test coef(b) == coef(a)
    @test coefnames(b) == ["L.výnos", "β1"]
    @test coef(f(e, "výnos ~ lag(výnos) + abs(β1)", "abs(β1)")) ==
        coef(f(d, "y ~ lag(y) + abs(x)", "abs(x)"))
end

@testset "warning before a huge instrument matrix" begin
    @test_logs DynamicPanelModels._warn_many_instruments(5000)
    @test_logs (:warn, r"will be very slow") DynamicPanelModels._warn_many_instruments(5001)
end

@testset "exported names do not clash with those of other packages" begin
    # `using GLM` (which exports all of StatsModels) used to break `lag` and `formula`
    for name in (:StatsModels, :StatsAPI, :StatsBase, :Distributions, :DataFrames)
        other = getfield(DynamicPanelModels, name)
        for x in intersect(names(DynamicPanelModels), names(other))
            @test getfield(DynamicPanelModels, x) === getfield(other, x)
        end
    end
end

@testset "a repeated exog name and empty restrictions" begin
    d = ar1_panel(0.5)
    d.x = randn(MersenneTwister(1), nrow(d))
    f(exog) = fit(DifferenceGMM(), d; formula="y ~ lag(y) + x", id_col=:id, time_col=:t, exog)
    a, b = f(["x"]), f(["x", "x"])
    @test coef(a) == coef(b)
    # the repeated name used to switch the weak-instrument check off
    @test b.metadata[:first_stage_F] == a.metadata[:first_stage_F]
    for test in (wald_test, robust_test), n in (0, 1)
        @test_throws ArgumentError test(a, zeros(n, 2), zeros(n))
    end
end

@testset "time_instruments=:level" begin
    d = ar1_panel(0.5; N=50)
    f(M; kw...) = fit(M(), d; formula="y ~ lag(y)", id_col=:id, time_col=:t, kw...)
    m = f(SystemGMM; time_effects=true, time_instruments=:level)
    level = [r.is_level for r in m.metadata[:panel_info]]
    dummies = findall(startswith("t="), m.coef_names)
    n = length(dummies) + 1  # the dummies and the constant are the last instrument columns
    @test all(iszero, m.Z[.!level, (end - n + 1):end])
    both = f(SystemGMM; time_effects=true)
    @test !all(iszero, both.Z[.!level, (end - n + 1):end])
    @test coef(m) != coef(both)
    @test_throws ArgumentError f(SystemGMM; time_instruments=:level)
    @test_throws ArgumentError f(DifferenceGMM; time_effects=true, time_instruments=:level)
    @test_throws ArgumentError f(SystemGMM; time_effects=true, time_instruments=:diff)
end

@testset "diff_hansen_test: C is the drop of one objective, never negative" begin
    d = ar1_panel(0.5; N=60)
    f(M; kw...) = fit(M, d; formula="y ~ lag(y)", id_col=:id, time_col=:t, kw...)
    for M in (DifferenceGMM, SystemGMM), (steps, robust) in ((1, true), (2, true), (1, false))
        full, fewer = f(M(; steps, robust)), f(M(; steps, robust); max_lag=2)
        @test 0 < diff_hansen_test(fewer, full).stat <= full.j_stat
    end
    # 14 groups, 15 instruments: a covariance taken back from the inverted weight is rounding noise
    d = d[d.id .<= 14, :]
    one, two = map((1, 2)) do steps
        full = f(SystemGMM(; steps))
        @test full.n_instruments > full.n_groups
        diff_hansen_test(f(SystemGMM(; steps); max_lag=2), full).stat
    end
    @test one ≈ two rtol = 1e-6  # both report the same Hansen J
    @test one > 0
end

# On a balanced panel with every lag, the moments in orthogonal deviations are a nonsingular
# transformation of those in differences (Arellano and Bover, 1995), in System GMM too.
@testset "System GMM: :fod equals :fd on a balanced panel" begin
    d = ar1_panel(0.5; N=80)
    for steps in (1, 2), robust in (true, false)
        a, b = map((:fd, :fod)) do transform
            fit(
                SystemGMM(; steps, robust),
                d;
                formula="y ~ lag(y)",
                id_col=:id,
                time_col=:t,
                transform,
            )
        end
        @test ninstruments(a) == ninstruments(b)
        @test coef(b) ≈ coef(a) rtol = 1e-8
        # the classical one-step formula estimates σ² differently under the two transforms
        if steps == 2 || robust
            @test stderror(b) ≈ stderror(a) rtol = 1e-8
        else
            @test stderror(b) ≈ stderror(a) rtol = 0.05
        end
        @test sargan_test(b).stat ≈ sargan_test(a).stat rtol = 1e-7
    end
end

@testset "diff_hansen_test with a singular moment covariance" begin
    negative = 0
    for seed in 1:30
        rng = MersenneTwister(seed)
        id, t, y = repeat(1:12; inner=7), repeat(1:7, 12), Float64[]
        for _ in 1:12
            e = randn(rng)
            v = 2e + randn(rng)
            for _ in 1:7
                v = 0.5v + e + randn(rng)
                push!(y, v)
            end
        end
        d = DataFrame(; id, t, y)
        f(; kw...) = fit(SystemGMM(), d; formula="y ~ lag(y)", id_col=:id, time_col=:t, kw...)
        full, fewer = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            f(), f(; max_lag=2)
        end
        C = @test_logs (:warn, r"singular") diff_hansen_test(fewer, full)
        # never "C = 0, p = 1" in place of a negative value
        negative += isnan(C.stat) && isnan(C.pvalue)
        @test isnan(C.stat) || 0 <= C.stat
    end
    @test negative > 0
end
