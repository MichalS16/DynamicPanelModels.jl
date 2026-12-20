# test/test_replication.jl
#
# Replicates Arellano & Bond (1991), Table 4, columns (a1)/(a2) on the paper's
# own EmplUK data (bundled in test/data/, see the README there). Every number
# below is either the published value or the corresponding output of R's
# plm::pgmm / plm::vcovHC / plm::mtest on the same specification, so this
# anchors the whole pipeline to external references rather than to the
# package's own formulas.

using Test
using DynamicPanelModels
using DataFrames

function load_empluk()
    lines = readlines(joinpath(@__DIR__, "data", "EmplUK.csv"))
    header = String.(split(lines[1], ','))
    cols = Dict(name => Float64[] for name in header)
    for line in lines[2:end]
        for (name, val) in zip(header, split(line, ','))
            push!(cols[name], parse(Float64, val))
        end
    end
    return DataFrame(;
        firm=Int.(cols["firm"]),
        year=Int.(cols["year"]),
        n=log.(cols["emp"]),
        w=log.(cols["wage"]),
        k=log.(cols["capital"]),
        ys=log.(cols["output"]),
    )
end

@testset "Replication: Arellano-Bond (1991) Table 4 on EmplUK" begin
    df = load_empluk()
    @test nrow(df) == 1031

    # Employment equation (16): two lags of employment, current and lagged
    # wages, capital and output (capital/output with two lags), year dummies.
    f = "n ~ lag(n) + lag(n,2) + w + lag(w) + k + lag(k) + lag(k,2) + ys + lag(ys) + lag(ys,2)"
    ex = ["w", "L.w", "k", "L.k", "L2.k", "ys", "L.ys", "L2.ys"]
    fitab(spec) = fit(spec, df; formula=f, id_col=:firm, time_col=:year, exog=ex, time_effects=true)
    panel_ids(m) =
        ([r.id for r in m.metadata[:panel_info]], [r.time for r in m.metadata[:panel_info]])

    @testset "column (a1): one-step, robust SEs" begin
        m = fitab(DifferenceGMM(; robust=true, steps=1))
        @test ngroups(m) == 140
        @test nobs(m) == 611
        @test ninstruments(m) == 41
        @test isapprox(coef(m)[1], 0.6862; atol=1e-4)      # paper 0.686; plm 0.6862
        @test isapprox(stderror(m)[1], 0.1446; atol=1e-4)  # paper (0.145); plm 0.1446
        # Sargan assumes homoskedastic errors, so it goes with robust=false
        s = sargan_test(fitab(DifferenceGMM(; robust=false, steps=1)))
        @test s.dof == 25
        @test isapprox(s.stat, 65.82; atol=0.05)           # paper 65.8
        @test isapprox(sargan_test(m).stat, 31.38; atol=0.02)  # Hansen, as in column (a2)
        id, t = panel_ids(m)
        @test isapprox(ar_test(m, 1, id, t).stat, -3.600; atol=2e-3)  # plm mtest(1)
        @test isapprox(ar_test(m, 2, id, t).stat, -0.516; atol=2e-3)  # plm mtest(2)
    end

    @testset "column (a2): two-step, Windmeijer SEs" begin
        m = fitab(DifferenceGMM(; robust=true, steps=2))
        @test is_windmeijer(m)
        b = coef(m)
        @test isapprox(b[1], 0.6287; atol=1e-4)   # n(-1)  paper 0.629
        @test isapprox(b[2], -0.0652; atol=1e-4)  # n(-2)  paper -0.065
        @test isapprox(b[3], -0.5258; atol=1e-4)  # w      paper -0.526
        @test isapprox(b[5], 0.2784; atol=1e-4)   # k      paper 0.278
        @test isapprox(b[8], 0.5919; atol=1e-4)   # ys     paper 0.592
        @test isapprox(stderror(m)[1], 0.1934; atol=1e-4)  # plm vcovHC (Windmeijer)
        s = sargan_test(m)
        @test s.dof == 25
        @test isapprox(s.stat, 31.38; atol=0.02)           # paper 31.4
        id, t = panel_ids(m)
        @test isapprox(ar_test(m, 1, id, t).stat, -2.125; atol=2e-3)
        @test isapprox(ar_test(m, 2, id, t).stat, -0.352; atol=2e-3)
    end

    @testset "Anderson-Hsiao is exactly identified with two lags of n" begin
        m = fit(AndersonHsiao(), df; formula=f, id_col=:firm, time_col=:year, exog=ex)
        @test ninstruments(m) == length(coef(m))  # y_{t-2}, y_{t-3} + 8 exogenous
    end
end

# Stata output printed in Roodman (2009, "How to do xtabond2", Stata Journal 9(1), sections 3.3
# and 3.5): one-step, `robust small`. `small` scales variances by N/(N - 1) times a factor
# inferred from the output: (n - 1)/(n - k) in the system, n/(n - k + 1) in differences.
@testset "Stata's xtabond2 on EmplUK (Roodman, 2009)" begin
    df = load_empluk()
    function matches(m, factor, b, se, J, ar)
        slopes, small = eachindex(b), sqrt(140 / 139 * factor)
        @test coef(m)[slopes] ≈ b atol = 2e-6
        @test small .* stderror(m)[slopes] ≈ se atol = 5e-6
        @test sargan_test(m).stat ≈ J atol = 0.006
        @test [ar_test(m, 1).stat, ar_test(m, 2).stat] ≈ ar atol = 0.006
    end

    # Section 3.2: `ivregress 2sls`, L.n in differences instrumented with the level L2.n. It
    # divides the residual sum of squares by n, `fit` by n - k.
    m = fit(
        AndersonHsiao(),
        df;
        formula="n ~ lag(n,1:2) + lag(w,0:1) + lag(k,0:2) + lag(ys,0:2)",
        id_col=:firm,
        time_col=:year,
        exog=["lag(w,0:1)", "lag(k,0:2)", "lag(ys,0:2)"],
        time_effects=true,
        robust=false,
    )
    b = [2.307626, -0.2240271, -0.8103626, 1.422246, 0.2530975]
    append!(b, [-0.5524613, -0.2126364, 0.9905803, -1.937912, 0.4870838])
    se = [1.973193, 0.179043, 0.261805, 1.179492, 0.1447404]
    append!(se, [0.6154929, 0.2397909, 0.4630105, 1.438225, 0.5099415])
    @test coef(m)[1:10] ≈ b atol = 1e-5
    @test stderror(m)[1:10] .* sqrt((611 - 16) / 611) ≈ se atol = 1e-5

    # gmm(L.(n w k)) iv(L(0/2).ys yr*) nolevel
    f = "n ~ lag(n,1:2) + lag(w,0:1) + lag(k,0:2) + lag(ys,0:2)"
    kw = (id_col=:firm, time_col=:year, endogenous=["w", "k"], time_effects=true)
    dif(robust) = fit(DifferenceGMM(; robust), df; formula=f, exog=["lag(ys,0:2)"], kw...)
    b = [0.8179867, -0.1122756, -0.6816685, 0.6557083, 0.3525689, -0.1536626, -0.0304529]
    se = [0.0859761, 0.0502366, 0.1425813, 0.202368, 0.1217997, 0.0862928, 0.0321355]
    m = dif(true)
    @test (nobs(m), ngroups(m), ninstruments(m)) == (611, 140, 90)
    matches(m, 611 / 596, b, se, 73.72, [-5.39, -0.78])
    # xtabond2 divides the residual sum of squares by n, Arellano and Bond by n - k
    @test sargan_test(dif(false)).stat * 611 / (611 - 16) ≈ 120.62 atol = 0.006

    # gmmstyle(L.(n w k)) ivstyle(yr*, equation(level))
    m = fit(
        SystemGMM(),
        df;
        formula="n ~ lag(n) + lag(w,0:1) + lag(k,0:1)",
        time_instruments=:level,
        kw...,
    )
    level = [r.is_level for r in m.metadata[:panel_info]]
    @test (count(level), ngroups(m), ninstruments(m)) == (891, 140, 113)
    b = [0.9356053, -0.6309761, 0.4826203, 0.4839299, -0.4243928]
    se = [0.026569, 0.1192834, 0.1383132, 0.0544281, 0.059088]
    matches(m, 890 / 878, b, se, 110.70, [-5.46, -0.25])

    # "Difference-in-Hansen tests of exogeneity of instrument subsets" in the same output: the
    # columns `drop(Z)` of the instrument matrix are the tested subset
    function difference(M, f, drop; kw...)
        data = get_diff_data(df, :firm, :year, f, M; time_effects=true, kw...)
        solve(Z) = DynamicPanelModels._solve_gmm(
            data.y,
            data.X,
            DynamicPanelModels._drop_collinear_columns(Z),
            data,
            data.coef_names,
            1,
            true,
            true,
            M,
        )
        Z = build_instruments(M, data)
        level = [r.is_level for r in data.panel_info]
        fewer = Z[:, setdiff(axes(Z, 2), drop(Z, level, length(data.exog_idx)))]
        test = diff_hansen_test(solve(fewer), solve(Z))
        return test.dof, test.stat
    end
    iv(Z, _, n) = (size(Z, 2) - n + 1):size(Z, 2)
    gmm_level(Z, level, n) = [j for j in 1:(size(Z, 2) - n) if any(!iszero, Z[level, j])]
    en = ["w", "k"]
    all_exog = ["lag(w,0:1)", "lag(k,0:2)", "lag(ys,0:2)"]
    fs = "n ~ lag(n) + lag(w,0:1) + lag(k,0:1)"
    ivs(Z, level, n) = iv(Z, level, n)[1:(end - 1)]  # all but the constant
    sys = (endogenous=en, time_instruments=:level)
    for ((dof, C), (df_C, stat)) in (
        (14, 19.37) => difference(DifferenceGMM(), f, iv; exog=all_exog),
        (9, 16.72) => difference(DifferenceGMM(), f, iv; exog=["lag(ys,0:2)"], endogenous=en),
        (21, 26.37) => difference(SystemGMM(), fs, gmm_level; sys...),
        (7, 2.91) => difference(SystemGMM(), fs, ivs; sys...),
    )
        @test df_C == dof
        @test stat ≈ C atol = 0.006
    end
end

# Two-step System GMM with Windmeijer errors as printed by Stata's `xtdpd` in Kripfganz (2019,
# London Stata Conference): L(0/1).n w k yr1978-yr1984, dgmm(n, lag(2 4)) dgmm(w k, lag(1 3))
# liv(yr1978-yr1984) two vce(r). Its first-step weight ignores the covariance between the two
# equations (`xtabond2`'s h(2)) and it drops the 1984 dummy from the regressors, so the weight
# and the instruments are put together here; the estimator itself is the package's.
struct WeightH2 <: AbstractDynamicPanelModel end

function DynamicPanelModels.initial_weight_matrix(::WeightH2, Z, data)
    level = [r.is_level for r in data.panel_info]
    weight(rows) = DynamicPanelModels._h_weight_matrix(rows .* Z, data.panel_info)
    return DynamicPanelModels._sym_inv(weight(.!level) + weight(level))
end

@testset "two-step System GMM of Stata's xtdpd (Kripfganz, 2019)" begin
    df = load_empluk()
    dummies = ["yr$y" for y in 1978:1983]
    for y in 1978:1983
        df[!, "yr$y"] = Float64.(df.year .== y)
    end
    data = get_diff_data(
        df,
        :firm,
        :year,
        "n ~ lag(n) + w + k + " * join(dummies, " + "),
        SystemGMM();
        exog=dummies,
        predetermined=["w", "k"],
    )
    Z = build_instruments(SystemGMM(), data; max_lag=4)
    level = [r.is_level for r in data.panel_info]
    iv = (size(Z, 2) - length(data.exog_idx) + 1):size(Z, 2)
    gmm = [j for j in 1:(first(iv) - 1) if all(iszero, Z[level, j])]
    d1984 = [Float64(r.is_level && r.time == 1984) for r in data.panel_info]
    Z = hcat(Z[:, gmm], level .* Z[:, iv], d1984)
    m = DynamicPanelModels._solve_gmm(
        data.y, data.X, Z, data, data.coef_names, 2, true, true, WeightH2()
    )
    @test coef(m) ≈ [
        0.5362071,
        -0.7354218,
        0.4675843,
        -0.0304008,
        -0.0444556,
        -0.0650701,
        -0.0944965,
        -0.0389697,
        0.0037684,
        3.030333,
    ] atol = 1e-6
    @test stderror(m) ≈ [
        0.1327262,
        0.1342332,
        0.0979644,
        0.0149698,
        0.0191132,
        0.0199986,
        0.0204774,
        0.0192286,
        0.0225635,
        0.5184783,
    ] atol = 1e-6
end

# n on L.n, w and k with collapsed lags, as printed by `xtdpdgmm` in the same slides. The one-step
# output in forward orthogonal deviations is that of `xtabond2` too.
@testset "collapsed instruments and orthogonal deviations of Stata's xtdpdgmm" begin
    df = load_empluk()
    spec = (formula="n ~ lag(n) + w + k", id_col=:firm, time_col=:year, predetermined=["w", "k"])
    f(M; kw...) = fit(M, df; spec..., collapse=true, max_lag=4, kw...)

    m = f(DifferenceGMM(); transform=:fod)
    @test coef(m) ≈ [0.4432348, -1.92711, 0.0511631] atol = 2e-6
    @test stderror(m) ≈ [0.1368918, 0.3610225, 0.1908062] atol = 2e-6

    m = f(DifferenceGMM(; steps=2))
    @test coef(m) ≈ [0.5234179, -1.883857, -0.020718] atol = 2e-6
    @test stderror(m) ≈ [0.1316921, 0.3499077, 0.1603249] atol = 2e-6
    @test sargan_test(m).stat ≈ 4.9542 atol = 1e-4

    m = f(SystemGMM(; steps=2))
    @test coef(m) ≈ [0.5117523, -1.323125, 0.1931365, 4.698425] atol = 3e-6
    @test stderror(m) ≈ [0.1208484, 0.2383451, 0.0941343, 0.7943584] atol = 2e-6
    @test sargan_test(m).stat ≈ 16.1962 atol = 1e-4

    # "Sargan-Hansen (difference) test": columns 1-3 are L(2/4).n, 4-9 L(1/3).(w k), 10-12 the
    # differences that instrument the level equation, 13 the constant
    data = get_diff_data(
        df, :firm, :year, spec.formula, SystemGMM(); predetermined=spec.predetermined
    )
    for (tested, C) in
        ((1:3, 1.5296), (4:9, 12.1728), (10:10, 0.3558), (11:12, 4.1102), (10:12, 8.1042))
        Z = m.Z[:, setdiff(1:13, tested)]
        fewer = DynamicPanelModels._solve_gmm(
            data.y, data.X, Z, data, data.coef_names, 2, true, true, SystemGMM()
        )
        d = diff_hansen_test(fewer, m)
        @test d.dof == length(tested)
        @test d.stat ≈ C atol = 1e-4
    end
end

# System GMM in forward orthogonal deviations on the unbalanced EmplUK panel, as printed by
# `xtdpdgmm` in the same slides: L(0/3).n L(0/3).(w k ys), model(fod) collapse gmm(n, lag(1 .))
# gmm(w, lag(1 .)) gmm(k, lag(1 .)) gmm(ys, lag(1 .)) teffects two vce(r). The year dummies and
# the constant instrument the level equation only, which has no lagged differences as
# instruments. Its first-step weight is `h(3)` with each firm's own deviations, as here.
@testset "System GMM in orthogonal deviations of Stata's xtdpdgmm (Kripfganz, 2019)" begin
    df = load_empluk()
    data = get_diff_data(
        df,
        :firm,
        :year,
        "n ~ lag(n,1:3) + lag(w,0:3) + lag(k,0:3) + lag(ys,0:3)",
        SystemGMM();
        transform=:fod,
        endogenous=["w", "k", "ys"],
        time_effects=true,
        time_instruments=:level,
    )
    Z = build_instruments(SystemGMM(), data; collapse=true)
    level = [r.is_level for r in data.panel_info]
    iv = (size(Z, 2) - length(data.exog_idx) + 1):size(Z, 2)
    gmm = [j for j in 1:(first(iv) - 1) if all(iszero, Z[level, j])]
    Z = DynamicPanelModels._drop_collinear_columns(hcat(Z[:, gmm], Z[:, iv]))
    solve(Z) = DynamicPanelModels._solve_gmm(
        data.y, data.X, Z, data, data.coef_names, 2, true, true, SystemGMM()
    )
    m = solve(Z)
    @test (size(Z, 2), length(coef(m))) == (34, 21)
    @test sargan_test(m).stat ≈ 12.6823 atol = 1e-4
    # incremental tests: lags of n, w, k, ys (7 columns each), then the year dummies
    for (tested, C) in
        ((1:7, 3.7500), (8:14, 2.7926), (15:21, 3.4039), (22:28, 6.4561), (29:33, 3.0659))
        d = diff_hansen_test(solve(Z[:, setdiff(axes(Z, 2), tested)]), m)
        @test d.dof == length(tested)
        @test d.stat ≈ C atol = 2e-4
    end
end
