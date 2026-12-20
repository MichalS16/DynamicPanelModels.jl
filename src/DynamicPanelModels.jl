# src/DynamicPanelModels.jl

"""
    DynamicPanelModels

A Julia package for **linear dynamic panel data models** estimated via GMM:
Difference GMM (Arellano-Bond, 1991), System GMM (Blundell-Bond, 1998), and
Anderson-Hsiao (1981) IV.

Scope: this package covers *linear* dynamic panel models (a continuous
dependent variable with a lagged-dependent-variable regressor). Nonlinear
dynamic panel models (binary choice or count data with a lagged dependent
variable) are a distinct econometric problem and are out of scope.

See [`fit`](@ref), [`DifferenceGMM`](@ref), [`SystemGMM`](@ref), and
[`AndersonHsiao`](@ref) to get started.
"""
module DynamicPanelModels

# Dependencies
using Dates: Dates, Date, DateTime, Day, Month, dayofmonth, dayofweek, lastdayofmonth, month, year
using DataFrames
using LinearAlgebra
using SparseArrays
using StatsBase
using Statistics
using Distributions
using StatsAPI: StatsAPI, RegressionModel
using StatsModels:
    StatsModels, @formula, FormulaTerm, Term, FunctionTerm, ConstantTerm, InterceptTerm, lag
# Our own functions of these names would clash in user code that also loads GLM or Distributions.
@static isdefined(StatsModels, :formula) && import StatsModels: formula
@static isdefined(Distributions, :estimate) && import Distributions: estimate
using Tables
using Printf
using RecipesBase

# Include source files (pipeline order: types → data prep → instruments →
# estimation → diagnostics → interface → display)
include("types.jl")
include("transformations.jl")
include("instruments.jl")
include("estimation.jl")
include("diagnostics.jl")
include("interface.jl")
include("show.jl")
include("plot_recipes.jl")

## Exports
# StatsAPI interface
export coef, vcov, stderror, residuals, fitted, predict
export nobs, dof, dof_residual, confint, coeftable, coefnames, r2, formula

# Diagnostics and Tests
export sargan_test, ar_test, wald_test, goodness_of_fit
export check_proliferation,
    jarque_bera_test, diagnose, diff_hansen_test, robust_confint, robust_test

# Model types
export DifferenceGMM, SystemGMM, AndersonHsiao
export AbstractDynamicPanelModel, DynamicPanelResult, DynamicPanelTest

# Estimation and data handling
export fit, estimate
export ngroups, ninstruments, is_robust, is_windmeijer
export get_diff_data, parse_formula, build_instruments

# Formula DSL (re-exported from StatsModels)
export @formula, lag

# Run the usual calls once while the package is precompiled, so that the first estimate in a
# session does not wait for the compiler. Older Julia does not store the compiled code.
if VERSION >= v"1.9" && ccall(:jl_generating_output, Cint, ()) == 1
    Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        i, id, t = 1:180, repeat(1:30; inner=6), repeat(1:6, 30)
        df = DataFrame(; id=id, t=t, y=cumsum(sin.(i .^ 2)), x=cos.(i .^ 2))
        for M in (DifferenceGMM, SystemGMM), steps in 1:2
            m = fit(
                M(; steps=steps),
                df;
                formula="y ~ lag(y) + x",
                id_col=:id,
                time_col=:t,
                exog=["x"],
                collapse=true,
                time_effects=true,
            )
            show(devnull, MIME("text/plain"), m)
            sargan_test(m), ar_test(m, 1), confint(m)
            robust_confint(m, "L.y"; grid=0:0.5:1)
        end
    end
end

end
