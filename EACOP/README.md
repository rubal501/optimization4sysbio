# EACOP.jl


Implementation of *Evolutionary Algorithm for Complex-process Optimization*, compatible with SciMLBase.

## How to use

```julia
include("EACOP.jl")
using .EACOPOptimizer   # re-exports OptimizationFunction, OptimizationProblem, solve

rosenbrock(x, p) = (p[1] - x[1])^2 + p[2] * (x[2] - x[1]^2)^2
cons(res, x, p) = (res[1] = x[1]^2 + x[2]^2)

f = OptimizationFunction(rosenbrock; cons = cons)
# u0 = zeros(2) is always included in the initial population
prob = OptimizationProblem(f, zeros(2), [1.0, 100.0];
                                  lb = [-5.0, -5.0], ub = [5.0, 5.0],
                                  lcons = [-Inf], ucons = [1.0])

sol = solve(prob, EACOP(penalty = 1e5); maxiters = 300)

sol.u
```

Stopping criteria: `maxiters`, `maxfevals`, `maxtime` (seconds). A
`callback(state, loss)` returning `true` stops the run (`ReturnCode.Terminated`).
Pass `rng = Xoshiro(seed)` to `EACOP` for reproducible runs.

## TODO:
- Do some benchmarks?

## Reference:
Egea, J. A., Martí, R., & Banga, J. R. (2010). An evolutionary method for complex-process optimization. Computers & Operations Research, 37(2), 315-324.
