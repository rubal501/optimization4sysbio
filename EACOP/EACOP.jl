"""
    EACOP.jl

Simple implementation of the *Evolutionary Algorithm for Complex-process Optimization*
(Egea, Martí & Banga, 2009), compatible with the `SciMLBase` optimization interface.

Implemented components from the article:
  * Initial population via Latin Hypercube Sampling (half by quality, half random).
  * Combination via wide and biased hyper-rectangles (Eqs. 9–14).
  * (1+1) selection/update: an offspring only enters the population by replacing its own parent.
  * *Go-beyond* strategy (Algorithm 1).
  * Local optima escape mechanism using the `nstuck` counter and `nchange` parameter.
  * Constraints handled via the static penalty term from Eq. 17 
    (L-∞ norm of constraint violations).

Additionally, `prob.sense` is respected: when `MaxSense` is specified, `-C(x)` is minimized internally.

Does not include the local search phase, as discussed in Section 1 of the article.
"""
module EACOPOptimizer

using Reexport
@reexport import SciMLBase
@reexport using SciMLBase: OptimizationFunction, OptimizationProblem, solve,
                           MaxSense, MinSense
using QuasiMonteCarlo
using Random

export EACOP

# `Infeasible` does not exist in older versions of SciMLBase
const INFEASIBLE = isdefined(SciMLBase.ReturnCode, :Infeasible) ?
                   SciMLBase.ReturnCode.Infeasible : SciMLBase.ReturnCode.Failure

"""
    EACOPCache(prob)

Minimal cache that satisfies the `SciMLBase.AbstractOptimizationCache` interface.
`build_solution` only accepts a cache as its first argument (not an 
`OptimizationProblem`), and accesses `cache.p` and `cache.f` for symbolic 
indexing and observables. The original problem is also stored for convenience.
"""
struct EACOPCache{F, P, PR} <: SciMLBase.AbstractOptimizationCache
    f::F
    p::P
    prob::PR
end

EACOPCache(prob) = EACOPCache(prob.f, prob.p, prob)

# ---------------------------------------------------------------------------
# 1. Algorithm Definition and Hyperparameters
# ---------------------------------------------------------------------------

"""
    EACOP(; pop_multiplier = 10, nchange = 22, penalty = 1e6, rng = Random.default_rng())

Evolutionary Algorithm for Complex-process Optimization solver.

## Keyword Arguments
- `pop_multiplier`: Approximate number of new solutions generated per iteration, 
  per decision variable (`10 * nvar` in the article). Also determines the size 
  of the initial diverse sample set `m`.
- `nchange`: Number of consecutive iterations without improvement after which a 
  population member is considered trapped and is replaced by a random solution 
  (value of 22 determined experimentally in Section 3.1).
- `penalty`: Parameter `w` from Eq. 17, kept constant throughout the optimization. 
  Only used if the problem has constraints (`lcons`/`ucons`). Must be large 
  enough to dominate the scale of the objective function.
- `rng`: Random number generator instance.
"""
struct EACOP{R} <: SciMLBase.AbstractOptimizationAlgorithm
    pop_multiplier::Int
    nchange::Int
    penalty::Float64
    rng::R
end

EACOP(; pop_multiplier = 10, nchange = 22, penalty = 1e6, rng = Random.default_rng()) = EACOP(pop_multiplier, nchange, penalty, rng)

# ---------------------------------------------------------------------------
# 2. Utility Functions
# ---------------------------------------------------------------------------

"""
    population_size(nvar, mult)

Tamaño de población `b`: el primer número par que cumple `b² - b ≥ mult·nvar`
(Tabla 1 del artículo). El sesgo β (denominador `b - 2`) solo exige `b ≥ 3`;
se impone un mínimo de 6 para que la población no sea trivialmente pequeña.
"""
function population_size(nvar::Integer, mult::Integer)
    target = mult * nvar
    b = 6
    while b^2 - b < target
        b += 2
    end
    return b
end

"""
    combine!(xnew, pop, i, j, b, lb, ub, rng)

Generate an offspring solution within the hyper-rectangle constructed *around* 
member `i` and biased by the relative quality of `i` compared to `j` 
(Equations 9–14). The population matrix `pop` must be sorted by quality.
"""
function combine!(xnew, pop, i::Int, j::Int, b::Int, lb, ub, rng)
    α = i < j ? 1.0 : -1.0            # Eq. 12
    β = (abs(j - i) - 1) / (b - 2)    # Eq. 13
    @inbounds for k in eachindex(xnew)
        d  = (pop[k, j] - pop[k, i]) / 2          # Eq. 11
        c1 = pop[k, i] - d * (1 + α * β)          # Eq. 9
        c2 = pop[k, i] + d * (1 - α * β)          # Eq. 10
        r  = rand(rng)                            # Eq. 14
        xnew[k] = clamp(c1 + (c2 - c1) * r, lb[k], ub[k])
    end
    return xnew
end

"""
    go_beyond(f, xpr, fpr, xch, fch, lb, ub, rng, exhausted)

Algoritmo 1: mientras el hijo siga superando a su padre, se crea una nueva
solución "más allá" en la dirección padre → hijo. Tras dos mejoras consecutivas
se duplica el área de generación (Λ ← Λ/2). La cadena se corta si
`exhausted()` indica que se ha agotado el presupuesto.

Returns `(x, f)` of the best solution found along the trajectory.
"""
function go_beyond(f, xpr, fpr, xch, fch, lb, ub, rng, exhausted)
    improvement = 1
    Λ = 1.0
    xnew = similar(xch)
    while fch < fpr
        # Sin presupuesto: el hijo actual ya mejora al padre, se devuelve él.
        exhausted() && return xch, fch
        # Rectángulo definido por [xch - (xpr - xch)/Λ , xch]
        @inbounds for k in eachindex(xnew)
            lo = xch[k] - (xpr[k] - xch[k]) / Λ
            hi = xch[k]
            lo, hi = minmax(lo, hi)
            xnew[k] = clamp(lo + (hi - lo) * rand(rng), lb[k], ub[k])
        end
        fnew = f(xnew)

        xpr, fpr = xch, fch  # Offspring becomes the new parent
        xch, fch = copy(xnew), fnew  # New solution becomes the new offspring

        improvement += 1
        if improvement == 2
            Λ /= 2           # Double the search area
            improvement = 0
        end
    end
    # Upon exiting the loop, `xpr` holds the last solution that successfully improved.
    return xpr, fpr
end

# ---------------------------------------------------------------------------
# 3. SciMLBase.solve Overload
# ---------------------------------------------------------------------------

# `OptimizationState` vive en SciMLBase solo en algunas versiones (en otras está
# en OptimizationBase); si no existe se pasa una NamedTuple con los mismos campos.
function callback_state(iter, u, objective, original)
    if isdefined(SciMLBase, :OptimizationState)
        return SciMLBase.OptimizationState(; iter = iter, u = u,
                                           objective = objective,
                                           original = original)
    end
    return (; iter = iter, u = u, objective = objective, original = original)
end

"""
    solve(prob::OptimizationProblem, alg::EACOP; maxiters = 1000,
          maxfevals = typemax(Int), maxtime = Inf, callback = nothing)

- `maxiters`, `maxfevals`, `maxtime` (segundos): criterios de parada; la
  optimización termina con el primero que se alcance. `nothing` equivale al
  valor por defecto. `maxfevals` se respeta exactamente salvo que sea menor que
  el tamaño de población `b`: la población inicial necesita al menos `b`
  evaluaciones.
- `callback(state, loss)`: se llama al final de cada iteración con la mejor
  solución hasta el momento (`state.u`, `state.iter`, `state.objective`). `loss`
  es el objetivo penalizado en el sentido original del problema (coincide con
  el objetivo si la solución es factible). Si devuelve `true`, se detiene la
  optimización con `ReturnCode.Terminated`.
- `prob.u0` se incluye siempre en la población inicial.

`abstol` y `reltol` no tienen sentido para EACOP (no hay criterio de
convergencia) y se ignoran con un aviso.
"""
function SciMLBase.solve(prob::SciMLBase.OptimizationProblem, alg::EACOP;
                         maxiters = 1000, maxfevals = typemax(Int),
                         maxtime = Inf, callback = nothing,
                         abstol = nothing, reltol = nothing, kwargs...)

    # Optimization.jl y otros envoltorios pueden pasar `nothing` en opciones no fijadas
    maxiters  = something(maxiters, 1000)
    maxfevals = something(maxfevals, typemax(Int))
    maxtime   = something(maxtime, Inf)
    (abstol !== nothing || reltol !== nothing) &&
        @warn "EACOP no usa `abstol`/`reltol`; se ignoran."

    lb, ub = prob.lb, prob.ub
    (lb === nothing || ub === nothing) &&
        throw(ArgumentError("EACOP requires finite bounds `lb` and `ub`."))

    t0 = time()

    nvar = length(lb)
    rng  = alg.rng
    lb   = collect(float.(lb))
    ub   = collect(float.(ub))
    T    = promote_type(eltype(lb), eltype(ub))
    lb, ub = convert(Vector{T}, lb), convert(Vector{T}, ub)

    # --- Sentido de la optimización ------------------------------------------
    # EACOP minimiza siempre; con MaxSense se minimiza internamente -C(x).
    sgn = (prob.sense === SciMLBase.MaxSense) ? -1 : 1

    # --- Constraints: Static Penalty (Eq. 17) --------------------------------
    has_cons = hasproperty(prob.f, :cons) && (prob.f.cons !== nothing) &&
               (prob.lcons !== nothing) && (prob.ucons !== nothing)
    ncons    = has_cons ? length(prob.lcons) : 0
    cons_iip = SciMLBase.isinplace(prob)
    cons_buf = zeros(T, ncons)
    lcons    = has_cons ? collect(float.(prob.lcons)) : T[]
    ucons    = has_cons ? collect(float.(prob.ucons)) : T[]

    # L-∞ norm of constraint violations (0.0 if the point is feasible)
    function violation(x)
        has_cons || return zero(T)
        c = if cons_iip
            prob.f.cons(cons_buf, x, prob.p)
            cons_buf
        else
            prob.f.cons(x, prob.p)
        end
        v = zero(T)
        @inbounds for i in 1:ncons
            # Las igualdades se expresan como lcons[i] == ucons[i]
            vi = max(lcons[i] - c[i], c[i] - ucons[i], zero(T))
            v  = max(v, vi)
        end
        return v
    end

    # Objetivo original, sin transformar (para reportar el resultado).
    # Se pasa siempre un `Vector` (no una vista) por si el usuario anota el tipo.
    obj(x) = prob.f(x isa Vector ? x : collect(x), prob.p)

    # Presupuesto: evaluaciones, tiempo y parada pedida por el callback
    fevals = Ref(0)
    halted = Ref(false)
    out_of_fevals() = fevals[] ≥ maxfevals
    out_of_time()   = time() - t0 ≥ maxtime
    exhausted()     = halted[] || out_of_fevals() || out_of_time()

    # Objetivo interno: F(x) = ±C(x) + w · max{viol}   con contador de evaluaciones
    function f(x)
        fevals[] += 1
        return sgn * obj(x) + alg.penalty * violation(x)
    end

    # --- A. Initial Population -----------------------------------------------
    b = population_size(nvar, alg.pop_multiplier)
    m = max(alg.pop_multiplier * nvar, b)

    S = Matrix{T}(QuasiMonteCarlo.sample(m, lb, ub,
                                         LatinHypercubeSample(rng = rng)))  # nvar × m
    # El punto inicial del usuario se añade como un candidato más
    has_u0 = prob.u0 !== nothing && length(prob.u0) == nvar
    if has_u0
        S = hcat(S, clamp.(convert(Vector{T}, vec(collect(prob.u0))), lb, ub))
        m += 1
    end
    # Si el presupuesto no alcanza ni para la población inicial, se evalúan
    # solo los primeros candidatos (u0 incluido).
    m_eval = min(m, max(maxfevals, b))
    cand   = has_u0 ? vcat(m, 1:m_eval-1) : collect(1:m_eval)
    fS     = [f(view(S, :, k)) for k in cand]

    order = cand[sortperm(fS)]
    fSall = Dict(zip(cand, fS))
    half  = b ÷ 2
    best_idx = order[1:half]                                       # Half selected by quality
    rest     = order[half+1:end]
    rand_idx = rest[randperm(rng, length(rest))[1:half]]       # Half selected randomly
    sel      = vcat(best_idx, rand_idx)
    # Garantizar que u0 forma parte de la población
    has_u0 && !(m in sel) && (sel[end] = m)

    pop  = S[:, sel]
    fpop = [fSall[k] for k in sel]
    nstuck = zeros(Int, b)

    # Global best solution
    kbest  = argmin(fpop)
    best_x = pop[:, kbest]
    best_f = fpop[kbest]

    # Buffers reutilizables
    xnew  = zeros(T, nvar)
    child = zeros(T, nvar)

    iter = 0
    # Sin criterio de convergencia: agotar el presupuesto es la terminación
    # normal. Se cambia a INFEASIBLE al final si la solución viola restricciones.
    retcode = SciMLBase.ReturnCode.Success

    while iter < maxiters && !exhausted()
        iter += 1

        # Sort population by quality (required for Eqs. 12–13)
        p = sortperm(fpop)
        pop, fpop, nstuck = pop[:, p], fpop[p], nstuck[p]

        newpop  = copy(pop)
        newfpop = copy(fpop)
        labeled = falses(b)
        nprocessed = 0

        for i in 1:b
            exhausted() && break
            # --- B. Combinación: b-1 hijos alrededor del miembro i -----------
            fchild = Inf
            for j in 1:b
                j == i && continue
                exhausted() && break
                combine!(xnew, pop, i, j, b, lb, ub, rng)
                fx = f(xnew)
                if fx < fchild
                    fchild = fx
                    copyto!(child, xnew)
                end
            end

            # --- C. (1+1) Update + Go-Beyond ---------------------------------
            if fchild < fpop[i]
                xg, fg = go_beyond(f, view(pop, :, i), fpop[i],
                                   copy(child), fchild, lb, ub, rng, exhausted)
                newpop[:, i] = xg
                newfpop[i]   = fg
                labeled[i]   = true
            end
            nprocessed = i
        end

        pop, fpop = newpop, newfpop

        # --- D. Escape de óptimos locales -----------------------------------
        # Solo cuentan los miembros procesados en esta iteración: si el
        # presupuesto se agotó a mitad, el resto no ha tenido oportunidad.
        for i in 1:nprocessed
            if labeled[i]
                nstuck[i] = 0
            else
                nstuck[i] += 1
                if nstuck[i] > alg.nchange && !exhausted()
                    @inbounds for k in 1:nvar
                        pop[k, i] = lb[k] + (ub[k] - lb[k]) * rand(rng)
                    end
                    fpop[i]   = f(view(pop, :, i))
                    nstuck[i] = 0
                end
            end
        end

        # Update global best
        kbest = argmin(fpop)
        if fpop[kbest] < best_f
            best_f = fpop[kbest]
            copyto!(best_x, view(pop, :, kbest))
        end

        # Callback al estilo de Optimization.jl: devolver `true` detiene
        if callback !== nothing
            state = callback_state(iter, copy(best_x), sgn * best_f, nothing)
            if callback(state, sgn * best_f) === true
                halted[] = true
                retcode  = SciMLBase.ReturnCode.Terminated
            end
        end
    end

    # --- E. Package Result ---------------------------------------------------
    # Report the *original* objective value (without sign inversion or penalty);
    # `best_f` represents the internal minimized value.
    best_obj  = obj(best_x)
    best_viol = violation(best_x)

    if has_cons && best_viol > 0
        retcode = INFEASIBLE
    end

    stats = SciMLBase.OptimizationStats(; iterations = iter,
                                          fevals = fevals[],
                                          time = time() - t0)

    return SciMLBase.build_solution(EACOPCache(prob), alg, best_x, best_obj;
                                    retcode = retcode,
                                    stats = stats,
                                    original = (; popsize = b,
                                                penalized_objective = best_f,
                                                max_violation = best_viol))
end

end # module
