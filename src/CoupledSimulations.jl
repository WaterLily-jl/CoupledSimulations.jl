module CoupledSimulations
# This file is part of the WaterLily.jl package.

using WaterLily
using StaticArrays

using Reexport
@reexport using WaterLily

include("utils.jl")
export res,isconverged,resnorm,window_floor!,concatenate!,revert! #,forces!

include("QRFactorization.jl")
export QRFactorization,apply_QR!

include("Preconditionner.jl")
export NoPreconditionner,ResidualSum,update_P!

abstract type AbstractCoupling end

include("Relaxation.jl")
export Relaxation,update!

include("QuasiNewton.jl")
export IQNCoupling,update!

"""
    update!(cp::AbstractCoupling,primary,secondary,kwargs...)

Updates the coupling variable `cp` using the implemented couping scheme.
"""
function update!(cp::AbstractCoupling,primary,secondary;kwargs...)
    xᵏ=zero(cp.x); concatenate!(xᵏ,primary,secondary,cp.subs)
    converged = update!(cp,xᵏ;kwargs...)
    revert!(xᵏ,primary,secondary,cp.subs)
    return converged
end

"""
    body_pnts(body::AbstractBody)

Interface points used to size the coupling variable. Falls back to an empty
array for bodies with no such notion; specialised for `ParametricBody` below.
"""
body_pnts(::AbstractBody) = zeros(0,0)

"""
    store_body(body::AbstractBody)
    revert_body(body::AbstractBody, stored)

Checkpoint/restore a body's state for implicit coupling sub-iterations. `AbstractBody`s
are immutable and replaced wholesale when they move, so the generic fallback just keeps
a reference; `ParametricBody` is specialised to copy its (mutable) NURBS control points,
which are updated in place by the structural solver.
"""
store_body(body::AbstractBody) = body
revert_body(::AbstractBody, stored) = stored

import ParametricBodies
import ParametricBodies: NurbsCurve,NurbsLocator,ParametricBody
body_pnts(body::ParametricBody) = body.curve.pnts
store_body(body::ParametricBody) = (copy(body.curve.pnts),copy(body.dotS.pnts))
function revert_body(body::ParametricBody, stored)
    pts,dpts = stored
    curve = NurbsCurve(pts,body.curve.knots,body.curve.wgts)
    dotS = NurbsCurve(dpts,body.curve.knots,body.curve.wgts)
    # rebuild the locator through ParametricBodies' own API rather than constructing one here:
    # a bare `NurbsLocator(curve)` drops whatever the locator had cached about the body (the
    # far-field thickness bound, on versions that carry one), which silently disables its
    # cheap rejection from the first reverted sub-iteration onwards
    locate = ParametricBodies.update!(body.locate,curve,zero(eltype(pts)))
    ParametricBody(curve,dotS,locate,body.map,body.scale,body.half_thk,body.boundary)
end

import WaterLilyMeshBodies
import WaterLilyMeshBodies: MeshBody
# `MeshBody.update!` mutates `.mesh`/`.velocity` in place, unlike `ParametricBody`'s
# wholesale-replaced NURBS control points, so the generic `AbstractBody` fallback
# (reference-only) never actually snapshots anything: `store_body` would alias the
# very arrays `update!` goes on to mutate. Copy them out explicitly instead.
store_body(body::MeshBody) = (copy(body.mesh),copy(body.velocity))
function revert_body(body::MeshBody, stored)
    mesh,velocity = stored
    body.velocity .= velocity
    WaterLilyMeshBodies.update!(body,mesh,0) # restores mesh and rebuilds the BVH
end

"""
    CoupledSimulation()

A struct to hold the coupled simulation of a fluid-structure interaction problem.
"""
mutable struct CoupledSimulation <: AbstractSimulation
    sim :: Simulation
    struc # :: AbstractFEOperator
    cpl :: AbstractCoupling
    # coupling variables
    forces :: AbstractArray
    pnts :: AbstractArray
    # storage for iterations
    uˢ :: AbstractArray
    pˢ :: AbstractArray
    dˢ :: AbstractArray
    vˢ :: AbstractArray
    aˢ :: AbstractArray
    bˢ # checkpointed body state; type depends on the `AbstractBody` subtype
    function CoupledSimulation(args...; struc, QuasiNewton=true, mem=Array, relax=0.1f0, maxCol=10,
                               Nint=100, Tc=eltype(struc.u[1]), kwargs...)
        # WaterLily simulation
        sim = Simulation(args...; mem, kwargs...)
        # storage arrays for iterations, mem is sorted
        uˢ, pˢ = zero(sim.flow.u), zero(sim.flow.p)
        # Interface and checkpoint data carry the STRUCTURE's precision, not the flow's. They
        # are written by the structural solver and round-tripped by `revert!` on every failed
        # sub-iteration, so sizing them from `eltype(flow.p)` truncated a Float64 solve to
        # Float32 each time round -- and an implicit loop cannot chase a tolerance below the
        # noise that introduces. Pass `Tc` to follow the flow's precision instead.
        force = zeros(Tc,(ndims(sim.flow.p),Nint))
        # storage for coupling variables, on the CPU
        Ns = size(struc.u[1]); Nn = size(body_pnts(sim.body))
        # A body with no interface points of its own (`body_pnts` -> 0x0: a `MeshBody`'s nodes
        # belong to the structural grid, not to the body) takes the same shape as the forces,
        # so `Nint` sizes both halves of the coupling vector and the caller is spared
        # rebuilding `cpl` by hand after construction.
        Nn == (0,0) && (Nn = (ndims(sim.flow.p),Nint))
        dˢ, vˢ, aˢ = zeros(Tc,Ns) |> Array, zeros(Tc,Ns) |> Array, zeros(Tc,Ns) |> Array
        pnts = zeros(Tc,Nn) |> Array
        # `relax::T` on both coupling constructors is a strict assertion, not a converting
        # default, so a Float32 `relax` against a Float64 interface is a TypeError. The
        # coupling's own eltype is the one that matters; coerce rather than make every
        # caller match it by hand.
        cpl = QuasiNewton ? IQNCoupling(pnts,force;relax=Tc(relax),maxCol) :
                            Relaxation(pnts,force;relax=Tc(relax))
        new(sim,struc,cpl,force,pnts,uˢ,pˢ,dˢ,vˢ,aˢ,nothing)
    end
end
# overload properties
import WaterLily: sim_step!
Base.getproperty(f::CoupledSimulation, s::Symbol) = s in propertynames(f) ? getfield(f, s) : getfield(f.sim, s)
Base.setproperty!(f::CoupledSimulation, s::Symbol, v) = s === :body ? (f.sim.body = v) : setfield!(f, s, v)

"""
    store!(sim::CoupledSimulation)

Checkpoints that state of a coupled simulation for implicit coupling.
"""
function store!(sim::CoupledSimulation)
    sim.uˢ .= sim.flow.u
    sim.pˢ .= sim.flow.p
    sim.dˢ .= sim.struc.u[1]
    sim.vˢ .= sim.struc.u[2]
    sim.aˢ .= sim.struc.u[3]
    sim.bˢ = store_body(sim.body)
end

"""
    pois_n(pois)

The solver-iteration history a Poisson type appends to on every solve. `Poisson` and
`MultiLevelPoisson` keep it in `n`; a solver that wraps another keeps it one level down --
`BiotSavartPoisson`'s `mom_project!` pushes to the multigrid it nests as `ml`, and has no `n`
of its own. `revert!` has to drop the entries a rejected sub-iteration added, wherever they
went, or the recorded iteration count grows by the whole coupling loop rather than by the one
step that was accepted.
"""
pois_n(pois) = hasproperty(pois,:n) ? pois.n : pois_n(pois.ml)

"""
    revert!(sim::CoupledSimulation)

Reverts to the previous state of a coupled simulation for implicit coupling.
"""
function revert!(sim::CoupledSimulation)
    sim.flow.u .= sim.uˢ
    sim.flow.p .= sim.pˢ
    pop!(sim.flow.Δt)
    # pop the two solves `mom_step!` logged, wherever this solver keeps its history
    n = pois_n(sim.pois); pop!(n); pop!(n)
    sim.struc.u[1] .= sim.dˢ
    sim.struc.u[2] .= sim.vˢ
    sim.struc.u[3] .= sim.aˢ
    sim.body = revert_body(sim.body,sim.bˢ)
end

"""
    reset_window!(cp::AbstractCoupling)

Drop the secant information a quasi-Newton scheme has accumulated, so the next `update!`
starts from plain relaxation. `IQNCoupling` keeps V/W as a rolling window over the last
`maxCol` (variable,residual) pairs whatever time step they came from -- preCICE's
`reused-time-windows` -- and zeroing the counter is enough to forget them: `apply_QR!`
clears `QR.dims` and rebuilds from the newest `k` columns only, so the stale ones are
never read. A no-op for schemes with no memory.
"""
reset_window!(::AbstractCoupling) = nothing
reset_window!(cp::IQNCoupling) = (cp.iter[:k] = 0; nothing)

"""
    new_window!(cp::AbstractCoupling)

Tell the scheme a new time window is starting, so the next `update!` records the residual it
begins from -- the scale the `rtol` measure of [`window_floor!`](@ref) is relative to. Called
by `sim_step!`, and deliberately not inferred from the scheme's converged path: a step that
hits the iteration cap never takes that path and would carry a stale scale into the next
window.
"""
new_window!(::AbstractCoupling) = nothing
new_window!(cp::Union{Relaxation,IQNCoupling}) = (cp.r₀[] = zero(eltype(cp.x)); nothing)

"""
    sim_step!(sim::CoupledSimulation, structure!, fluid!; atol, maxiter, reuse, verbose)

One implicitly-coupled time step. Each sub-iteration solves the structure under the current
interface force, moves the body and solves the flow, reads the interface force back, and
hands the (displacement,force) pair to `sim.cpl`; if that has not converged the whole state
-- flow, structure and body -- is reverted and the sub-iteration repeats. Returns the number
of sub-iterations used.

The two callbacks are the partition. Both take `(sim,δt)` and exchange data through
`sim.pnts` (the primary coupling variable, an interface displacement) and `sim.forces` (the
secondary, an interface force), which is also what the coupling scheme accelerates in place:

    structure!(sim,δt)   reads `sim.forces`, advances the structure, writes `sim.pnts`
    fluid!(sim,δt)       reads `sim.pnts`, moves the body, advances the flow,
                         writes `sim.forces`

Anything case-specific -- ramping the load in, holding the structure frozen through a
start-up transient, recording diagnostics -- belongs in the callbacks, which close over
whatever state they need.

`δt` is read inside the loop, and must be: `mom_step!` consumes `Δt[end]` and pushes the next
CFL estimate, which `revert!` pops straight back off. A value hoisted out of the loop is the
one about to be discarded, so every sub-iteration after the first would march the structure by
a different Δt than the flow, and the interface residual would be comparing two solvers
sitting at different times.

`reuse=false` calls [`reset_window!`](@ref) each step instead of letting the quasi-Newton
secant window roll across steps. The default keeps it, which is how IQN-ILS builds up the
added-mass Jacobian rather than rediscovering it from relaxation every step.

`atol` is a tolerance on the *relative* interface residual; when the coupling variable passes
through zero that test measures noise, and the loop sub-iterates against it. Two floors are
available for that: `ftol`, an absolute number in the units of the coupling variable, and
`rtol`, a factor on the residual each window starts from, which needs no such number. See
[`window_floor!`](@ref) and [`isconverged`](@ref).

Hitting `maxiter` warns rather than throws: one capped step is usually a transient, and the
caller can see it in the returned count.
"""
function sim_step!(sim::CoupledSimulation, structure!, fluid!; atol=1e-3, ftol=0, rtol=0,
                   maxiter=25, reuse=true, verbose=false)
    store!(sim); new_window!(sim.cpl)
    reuse || reset_window!(sim.cpl)
    for iter in 1:maxiter
        δt = Float64(sim.flow.Δt[end])      # read HERE, see the note above
        structure!(sim, δt)
        fluid!(sim, δt)
        # `update!` overwrites both arrays in place with the accelerated values; it is the
        # force half that the structure is then solved with on the next sub-iteration
        update!(sim.cpl, sim.pnts, sim.forces; atol, ftol, rtol, verbose) && return iter
        if iter == maxiter
            @warn "coupling hit the iteration cap" iter atol
            return iter
        end
        revert!(sim)
    end
end
export CoupledSimulation,store!,revert!,sim_step!,reset_window!,new_window!,pois_n

end
