module CoupledSimulations
# This file is part of the WaterLily.jl package.

using WaterLily
using StaticArrays
using Logging, LoggingExtras

using Reexport
@reexport using WaterLily

include("utils.jl")
export res,isconverged,resnorm,window_floor!,concatenate!,revert!,wipe_interior_p! #,forces!

# custom log level for the coupling, next to WaterLily's `_psolver` (-123)
_coupling = Logging.LogLevel(-124)
macro cplog(exs...)
    quote
        @logmsg _coupling $(map(x -> esc(x), exs)...)
    end
end
"""
    coupling_logger(fname="CoupledSimulations")

Log the pressure solver to `fname.log`, as `WaterLily.logger` does, and the coupling to
`fname_coupling.log`, one line per sub-iteration: `t, Δt, iter, r₂, ‖r‖, floor, converged`.
Warnings and errors still reach the console.
"""
function coupling_logger(fname::String="CoupledSimulations")
    name = endswith(fname,".log") ? fname[1:end-4] : fname
    WaterLily.logger(name)
    delete!(ENV,"JULIA_DEBUG") # else the console child prints every debug message
    coupling = FormatLogger(name*"_coupling.log"; append=false) do io, args
        args.level == _coupling && print(io, args.message)
    end
    global_logger(TeeLogger(global_logger(), coupling, ConsoleLogger(stderr, Logging.Warn)))
    @cplog "t, Δt, iter, r₂, ‖r‖, floor, converged\n"
end
export coupling_logger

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

Interface points used to size the coupling variable.
Must be specialized in an extensions for each `AbstractBody` subtype.
"""
body_pnts(::AbstractBody) = zeros(0,0)

"""
    store_body(body::AbstractBody)
    revert_body(body::AbstractBody, stored)

Checkpoint/restore a body's state for implicit coupling sub-iterations. Most `AbstractBody`s
are immutable and replaced entirely when they are updated, so the generic fallback keeps a
reference.
Must be specialized in an extensions for each `AbstractBody` subtype.
"""
store_body(body::AbstractBody) = body
revert_body(::AbstractBody, stored) = stored
# a `SetBody` checkpoints its parts, so a mutable part (eg. a `MeshBody`) is copied, not aliased
store_body(body::WaterLily.SetBody) = (store_body(body.a), store_body(body.b))
revert_body(body::WaterLily.SetBody, stored) = WaterLily.SetBody(body.op, revert_body(body.a,stored[1]), revert_body(body.b,stored[2]))

"""
    store_flow(sim::AbstractSimulation)
    store_flow!(stored, sim::AbstractSimulation)
    revert_flow!(sim::AbstractSimulation, stored)

Checkpoint/restore the flow state a simulation carries beyond `flow.u` and `flow.p`, which
[`store!`](@ref) handles for every simulation. `store_flow` allocates the storage once, at
construction. The generic fallback has nothing to store; a two-phase simulation keeps its
volume fraction here, see the InterfaceAdvection extension.
"""
store_flow(::AbstractSimulation) = nothing
store_flow!(::Nothing, ::AbstractSimulation) = nothing
revert_flow!(::AbstractSimulation, ::Nothing) = nothing

"""
    CoupledSimulation(sim::AbstractSimulation; struc, QuasiNewton=true, relax=0.1, maxCol=10, Nint=100, Tc)
    CoupledSimulation((WaterLily.Simulation inputs)...; struc, mem=Array, kwargs...)

A struct to hold the coupled simulation of a fluid-structure interaction problem. The flow is
any `AbstractSimulation` with a `flow`, `pois` and `body`, eg. a `BiotSimulation` or a
`TwoPhaseSimulation`, and its own `sim_step!` advances it. The second form builds a plain
`WaterLily.Simulation` from the same inputs.
"""
mutable struct CoupledSimulation{S<:AbstractSimulation,St,C<:AbstractCoupling,Mc<:AbstractMatrix,
                                 Ac<:AbstractArray,U<:AbstractArray,P<:AbstractArray,F,Ck} <: AbstractSimulation
    sim :: S
    struc :: St # any object exposing `.u = (d, v, a)`
    cpl :: C
    # coupling variables, on the CPU
    forces :: Mc
    pnts :: Mc
    # storage for iterations
    uˢ :: U
    pˢ :: P
    fˢ :: F # extra flow state from `store_flow`, eg. a volume fraction
    cˢ :: Ck # checkpointed clock (time, step count and step sizes)
    nˢ :: Int # length of the Poisson history
    dˢ :: Ac
    vˢ :: Ac
    aˢ :: Ac
    bˢ # checkpointed body state; untyped, as `sim.body` is: a body may be replaced by another type
    function CoupledSimulation(sim::AbstractSimulation; struc, QuasiNewton=true, relax=0.1f0, maxCol=10,
                               Nint=100, Tc=eltype(struc.u[1]))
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
        # the coupling constructors convert `relax` to the interface's eltype themselves
        cpl = QuasiNewton ? IQNCoupling(pnts,force;relax,maxCol) :
                            Relaxation(pnts,force;relax)
        fˢ = store_flow(sim)
        new{typeof(sim),typeof(struc),typeof(cpl),typeof(pnts),typeof(dˢ),typeof(uˢ),typeof(pˢ),typeof(fˢ),typeof(sim.clock)}(
            sim,struc,cpl,force,pnts,uˢ,pˢ,fˢ,sim.clock,0,dˢ,vˢ,aˢ,nothing)
    end
end
CoupledSimulation(args...; struc, QuasiNewton=true, mem=Array, relax=0.1f0, maxCol=10, Nint=100,
                  Tc=eltype(struc.u[1]), kwargs...) =
    CoupledSimulation(Simulation(args...; mem, kwargs...); struc, QuasiNewton, relax, maxCol, Nint, Tc)
# overload properties, through the wrapped simulation's own, which may forward again
import WaterLily: sim_step!, measure!, sim_info
Base.getproperty(f::CoupledSimulation, s::Symbol) = s in fieldnames(typeof(f)) ? getfield(f, s) : getproperty(f.sim, s)
Base.setproperty!(f::CoupledSimulation, s::Symbol, v) = s in (:body,:clock) ? setproperty!(f.sim, s, v) : setfield!(f, s, v)
# a flow step is the wrapped simulation's, which need not be WaterLily's `mom_step!`
sim_step!(sim::CoupledSimulation; kwargs...) = sim_step!(sim.sim; kwargs...)
measure!(sim::CoupledSimulation, args...) = measure!(sim.sim, args...)
sim_info(sim::CoupledSimulation) = sim_info(sim.sim)

"""
    interface_forces!(sim::CoupledSimulation, args...; kwargs...)

Write the loa puts on the body intd the flowo `sim.forces`, dispatched on the body type. The
WaterLilyMeshBodies extension provides `interface_forces!(sim, sf::SurfaceForces, grid...)`
for a `MeshBody`.
"""
interface_forces!(sim::CoupledSimulation, args...; kwargs...) = interface_forces!(sim.body, sim, args...; kwargs...)
interface_forces!(body::AbstractBody, sim, args...; kwargs...) =
    throw(ArgumentError("no `interface_forces!` for a $(nameof(typeof(body))), write `sim.forces` in `fluid!` instead"))
export interface_forces!

"""
    store!(sim::CoupledSimulation)

Checkpoints that state of a coupled simulation for implicit coupling.
"""
function store!(sim::CoupledSimulation)
    sim.uˢ .= sim.flow.u
    sim.pˢ .= sim.flow.p
    store_flow!(sim.fˢ, sim.sim)
    sim.cˢ = sim.clock # immutable, so this is a snapshot
    sim.nˢ = length(pois_n(sim.pois))
    sim.dˢ .= sim.struc.u[1]
    sim.vˢ .= sim.struc.u[2]
    sim.aˢ .= sim.struc.u[3]
    sim.bˢ = store_body(sim.body)
end

# clear the Poisson solver's iteration history for a rejected sub-iteration
pois_n(pois) = hasproperty(pois,:n) ? pois.n : pois_n(pois.ml)

"""
    revert!(sim::CoupledSimulation)

Reverts to the previous state of a coupled simulation for implicit coupling.
"""
function revert!(sim::CoupledSimulation)
    sim.flow.u .= sim.uˢ
    sim.flow.p .= sim.pˢ
    revert_flow!(sim.sim, sim.fˢ)
    # restore the time and drop the solves the step logged, wherever this solver keeps its
    # history: not every flow step logs two (`MPFMomStep!` logs none)
    sim.clock = sim.cˢ
    resize!(pois_n(sim.pois), sim.nˢ)
    sim.struc.u[1] .= sim.dˢ
    sim.struc.u[2] .= sim.vˢ
    sim.struc.u[3] .= sim.aˢ
    sim.body = revert_body(sim.body,sim.bˢ)
end

"""
    reset_window!(cp::AbstractCoupling)

Drop the secant information a quasi-Newton scheme has accumulated, so the next `update!`
starts from plain relaxation. `IQNCoupling` keeps V/W as a rolling window over the last
`maxCol` (variable,residual) pairs whatever time step they came from and zeroing the counter
is enough to forget them: `apply_QR!` clears `QR.dims` and rebuilds from the newest `k`
columns only, so the stale ones are never read. A no-op for schemes with no memory.
"""
reset_window!(::AbstractCoupling) = nothing
reset_window!(cp::IQNCoupling) = (cp.iter[:k] = 0; nothing)

"""
    new_window!(cp::AbstractCoupling)

Tell the scheme a new time window is starting, so the next `update!` records the residual it
begins from -- the scale the `rtol` measure of [`window_floor!`](@ref) is relative to.
"""
new_window!(::AbstractCoupling) = nothing
new_window!(cp::Union{Relaxation,IQNCoupling}) = (cp.r₀[] = zero(eltype(cp.x)); nothing)

"""
    sim_step!(sim::CoupledSimulation, structure!, fluid!; atol, maxiter, reuse)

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

`reuse=false` calls [`reset_window!`](@ref) each step instead of letting the quasi-Newton
secant window roll across step. `atol` is a tolerance on the *relative* interface residual;
`ftol`, an absolute number in the units of the coupling variable, and `rtol`, a factor on the
residual each window starts from, which needs no such number
"""
function sim_step!(sim::CoupledSimulation, structure!, fluid!; atol=1e-3, ftol=0, rtol=0,
                   maxiter=25, reuse=true)
    store!(sim); new_window!(sim.cpl)
    reuse || reset_window!(sim.cpl)
    # the structure's precision or the flow's, whichever is wider: a Float32 flow hands a
    # Float64 structure a Float64 δt, and a `Dual` flow (ForwardDiff) keeps its partials
    Tδt = promote_type(eltype(sim.pnts), typeof(sim.clock.Δt))
    for iter in 1:maxiter
        δt = Tδt(sim.clock.Δt)              # read HERE, see the note above
        structure!(sim, δt)
        fluid!(sim, δt)
        @cplog "$(sim_time(sim)), $δt, $iter"
        # `update!` overwrites both arrays in place with the accelerated values; it is the
        # force half that the structure is then solved with on the next sub-iteration
        update!(sim.cpl, sim.pnts, sim.forces; atol, ftol, rtol) && return iter
        if iter == maxiter
            @warn "coupling hit the iteration cap" iter atol
            return iter
        end
        revert!(sim)
    end
end
export CoupledSimulation,store!,revert!,store_flow,store_flow!,revert_flow!,sim_step!,reset_window!,new_window!,pois_n

end
