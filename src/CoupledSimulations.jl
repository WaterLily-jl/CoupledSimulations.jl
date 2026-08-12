module CoupledSimulations
# This file is part of the WaterLily.jl package.

using WaterLily
using StaticArrays

using Reexport
@reexport using WaterLily

include("utils.jl")
export res,concatenate!,revert! #,forces!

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

import ParametricBodies: NurbsCurve,NurbsLocator,ParametricBody
body_pnts(body::ParametricBody) = body.curve.pnts
store_body(body::ParametricBody) = (copy(body.curve.pnts),copy(body.dotS.pnts))
function revert_body(body::ParametricBody, stored)
    pts,dpts = stored
    curve = NurbsCurve(pts,body.curve.knots,body.curve.wgts)
    dotS = NurbsCurve(dpts,body.curve.knots,body.curve.wgts)
    ParametricBody(curve,dotS,NurbsLocator(curve),body.map,body.scale,body.half_thk,body.boundary)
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
    function CoupledSimulation(args...; struc, QuasiNewton=true, mem=Array, relax=0.1f0, maxCol=10, Nint=100, kwargs...)
        # WaterLily simulation
        sim = Simulation(args...; mem, kwargs...)
        # storage arrays for iterations, mem is sorted
        uˢ, pˢ = zero(sim.flow.u), zero(sim.flow.p)
        T = eltype(sim.flow.p)
        # coupling variables
        force = zeros(T,(ndims(sim.flow.p),Nint))
        # storage for coupling variables,ontheCPU
        Ns = size(struc.u[1]); Nn = size(body_pnts(sim.body))
        dˢ, vˢ, aˢ = zeros(T,Ns) |> Array, zeros(T,Ns) |> Array, zeros(T,Ns) |> Array
        pnts = zeros(T,Nn) |> Array
        cpl = QuasiNewton ? IQNCoupling(pnts,force;relax,maxCol) : Relaxation(pnts,force;relax)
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
    revert!(sim::CoupledSimulation)

Reverts to the previous state of a coupled simulation for implicit coupling.
"""
function revert!(sim::CoupledSimulation)
    sim.flow.u .= sim.uˢ
    sim.flow.p .= sim.pˢ
    pop!(sim.flow.Δt)
    # pop the last two iter in the poisson solver
    pop!(sim.pois.n); pop!(sim.pois.n)
    sim.struc.u[1] .= sim.dˢ
    sim.struc.u[2] .= sim.vˢ
    sim.struc.u[3] .= sim.aˢ
    sim.body = revert_body(sim.body,sim.bˢ)
end
export CoupledSimulation,store!,revert!,sim_step!

end