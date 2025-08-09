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
    # bˢ :: AbstractBody
    xˢ :: AbstractArray
    ẋˢ :: AbstractArray
    function CoupledSimulation(args...; struc, QuasiNewton=true, mem=Array, relax=0.1, maxCol=10, Nint=100, kwargs...)
        # WaterLily simulation
        sim = Simulation(args...; mem, kwargs...)
        # storage arrays for iterations, mem is sorted
        uˢ, pˢ = zero(sim.flow.u), zero(sim.flow.p)
        # coupling variables
        force = zeros((ndims(sim.flow.p),Nint))
        # storage for coupling variables,ontheCPU
        Ns = size(struc.u[1]); Nn = size(sim.body.curve.pnts)
        dˢ, vˢ, aˢ = zeros(Ns) |> Array, zeros(Ns) |> Array, zeros(Ns) |> Array
        # pnts,bˢ = zeros(Nn) |> Array, deepcopy(sim.body)
        pnts,xˢ,ẋˢ = zeros(Nn) |> Array, zeros(Nn) |> Array, zeros(Nn) |> Array
        cpl = QuasiNewton ? IQNCoupling(pnts,force;relax,maxCol) : Relaxation(pnts,force;relax)
        # new(sim,struc,cpl,force,pnts,uˢ,pˢ,dˢ,vˢ,aˢ,bˢ)
        new(sim,struc,cpl,force,pnts,uˢ,pˢ,dˢ,vˢ,aˢ,xˢ,ẋˢ)
    end
end
# overload properties
import WaterLily: sim_step!
Base.getproperty(f::CoupledSimulation, s::Symbol) = s in propertynames(f) ? getfield(f, s) : getfield(f.sim, s)
Base.setproperty!(f::CoupledSimulation, s::Symbol, v::AbstractBody) = f.sim.body = v

"""
    sim_time(sim::CoupledSimulation,t_end)

Returns the time of a coupled simulation `sim` at the end of the simulation `t_end`.
"""
function sim_step!(sim::CoupledSimulation;remeasure=true,kwargs...)
    # save state
    store!(sim); iter=1
    # Newton-steps
    while true
        # update structure
        solve_step!(sim.struc,sim.forces,sim.flow.Δt[end]/sim.L)
        # update body
        sim.body = ParametricBodies.update!(sim.body,u⁰+L*sim.pnts,sim.flow.Δt[end])
        # update the flow
        sim_step!(sim;remeasure)
        # compute new coupling variable
        sim.forces .= force(sim.body,sim.flow); sim.pnts .= points(sim.struc)
        # check convergence and accelerate
        print("    iteration: ",iter)
        converged = update!(sim.cpl,sim.pnts,sim.forces;kwargs...)
        # revert!(xᵏ,sim.pnts,sim.forces,sim.cpl.subs)
        (converged || iter+1 > maxStep) && break
        # revert if not convergend
        revert!(sim); iter+=1
    end
end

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
    # sim.bˢ = deepcopy(sim.body)
    sim.xˢ .= sim.body.curve.pnts
    sim.ẋˢ .= sim.body.dotS.pnts
end

import ParametricBodies: NurbsCurve,NurbsLocator,ParametricBody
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
    # sim.body = sim.bˢ
    # sim.body.curve.pnts .= sim.xˢ
    # sim.body.dotS.pnts .= sim.ẋˢ
    body = sim.body # pointer to the body
    N = size(body.curve.pnts,2) # number of control points
    curve = NurbsCurve(SMatrix{ndims(sim.flow.p),N}(sim.xˢ),body.curve.knots,body.curve.wgts)
    dotS = NurbsCurve(SMatrix{ndims(sim.flow.p),N}(sim.ẋˢ),body.curve.knots,body.curve.wgts)
    sim.body = ParametricBody(curve,dotS,NurbsLocator(curve),body.map,body.scale,body.half_thk,body.boundary)
end
export CoupledSimulation,store!,revert!,sim_step!

end