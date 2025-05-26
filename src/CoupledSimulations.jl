module CoupledSimulations
# This file is part of the WaterLily.jl package.

using WaterLily
using StaticArrays

using Reexport
@reexport using WaterLily

include("utils.jl")
export res, concatenate!,revert! #,forces!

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
    bˢ :: AbstractBody
    function CoupledSimulation(args...; struc, QuasiNewton=true, mem=Array, relax=0.1, maxCol=10, Nint=100, kwargs...)
        # WaterLily simulation
        sim = Simulation(args...; mem, kwargs...)
        # storage arrays for iterations, mem is sorted
        uˢ, pˢ = zero(sim.flow.u), zero(sim.flow.p)
        # coupling variables
        forces = zeros((3,Nint))
        # storage for coupling variables,ontheCPU
        Ns = size(struc.u[1]); Nn = size(sim.body.curve.pnts)
        dˢ, vˢ, aˢ = zeros(Ns) |> Array, zeros(Ns) |> Array, zeros(Ns) |> Array
        pnts,bˢ = zeros(Nn) |> Array, deepcopy(sim.body)
        cpl = QuasiNewton ? IQNCoupling(pnts,forces;relax,maxCol) : Relaxation(pnts,forces;relax)
        new(sim,struc,cpl,forces,pnts,uˢ,pˢ,dˢ,vˢ,aˢ,bˢ)
    end
end
# overload properties
import WaterLily: sim_step!
Base.getproperty(f::CoupledSimulation, s::Symbol) = s in propertynames(f) ? getfield(f, s) : getfield(f.sim, s)
Base.setproperty!(f::CoupledSimulation, s::Symbol, v::AbstractBody) = f.sim.body = v

"""
    sim_time(sim::CoupledSimulation,t_end)

    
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
    sim.bˢ = deepcopy(sim.body)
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
    sim.body = sim.bˢ
end
export CoupledSimulation,store!,revert!,sim_step!

end