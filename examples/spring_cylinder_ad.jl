using CoupledSimulations, ForwardDiff, StaticArrays

# ForwardDiff through an implicitly coupled FSI step: a cylinder on a spring in heave, released
# from an offset into a cross flow,
#     m ÿ + k y = F_y        (Newmark, average acceleration),
# and the derivative of its displacement after `nsteps` with respect to the stiffness `k`.
# The flow, the structure, the interface and the coupling all take their eltype from `k`, so a
# `Dual` carries ∂/∂k through every sub-iteration, every `revert!` and the IQN least squares.
function spring_cylinder(k; D=8, Re=100, m_ratio=2, y0=0.1, nsteps=10, QuasiNewton=true, atol=1e-8,
                         ptol=1e-9)
    T = typeof(k)
    R = D/2; m = T(m_ratio*π*R^2)
    struc = (u=(T[y0*D], T[0], T[0]),)
    # a rigid map carries the position and the velocity `measure!` hands the flow
    body = AutoBody((x,t)->√sum(abs2,x)-R, RigidMap(SA{T}[2D, 2D+y0*D]))
    sim = CoupledSimulation((6D,4D),(1,0),D; body, struc, Nint=1,
                            ν=D/Re, T, QuasiNewton, relax=0.5)
    function structure!(sim,δt)
        d,v,a = sim.struc.u; F = sim.forces[2,1]
        β = δt^2/4
        a⁰ = a[1]; d¹ = (d[1] + δt*v[1] + β*(a⁰ + F/m))/(1 + k*β/m)
        a¹ = (F - k*d¹)/m
        v[1] += δt/2*(a⁰+a¹); a[1] = a¹; d[1] = d¹
        sim.pnts[2,1] = d¹
    end
    function fluid!(sim,δt)
        # the step-average velocity, not the structural vⁿ⁺¹: the latter diverged the valve
        yⁿ, yⁿ⁺¹ = sim.dˢ[1], sim.pnts[2,1]
        sim.body = setmap(sim.body; x₀=SA[2D, 2D+yⁿ⁺¹], V=SA[zero(yⁿ⁺¹), (yⁿ⁺¹-yⁿ)/δt])
        measure!(sim) # at sum(Δt) = tⁿ+δt, the end of the step
        mom_step!(sim.flow, sim.pois; poisson_kwargs=(tol=ptol, itmx=200))
        sim.forces[:,1] .= -WaterLily.total_force(sim) # `total_force` is the force on the fluid
    end
    iters = [sim_step!(sim, structure!, fluid!; atol) for _ in 1:nsteps]
    return sim.struc.u[1][1], iters
end

y(k) = first(spring_cylinder(k))
k₀, h = 2.0, 1e-4
dy_ad = ForwardDiff.derivative(y, k₀)
dy_fd = (y(k₀+h)-y(k₀-h))/2h
println("∂y/∂k  AD: $dy_ad  FD: $dy_fd  rel. diff: $(abs(dy_ad-dy_fd)/abs(dy_fd))")
