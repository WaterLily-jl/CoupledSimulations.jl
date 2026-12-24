using Test
using LinearAlgebra
using StaticArrays
using CoupledSimulations
using CoupledSimulations: update! # CUDA.jl 6.5 exports an update! too
using ParametricBodies: BSplineCurve,NurbsCurve,DynamicNurbsBody
import WaterLilyMeshBodies
using WaterLilyMeshBodies: MeshBody
import ImplicitBVH
using CUDA
using ForwardDiff

# CuArray is only exercised if a functional GPU is available; CI without a GPU just runs Array
const ARRAYS = CUDA.functional() ? (Array,CUDA.CuArray) : (Array,)

@testset "utils.jl" begin
    @test res([3.0,4.0],[3.0,4.0]) ≈ 0.0
    @test res([3.0,4.0],[4.0,4.0]) ≈ 0.2

    # `isconverged` with no floor must be exactly the relative test it replaces
    for _ in 1:20
        a,b,atol = rand(6),rand(6),rand()
        @test isconverged(a,b,atol) == (res(a,b) < atol)
    end
    # ... and the floor must only ever make convergence easier
    @test isconverged([1.0,2.0],[1.0,2.0],0.0,1e-12)      # Δ=0 passes any floor
    @test !isconverged([1.0,2.0],[1.5,2.0],1e-3,0.0)

    # the near-zero case the floor exists for: an absolutely tiny step off an almost-zero
    # state is a huge RELATIVE one, so the pure test refuses to converge on noise
    x0, x1 = fill(1e-8,4), fill(2e-8,4)
    @test res(x0,x1) > 0.5                    # 100% relative change
    @test !isconverged(x0,x1,1e-3,0.0)
    @test  isconverged(x0,x1,1e-3,1e-6)       # ... but 1e-8 is below anything we resolve
    # a floor must NOT rescue a genuinely unconverged state at working magnitude
    y0, y1 = fill(10.0,4), fill(11.0,4)
    @test !isconverged(y0,y1,1e-3,1e-6)

    for mem in ARRAYS
        # x lives on `mem`, a/b stay on the CPU: matches how CoupledSimulation calls these
        # (pnts/forces are always CPU-resident, independent of the coupling scheme's `mem`)
        # 2D
        a,b = rand(2,3),rand(2,2)
        subs = (1:6,7:10)
        x,a2,b2 = mem(zeros(10)),zero(a),zero(b)
        concatenate!(x,a,b,subs); revert!(x,a2,b2,subs)
        @test a2 ≈ a && b2 ≈ b

        # 3D
        a,b = rand(3,2),rand(3,2)
        subs = (1:6,7:12)
        x,a2,b2 = mem(zeros(12)),zero(a),zero(b)
        concatenate!(x,a,b,subs); revert!(x,a2,b2,subs)
        @test a2 ≈ a && b2 ≈ b

        # wipe_interior_p! zeroes p only where sdf < below, the default -1 leaving the band
        # -1 < sdf < 0 that the surface samplers read
        R = 8f0; body = AutoBody((x,t)->√sum(abs2,x.-16f0)-R)
        sim = Simulation((32,32),(1,0),R; body, T=Float32, mem)
        measure_sdf!(sim.flow.σ,body,0f0;fastd²=16); sdf = Array(sim.flow.σ)
        inner = CartesianIndices(map(n->2:n-1,size(sdf)))
        for (below,zeroed) in ((-1,sdf.<-1),(0,sdf.<0))
            sim.flow.p .= 7f0; wipe_interior_p!(sim; below)
            p = Array(sim.flow.p)[inner]
            @test all(p[zeroed[inner]] .== 0) && all(p[.!zeroed[inner]] .== 7)
        end
        @test count((-1 .< sdf[inner]) .& (sdf[inner] .< 0)) > 0 # the band is not empty
    end
end

@testset "QRFactorization.jl" begin
    A = [2.0 1.0; 0.0 3.0]; b = [5.0,6.0]
    @test CoupledSimulations.backsub(A,b) ≈ A\b

    V = Matrix(qr(rand(6,3)).Q)[:,1:3] # orthonormal columns
    Q,R,del = QRFactorization(V,0.0)
    @test isempty(del)
    @test Q'*Q ≈ I(3)
    @test Q*R ≈ V

    QR = CoupledSimulations.QRFactorization(zeros(6,2),0,0)
    v = rand(6)
    @test  CoupledSimulations.insertColumn!(QR,1,v,1e-6)
    @test !CoupledSimulations.insertColumn!(QR,2,v,1e-6) # duplicate column is rejected

    A = [1.0 2.0 3.0; 4.0 5.0 6.0]
    CoupledSimulations.roll!(A)
    @test A ≈ [1.0 1.0 2.0; 4.0 4.0 5.0]
    CoupledSimulations.popCol!(A,1)
    @test A ≈ [1.0 2.0 0.0; 4.0 5.0 0.0]
end

@testset "Preconditionner.jl" begin
    P = NoPreconditionner(4)
    update_P!(P,rand(4),(1:2,3:4),nothing)
    @test P.w == ones(4)

    pr = ResidualSum(4); r = [1.0,1.0,2.0,2.0]; svec = (1:2,3:4)
    # test true update with Val(false)
    update_P!(pr,r,svec,Val(false))
    @test pr.w[1:2] ≈ fill(norm(r)/norm(r[1:2]),2)
    @test pr.w[3:4] ≈ fill(norm(r)/norm(r[3:4]),2)
    # test reset
    update_P!(pr,r,svec,Val(true))
    @test all(pr.residualSum .== 0)
end

# toy contracting fixed-point map x = A*x + c, run to convergence through `update!`
# (no `redirect_stdout` needed: `update!` is quiet unless asked, see "coupling scheme contract")
function fixedpoint(cache, cp; maxiter, mem=Array, kwargs...)
    # unpack cache and set iter
    A,x,c = cache; it = 0
    for i in 1:maxiter
        it = i
        done = update!(cp, mem(A*x.+c); atol=1e-8, kwargs...)
        x = Array(cp.x)
        done === true && break
    end
    return it,x
end

@testset "coupling scheme contract" begin
    # every scheme returns a Bool from both paths, logs rather than prints, and honours
    # the absolute floor. `Relaxation.update!` used to fall off the end of the non-converged
    # path and return `cp.x`, so a caller could not write `update!(cp,...) && ...`.
    for cp in (Relaxation(zeros(4);relax=0.1), IQNCoupling(zeros(4);relax=0.1,maxCol=4))
        @test update!(cp, [1.0,2.0,3.0,4.0]; atol=1e-8) isa Bool     # not converged
        @test update!(cp, copy(cp.x); atol=1e-8) === true            # converged
    end
    # `redirect_stdout` wants a real stream, not an IOBuffer
    capture(f) = mktemp() do _, io
        redirect_stdout(f, io); flush(io); seekstart(io); read(io, String)
    end
    for cp in (Relaxation(zeros(4);relax=0.1), IQNCoupling(zeros(4);relax=0.1,maxCol=4))
        @test isempty(capture(() -> update!(cp, [1.0,2.0,3.0,4.0]; atol=1e-8)))
        @test_logs (CoupledSimulations._coupling, r", false\n$") min_level=CoupledSimulations._coupling update!(cp, [9.0,9.0,9.0,9.0]; atol=1e-8)
    end
    # `coupling_logger` writes the coupling to its own file and leaves the pressure log alone
    mktempdir() do dir
        name = joinpath(dir,"run"); old = CoupledSimulations.Logging.global_logger()
        try
            coupling_logger(name)
            update!(Relaxation(zeros(4);relax=0.1), [1.0,2.0,3.0,4.0]; atol=1e-8)
        finally
            CoupledSimulations.Logging.global_logger(old)
        end
        lines = readlines(name*"_coupling.log")
        @test startswith(lines[1], "t, Δt, iter") && endswith(lines[2], ", false")
        @test !occursin("false", read(name*".log", String))
    end
    # the floor converges a step that the relative test alone rejects, through the scheme:
    # both start at x=0, so a 2e-8 step is an infinite relative change and a negligible
    # absolute one -- the flag's held-flat phase in miniature
    for mk in (() -> Relaxation(zeros(4);relax=0.1), () -> IQNCoupling(zeros(4);relax=0.1,maxCol=4))
        @test !update!(mk(), fill(2e-8,4); atol=1e-3)
        @test  update!(mk(), fill(2e-8,4); atol=1e-3, ftol=1e-6) === true
    end
end

@testset "Relaxation.jl" begin
    # construct map
    N = 12
    A = fill(0.02,N,N); for i in 1:N; A[i,i]=0.5; end; for i in 1:2:N; A[i,i+1]=A[i+1,i]=0.1; end
    c = collect(1.0:N)./6
    xstar = (I-A)\c
    for mem in ARRAYS
        # solve fixed-point
        it,x = fixedpoint((A,zeros(N),c), Relaxation(mem(zeros(N));relax=0.1,mem); maxiter=3000, mem)
        @test it > 100 # plain relaxation converges slowly
        @test x ≈ xstar atol=1e-5
    end
end

@testset "QuasiNewton.jl" begin
    # construct map
    N = 12
    A = fill(0.02,N,N); for i in 1:N; A[i,i]=0.5; end; for i in 1:2:N; A[i,i+1]=A[i+1,i]=0.1; end
    c = collect(1.0:N)./6
    xstar = (I-A)\c
    for mem in ARRAYS
        # solve fixed-point
        it,x = fixedpoint((A,zeros(N),c), IQNCoupling(mem(zeros(N));relax=0.1,maxCol=10,mem); maxiter=50, mem)
        @test it < 10 # quasi-Newton acceleration converges in few iterations
        @test x ≈ xstar atol=1e-8
    end
end

@testset "CoupledSimulations.jl" begin
    curve = BSplineCurve(SA_F32[0 1 2 3; 0 0 0 0]; degree=1)
    for mem in ARRAYS
        struc = (u=(zeros(Float32,2,4),zeros(Float32,2,4),zeros(Float32,2,4)),)
        sim = CoupledSimulation((16,16),(1f0,0f0),8f0; body=DynamicNurbsBody(curve), struc, T=Float32, QuasiNewton=false, mem)

        # set the state to checkpoint
        sim.flow.u .= 1; sim.flow.p .= 2
        sim.struc.u[1] .= 3; sim.struc.u[2] .= 4; sim.struc.u[3] .= 5
        clock0,pnts0 = sim.clock,copy(sim.body.curve.pnts)
        store!(sim)

        # perturb everything, as a rejected FSI sub-iteration would
        sim.flow.u .= 10; sim.flow.p .= 20
        sim.struc.u[1] .= 30; sim.struc.u[2] .= 40; sim.struc.u[3] .= 50
        sim.clock = WaterLily.tick(sim.clock,0.1f0); push!(sim.pois.n,5); push!(sim.pois.n,5)
        sim.body = DynamicNurbsBody(NurbsCurve(9 .*pnts0,curve.knots,curve.wgts))

        revert!(sim)
        @test all(==(1),sim.flow.u) && all(==(2),sim.flow.p)
        @test all(==(3),sim.struc.u[1]) && all(==(4),sim.struc.u[2]) && all(==(5),sim.struc.u[3])
        @test sim.clock == clock0 && isempty(sim.pois.n)
        @test sim.body.curve.pnts ≈ pnts0
    end
end

# a body with no interface points of its own: `body_pnts` has no method for it, so the
# `AbstractBody` fallback returns 0x0 -- the case a `MeshBody` is in by construction
sphere(L) = AutoBody((x,t)->√sum(abs2,x .- L) - L/4)

@testset "CoupledSimulation sizing" begin
    curve = BSplineCurve(SA_F32[0 1 2 3; 0 0 0 0]; degree=1)
    f64 = (u=(zeros(Float64,2,4),zeros(Float64,2,4),zeros(Float64,2,4)),)

    # the interface follows the STRUCTURE's precision, not the Float32 flow's, and the
    # checkpoints with it -- otherwise every `revert!` round-trips a Float64 solve
    # through Float32 and the coupling chases a tolerance below its own noise
    sim = CoupledSimulation((16,16),(1f0,0f0),8f0; body=DynamicNurbsBody(curve), struc=f64, T=Float32)
    @test eltype(sim.flow.p) == Float32
    @test eltype(sim.pnts) == Float64 && eltype(sim.forces) == Float64
    @test eltype(sim.dˢ) == eltype(sim.vˢ) == eltype(sim.aˢ) == Float64
    @test eltype(sim.cpl.x) == Float64
    # `relax::T` on the coupling constructors is a strict assertion: the Float32 default
    # against this Float64 interface was a TypeError until it was coerced
    @test sim.cpl.ω isa Float64

    # `Tc` opts back into the flow's precision
    sim32 = CoupledSimulation((16,16),(1f0,0f0),8f0; body=DynamicNurbsBody(curve), struc=f64,
                              T=Float32, Tc=Float32)
    @test eltype(sim32.pnts) == Float32 && eltype(sim32.dˢ) == Float32

    # a body WITH interface points sizes `pnts` from them ...
    @test size(sim.pnts) == size(CoupledSimulations.body_pnts(sim.body))
    # ... and one without falls back to the force layout, so `Nint` sizes both halves and
    # the coupling comes out usable instead of empty
    @test CoupledSimulations.body_pnts(sphere(8f0)) == zeros(0,0)
    nb = CoupledSimulation((16,16),(1f0,0f0),8f0; body=sphere(8f0), struc=f64, T=Float32, Nint=7)
    @test size(nb.pnts) == size(nb.forces) == (2,7)
    @test length(nb.cpl.x) == 2*2*7          # both halves, not just the forces
end

@testset "body extensions" begin
    # loading ParametricBodies/WaterLilyMeshBodies is what brings in their methods
    @test Base.get_extension(CoupledSimulations, :ParametricBodiesExt) isa Module
    @test Base.get_extension(CoupledSimulations, :WaterLilyMeshBodiesExt) isa Module
    # a `MeshBody` is mutated in place by `update!`, so the checkpoint must be a copy: the
    # generic fallback would alias the very arrays the next sub-iteration overwrites
    mesh = [SA_F32[0 0 1; 0 0 0; 1 0 0], SA_F32[0 0 1; 1 0 0; 0 1 0]]
    body = MeshBody(mesh, zero(mesh), ImplicitBVH.BVH(ImplicitBVH.BBox{Float32}.(mesh), ImplicitBVH.BBox{Float32}))
    mesh0 = copy(mesh) # the body holds `mesh` itself
    stored = CoupledSimulations.store_body(body)
    moved = WaterLilyMeshBodies.update!(body, [m .+ 1f0 for m in mesh0], 0.5)
    @test moved.mesh ≈ [m .+ 1 for m in mesh0] && all(v -> all(≈(2f0), v), moved.velocity)
    back = CoupledSimulations.revert_body(moved, stored)
    @test back.mesh == mesh0 && all(iszero, back.velocity)
    # a body without a force method says so, rather than leaving `sim.forces` stale
    sim = CoupledSimulation((16,16),(1f0,0f0),8f0; body=sphere(8f0), struc=(u=(zeros(2,4),zeros(2,4),zeros(2,4)),), T=Float32)
    @test_throws ArgumentError interface_forces!(sim)
end

@testset "reset_window!" begin
    cp = IQNCoupling(zeros(12);relax=0.1,maxCol=4)
    for _ in 1:3; update!(cp, rand(12); atol=1e-12); end
    @test cp.iter[:k] > 0
    @test reset_window!(cp) === nothing
    @test cp.iter[:k] == 0
    # a scheme with no secant memory must accept it silently rather than error
    @test reset_window!(Relaxation(zeros(12);relax=0.1)) === nothing
end

struct NoWindowState <: CoupledSimulations.AbstractCoupling end

@testset "pois_n" begin
    # `revert!` pops the solves a rejected sub-iteration logged. A solver that nests another
    # (BiotSavartPoisson pushes to the multigrid it wraps) keeps that history one level down
    @test pois_n((; n=[1,2,3])) == [1,2,3]
    @test pois_n((; ml=(; n=[4,5]))) == [4,5]
    @test pois_n((; ml=(; ml=(; n=[6])))) == [6]
end

@testset "window_floor! / rtol" begin
    # `rtol` replaces the absolute `ftol` with a factor on the residual the time window started
    # from -- preCICE's residual-relative measure, which carries no case-specific scale
    cp = IQNCoupling(zeros(4);relax=0.1,maxCol=4)
    @test window_floor!(cp, fill(3.0,4), 1e-6, 0.0) == 1e-6   # rtol=0 leaves `ftol` alone ...
    @test cp.r₀[] == 0.0                                      # ... and measures nothing
    new_window!(cp)
    @test window_floor!(cp, fill(3.0,4), 0.0, 0.5) ≈ 3.0      # ‖[3,3,3,3]‖ = 6
    @test cp.r₀[] ≈ 6.0
    @test window_floor!(cp, fill(0.3,4), 0.0, 0.5) ≈ 3.0      # the window's scale, not this iteration's
    @test window_floor!(cp, fill(0.3,4), 10.0, 0.5) == 10.0   # whichever floor is the larger
    new_window!(cp)                                           # ... and a new window re-measures
    @test window_floor!(cp, fill(0.3,4), 0.0, 0.5) ≈ 0.3

    # a scheme with no such state must accept the call rather than error
    @test new_window!(NoWindowState()) === nothing

    for mem in ARRAYS   # the residual reduction can be on the device; r₀ stays a CPU scalar
        cp = IQNCoupling(zeros(4)|>mem;relax=0.1,maxCol=4,mem)
        new_window!(cp)
        @test window_floor!(cp, mem(fill(3.0,4)), 0.0, 0.5) ≈ 3.0
        @test cp.r₀[] isa Float64
    end

    # through a scheme: a residual well below the one the explicit predictor left converges
    # under `rtol`, and is rejected by the relative test alone
    for mk in (() -> Relaxation(zeros(4);relax=0.1), () -> IQNCoupling(zeros(4);relax=0.1,maxCol=4))
        cp = mk(); new_window!(cp)
        @test !update!(cp, [1.0,0.0,0.0,0.0]; atol=1e-8, rtol=0.6)   # this sets r₀ = 1
        @test cp.r₀[] ≈ 1.0
        @test  update!(cp, [0.15,0.0,0.0,0.0]; atol=1e-8, rtol=0.6) === true
        cp = mk(); new_window!(cp)
        @test !update!(cp, [1.0,0.0,0.0,0.0]; atol=1e-8)
        @test !update!(cp, [0.15,0.0,0.0,0.0]; atol=1e-8)
    end
end

@testset "sim_step!" begin
    # A linear FSI-shaped fixed point driven through the two callbacks:
    #   structure!  p = Ms*f + p0        fluid!  f = Kf*p + f0
    # contracting, so it has a unique solution the coupling must find.
    Ms, p0, Kf, f0 = 0.5, 1.0, -0.4, 2.0
    pstar = (Ms*f0 + p0)/(1 - Ms*Kf); fstar = Kf*pstar + f0

    # the bookkeeping a real flow step leaves behind and `revert!` undoes: one clock tick
    # and two Poisson iteration counts. A `fluid!` that skips the counts underflows `revert!`.
    function fake_flow!(sim)
        sim.clock = WaterLily.tick(sim.clock, sim.clock.Δt); push!(sim.pois.n, 2); push!(sim.pois.n, 2)
    end
    structure!(sim,δt) = (sim.pnts .= Ms .* sim.forces .+ p0)
    fluid!(sim,δt) = (fake_flow!(sim); sim.forces .= Kf .* sim.pnts .+ f0)

    struc = (u=(zeros(Float64,2,4),zeros(Float64,2,4),zeros(Float64,2,4)),)
    mk() = CoupledSimulation((16,16),(1f0,0f0),8f0; body=sphere(8f0), struc, T=Float32, Nint=4)

    sim = mk()
    it₀ = sim.clock.it
    it = sim_step!(sim, structure!, fluid!; atol=1e-10, maxiter=30)
    @test it isa Int && 1 < it < 30                     # converged, and not on the first try
    @test all(≈(pstar), sim.pnts) && all(≈(fstar), sim.forces)
    # exactly one accepted flow step survives: every rejected sub-iteration was reverted
    @test sim.clock.it == it₀ + 1
    @test length(sim.pois.n) == 2

    # a cap is a warning and a returned count, not a throw
    sim = mk()
    it = @test_logs (:warn,) match_mode=:any sim_step!(sim, structure!, fluid!; atol=1e-14, maxiter=2)
    @test it == 2

    # either scheme drops into the same loop, and relaxation needs more sub-iterations than
    # quasi-Newton. Both must actually CONVERGE for that comparison to mean anything -- a run
    # that hits the cap would satisfy `>` for the wrong reason
    simR = CoupledSimulation((16,16),(1f0,0f0),8f0; body=sphere(8f0), struc, T=Float32,
                             Nint=4, QuasiNewton=false, relax=0.5)
    itR = sim_step!(simR, structure!, fluid!; atol=1e-10, maxiter=200)
    itQ = sim_step!(mk(),  structure!, fluid!; atol=1e-10, maxiter=200)
    @test itR < 200 && itQ < 200
    @test itR > itQ
    @test all(≈(pstar), simR.pnts)          # and lands on the same fixed point

    # a second step costs no more than the first, and `reuse=false` is accepted and still
    # converges. This toy map is memoryless -- the interface is already at the fixed point
    # when step 2 starts -- so it cannot show reuse paying off: `reset_window!` is unit
    # tested above, and the flag case is where reuse was actually measured.
    sim = mk()
    first  = sim_step!(sim, structure!, fluid!; atol=1e-10, maxiter=30)
    second = sim_step!(sim, structure!, fluid!; atol=1e-10, maxiter=30)
    @test second <= first
    @test sim_step!(sim, structure!, fluid!; atol=1e-10, maxiter=30, reuse=false) < 30
end

@testset "ForwardDiff" begin
    # every scheme carries a `Dual` through the fixed point: x* = (I-A)⁻¹(p c), ∂x*/∂p = (I-A)⁻¹c
    N = 12
    A = fill(0.02,N,N); for i in 1:N; A[i,i]=0.5; end; for i in 1:2:N; A[i,i+1]=A[i+1,i]=0.1; end
    c = collect(1.0:N)./6
    for (mk,maxiter) in ((z->Relaxation(z;relax=0.1),3000), (z->IQNCoupling(z;relax=0.1,maxCol=10),50))
        xp(p) = fixedpoint((A,zeros(N),p.*c), mk(zeros(typeof(p),N)); maxiter)[2]
        @test ForwardDiff.derivative(xp, 1.0) ≈ (I-A)\c atol=1e-6
    end

    # through `sim_step!` and a real flow: a cylinder on a spring in heave (Newmark), released
    # from an offset; ∂y/∂k after a few steps against central differences. The pressure solve
    # is converged tightly, else its iteration count makes y(k) piecewise and FD meaningless.
    # The full case, with a `RigidMap`, is `examples/spring_cylinder_ad.jl`; this one keeps a
    # closure until a WaterLily release has the `RigidMap` Dual-time fix
    function spring_cylinder(k; D=8, nsteps=3)
        T = typeof(k); R = D/2; m = T(2π*R^2)
        body(yⁿ,yⁿ⁺¹,tⁿ,δt) = AutoBody((x,t)->√sum(abs2,x)-R, (x,t)->x-SA[2D, 2D+yⁿ+(t-tⁿ)*(yⁿ⁺¹-yⁿ)/δt])
        sim = CoupledSimulation((6D,4D),(1,0),D; body=body(T(D/10),T(D/10),zero(T),one(T)), Nint=1, ν=D/100, T,
                                struc=(u=(T[D/10], T[0], T[0]),), relax=0.5)
        function structure!(sim,δt)
            d,v,a = sim.struc.u; F = sim.forces[2,1]; β = δt^2/4
            d¹ = (d[1] + δt*v[1] + β*(a[1] + F/m))/(1 + k*β/m); a¹ = (F - k*d¹)/m
            v[1] += δt/2*(a[1]+a¹); a[1] = a¹; d[1] = d¹; sim.pnts[2,1] = d¹
        end
        function fluid!(sim,δt) # the step runs from `time(sim)` over `δt`, which is `sim.clock.Δt`
            tⁿ = WaterLily.time(sim); sim.body = body(sim.dˢ[1], sim.pnts[2,1], tⁿ, δt)
            measure!(sim, tⁿ+δt); sim_step!(sim; remeasure=false, poisson_kwargs=(tol=1e-9, itmx=200))
            sim.forces[:,1] .= -WaterLily.total_force(sim)
        end
        for _ in 1:nsteps; sim_step!(sim, structure!, fluid!; atol=1e-10); end
        return sim.struc.u[1][1]
    end
    k₀, h = 2.0, 1e-4
    dy_fd = (spring_cylinder(k₀+h) - spring_cylinder(k₀-h))/2h
    @test ForwardDiff.derivative(spring_cylinder, k₀) ≈ dy_fd rtol=1e-6
    @test !iszero(dy_fd)
end

# InterfaceAdvection is not registered, so this only runs where it is installed
if !isnothing(Base.find_package("InterfaceAdvection"))
    import InterfaceAdvection
    @testset "TwoPhaseSimulation" begin
        @test Base.get_extension(CoupledSimulations, :InterfaceAdvectionExt) isa Module
        struc = (u=(zeros(2,4),zeros(2,4),zeros(2,4)),)
        box = AutoBody((x,t)->maximum(abs.(x .- (40f0,8f0)) .- (2f0,6f0)))
        mk() = CoupledSimulation(InterfaceAdvection.TwoPhaseSimulation((64,32),(0f0,0f0),16f0; body=box,
                 g=(i,x,t)->i==2 ? -1f0/16 : 0f0, InterfaceSDF=x->max(x[1]-16,x[2]-24), perdir=()); struc, Nint=4)
        sim = mk()
        @test sim.sim isa InterfaceAdvection.TwoPhaseSimulation
        @test sim.intf === sim.sim.intf     # forwarded through both wrappers
        sim_step!(sim; remeasure=true)      # the two-phase step, not WaterLily's `mom_step!`
        @test any(f -> 0 < f < 1, sim.intf.f)

        # a step, reverted and repeated, must reproduce the same step exactly: the volume
        # fraction is the only two-phase state that survives a step
        ref = mk(); sim_step!(ref; remeasure=true); sim_step!(ref; remeasure=true)
        store!(sim); clk, nn = sim.clock, length(pois_n(sim.pois))
        sim_step!(sim; remeasure=true); sim.intf.f .= 0.5f0
        revert!(sim)
        @test sim.clock == clk && length(pois_n(sim.pois)) == nn
        sim_step!(sim; remeasure=true)
        @test sim.intf.f == ref.intf.f && sim.flow.u == ref.flow.u && sim.flow.p == ref.flow.p
    end
end
