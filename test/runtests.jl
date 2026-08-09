using Test
using LinearAlgebra
using StaticArrays
using CoupledSimulations
using ParametricBodies: BSplineCurve,NurbsCurve,DynamicNurbsBody
using CUDA

# CuArray is only exercised if a functional GPU is available; CI without a GPU just runs Array
const ARRAYS = CUDA.functional() ? (Array,CUDA.CuArray) : (Array,)

@testset "utils.jl" begin
    @test res([3.0,4.0],[3.0,4.0]) ≈ 0.0
    @test res([3.0,4.0],[4.0,4.0]) ≈ 0.2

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
function fixedpoint(cache, cp; maxiter, mem=Array)
    # unpack cache and set iter
    A,x,c = cache; it = 0
    redirect_stdout(devnull) do
        for i in 1:maxiter
            it = i
            done = update!(cp, mem(A*x.+c); atol=1e-8)
            x = Array(cp.x)
            done === true && break
        end
    end
    return it,x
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
        Δt0,pnts0 = copy(sim.flow.Δt),copy(sim.body.curve.pnts)
        store!(sim)

        # perturb everything, as a rejected FSI sub-iteration would
        sim.flow.u .= 10; sim.flow.p .= 20
        sim.struc.u[1] .= 30; sim.struc.u[2] .= 40; sim.struc.u[3] .= 50
        push!(sim.flow.Δt,0.1f0); push!(sim.pois.n,5); push!(sim.pois.n,5)
        sim.body = DynamicNurbsBody(NurbsCurve(9 .*pnts0,curve.knots,curve.wgts))

        revert!(sim)
        @test all(==(1),sim.flow.u) && all(==(2),sim.flow.p)
        @test all(==(3),sim.struc.u[1]) && all(==(4),sim.struc.u[2]) && all(==(5),sim.struc.u[3])
        @test sim.flow.Δt == Δt0 && isempty(sim.pois.n)
        @test sim.body.curve.pnts ≈ pnts0
    end
end
