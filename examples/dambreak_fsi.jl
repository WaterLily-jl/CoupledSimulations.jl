using WaterLily,InterfaceAdvection,LinearAlgebra
using WaterLilyMeshBodies,Ferrite,CoupledSimulations
using JLD2,CUDA,StaticArrays
using GLMakie,GeometryBasics

# A thick plate of 20-node hexes standing on the floor: thk along the flow (x), W across it and
# H high. The first element layer is buried zb below the floor and clamped, so the BDIM kernel
# sees no gap under the root.
function make_plate_grid(; thk, W, H, nt=2, nw=8, nh=8, zb=2.0)
    grid = generate_grid(SerendipityQuadraticHexahedron, (nt,nw,nh+1), Ferrite.Vec{3}((0.0,-W/2,0.0)), Ferrite.Vec{3}((thk,W/2,nh+1.0)))
    transform_coordinates!(grid, x -> Ferrite.Vec{3}((x[1], x[2], x[3] < 1 ? zb*(x[3]-1) : (x[3]-1)*H/nh)))
    addnodeset!(grid, "clamped", x -> x[3] ≤ 1e-8)
    addnodeset!(grid, "tip", x -> x[3] ≥ H-1e-8)
    return grid
end

# compressible Neo-Hookean, which is linear elastic with (E,ν) at small strain
function neo_hookean(E, ν)
    μ, λ = E/(2(1+ν)), E*ν/((1+ν)*(1-2ν))
    F -> (J = det(F); μ/2*(tr(tdot(F))-3) - μ*log(J) + λ/2*log(J)^2)
end

function make_solid(; E, ν, ρ, T, kw...)
    grid = make_plate_grid(; kw...)

    # interpolation space and quadrature rule
    ip = Serendipity{RefHexahedron,2}()^3
    qr = QuadratureRule{RefHexahedron}(3)
    cv = CellValues(T, qr, ip, Serendipity{RefHexahedron,2}())

    # degrees of freedom
    dh = DofHandler(grid)
    add!(dh, :u, ip)
    close!(dh)

    # the buried root is clamped
    dbc = ConstraintHandler(dh)
    add!(dbc, Dirichlet(:u, getnodeset(grid,"clamped"), x->zero(x), [1,2,3]))
    close!(dbc)

    # allocate and assemble the mass matrix
    M = allocate_matrix(Ferrite.SparseMatrixCSC{T,Int}, dh)
    n_e = ndofs_per_cell(dh)
    me = zeros(T, n_e, n_e)
    asm = start_assemble(M)
    for cell in CellIterator(dh)
        fill!(me, 0); reinit!(cv, cell)
        for q in 1:getnquadpoints(cv)
            dΩ = getdetJdV(cv, q)
            for i in 1:n_e, j in 1:n_e
                me[i,j] += ρ*(shape_value(cv,q,i)⋅shape_value(cv,q,j))*dΩ
            end
        end
        assemble!(asm, celldofs(cell), me)
    end
    n = ndofs(dh)
    d,v,a = zeros(T,n), zeros(T,n), zeros(T,n)
    (u=(d,v,a), dh=dh, grid=grid, ψ=neo_hookean(E,ν), cv=cv, dbc=dbc, M=M,
     K=allocate_matrix(Ferrite.SparseMatrixCSC{T,Int}, dh), Kt=allocate_matrix(Ferrite.SparseMatrixCSC{T,Int}, dh),
     Fint=zeros(T,n), Fn=zeros(T,n))
end

# element tangent and internal force of the hyperelastic energy ψ(F), as matrix products on
# the shape gradients flattened into the columns of G (9×n_e): ke = ∫ Gᵀ ∂P/∂F G, re = ∫ Gᵀ P
function solid_element!(ke, re, G, AG, cv, u_e, ψ)
    for q in 1:getnquadpoints(cv)
        dΩ = getdetJdV(cv, q)
        ∂P∂F, P = hessian(ψ, one(Tensor{2,3,eltype(re)}) + function_gradient(cv, q, u_e), :all)
        for i in eachindex(re)
            G[:,i] .= shape_gradient(cv, q, i).data
        end
        A = SMatrix{9,9}(∂P∂F.data)
        mul!(AG, A, G); mul!(ke, G', AG, dΩ, 1)
        mul!(re, G', SVector{9}(P.data), dΩ, 1)
    end
end
function solid_element!(re, G, cv, u_e, ψ)
    for q in 1:getnquadpoints(cv)
        dΩ = getdetJdV(cv, q)
        P = Tensors.gradient(ψ, one(Tensor{2,3,eltype(re)}) + function_gradient(cv, q, u_e))
        for i in eachindex(re)
            G[:,i] .= shape_gradient(cv, q, i).data
        end
        mul!(re, G', SVector{9}(P.data), dΩ, 1)
    end
end

function assemble_solid!(K, F, d, dh, cv, ψ)
    T = eltype(K)
    n_e = ndofs_per_cell(dh)
    ke, re, G, AG = zeros(T,n_e,n_e), zeros(T,n_e), zeros(T,9,n_e), zeros(T,9,n_e)
    fill!(F,0); assembler = start_assemble(K,F)
    for cell in CellIterator(dh)
        fill!(ke,0); fill!(re,0); reinit!(cv,cell)
        solid_element!(ke, re, G, AG, cv, d[celldofs(cell)], ψ)
        assemble!(assembler, celldofs(cell), ke, re)
    end
end
# the internal force alone
function assemble_solid!(F, d, dh, cv, ψ)
    n_e = ndofs_per_cell(dh)
    re, G = zeros(eltype(F),n_e), zeros(eltype(F),9,n_e)
    fill!(F,0)
    for cell in CellIterator(dh)
        fill!(re,0); reinit!(cv,cell)
        solid_element!(re, G, cv, d[celldofs(cell)], ψ)
        assemble!(F, celldofs(cell), re)
    end
end

import WaterLily: sim_step!
# structural half of the partition: one generalised-α step, by modified Newton on the
# displacement, the tangent of the step's first sub-iteration is factored into `hht` and
# reused, and refactored where we are if Newton stalls. The equation sits at tⁿ⁺¹⁻ᵅᶠ and the
# flow's load is applied there as it comes: its pressure is a midpoint one, and with the wall
# moving at vⁿ⁺¹ its added mass is -mₐ(vⁿ⁺¹-vⁿ)/Δt, the inertia M(aⁿ+aⁿ⁺¹)/2 of the αm=αf=1/2
# (ρ∞=1) step. ρ∞=1 leaves the element-scale modes ringing under the backflow, ρ∞=0.8 damps them
# and sits 0.06Δt from the load.
function structure!(sim, fsi, Δt, hht; ρ∞=0.8, maxiter=25, tol=1e-6)
    (; u, dh, cv, ψ, dbc, M, K, Kt, Fint, Fn) = sim.struc
    d,v,a = u
    isnothing(hht[]) && (fsi.d_n .= d) # the position the step starts from
    fsi.f_ext[fsi.node_dofs] .= sim.forces
    T = eltype(d)
    αm, αf = T((2ρ∞-1)/(ρ∞+1)), T(ρ∞/(ρ∞+1))
    β,γ = T((1-αm+αf)^2/4), T(0.5-αm+αf)
    dn,vn,an = copy(d), copy(v), copy(a)
    b = T(fsi.βK) # stiffness-proportional damping C = bK₀, K₀ the stiffness at rest
    if isnothing(hht[])
        assemble_solid!(K, Fn, dn, dh, cv, ψ)
        Kt.nzval .= (1-αm).*M.nzval./(β*Δt^2) .+ (1-αf).*(K.nzval .+ b*γ/(β*Δt).*fsi.K0.nzval) # M, K and Kt share the dh sparsity
        Ferrite.apply!(Kt, dbc) # apply! is ambiguous with WaterLily
        hht[] = lu(Kt)
    end
    Fint .= Fn
    R0 = zero(T); Rp = T(Inf); converged = false
    for it in 1:maxiter
        it > 1 && assemble_solid!(Fint, d, dh, cv, ψ)
        aⁿ = (d .- dn .- Δt.*vn .- Δt^2*(T(0.5)-β).*an) ./ (β*Δt^2)
        vⁿ = vn .+ Δt.*((1-γ).*an .+ γ.*aⁿ)
        R = M*((1-αm).*aⁿ .+ αm.*an) .+ b.*(fsi.K0*((1-αf).*vⁿ .+ αf.*vn)) .+ (1-αf).*Fint .+ αf.*Fn .- fsi.f_ext
        apply_zero!(R, dbc)
        it == 1 && (R0 = norm(R))
        if norm(R) < max(tol, tol*R0)
            converged = true; break
        end
        if norm(R) > Rp/2
            assemble_solid!(K, Fint, d, dh, cv, ψ)
            Kt.nzval .= (1-αm).*M.nzval./(β*Δt^2) .+ (1-αf).*(K.nzval .+ b*γ/(β*Δt).*fsi.K0.nzval)
            Ferrite.apply!(Kt, dbc)
            hht[] = lu(Kt); fsi.refactor[] += 1
        end
        Rp = norm(R)
        Δd = -(hht[] \ R)
        apply_zero!(Δd, dbc)
        d .+= Δd
    end
    converged || @warn "generalised-α Newton did not converge" R0 maxiter
    a .= (d .- dn .- Δt.*vn .- Δt^2*(T(0.5)-β).*an) ./ (β*Δt^2)
    v .= vn .+ Δt.*((1-γ).*an .+ γ.*a)
    sim.pnts .= d[fsi.node_dofs]
end

# The pressure inside the plate is unconstrained and drifts, so we wipe it before sampling
function wipe_interior_p!(sim)
    measure_sdf!(sim.flow.σ,sim.body,sum(sim.flow.Δt);fastd²=16)
    @inside sim.flow.p[I] = ifelse(sim.flow.σ[I]<0,zero(eltype(sim.flow.p)),sim.flow.p[I])
end

# the flow sees the body where the scheme has it: the predictor (to n+½) at dⁿ⁺½ moving at
# (dⁿ⁺¹-dⁿ)/Δt, the corrector at dⁿ⁺¹ moving at the structure's vⁿ⁺¹, and the load is sampled at
# dⁿ⁺½, where the structure's equation sits
function fluid!(sim,fsi,δt)
    move!(s,d,v) = (s.body = WaterLilyMeshBodies.update!(s.body,fsi.faces,fsi.solid_pts(d),fsi.solid_vel(v)))
    dn = fsi.d_n[fsi.node_dofs]
    d½, v½ = (sim.pnts .+ dn)./2, (sim.pnts .- dn)./eltype(dn)(δt)
    move!(sim,d½,v½)
    sim_step!(sim;remeasure=true,midstep=s->move!(s,sim.pnts,sim.struc.u[2][fsi.node_dofs]))
    move!(sim,d½,v½)
    wipe_interior_p!(sim)
    interface_forces!(sim,fsi.sf,fsi.grid,fsi.entities)
end

function sim_step!(sim::CoupledSimulation,fsi::NamedTuple;atol=5e-3,ftol=0.0,rtol=3e-1,
                   maxiter=25,reuse=true)
    hht = Ref{Any}(nothing) # this step's tangent factorisation, built by its first sub-iteration
    CoupledSimulations.sim_step!(sim,(s,δt)->structure!(s,fsi,δt,hht),(s,δt)->fluid!(s,fsi,δt);
                                 atol,ftol,rtol,maxiter,reuse)
end

# A 3D dam break on the elastic plate of plate.jl, in a closed tank with all walls slip. The
# plate is L high, L wide and thk cells thick, its front face 4L from the back wall of a 6L x 2L x 3L
# tank, and the water column is 2L long and 2L high over the full width, g = U²/L. The flow is
# two-phase (cVOF, InterfaceAdvection) with the pressure in units of ρ_water. E is set by beam
# theory for a tip deflection δ under q = ρU², whose load ρU²L² is close to the dam-break peak.
# A plate thinner than ~8 cells is all BDIM band and leaks, so thk is in cells.
# βK damps the element-scale modes of the solid mesh, which the flow can't resolve and the
# coupling otherwise grows into a blow-up: ζ ≈ 0.1-0.2 at their ω ≈ 20-40, ~1e-3 for the bending.
function make_sim(L=32; thk=8, δ=L/8, ρs=2.5, ν=0.3, βK=0.01, U=1.0, Re=1e4, λρ=1e-3, λμ=1e-2,
                  relax=0.5, maxCol=8, Ts=Float64, T=Float32, backend=Array, kw...)

    println("Using backend: ",backend,", flow eltype: ",T,", structure eltype: ",Ts)
    W, H = L, L
    q = U^2; E = 3q*H^4/(2δ*thk^3)
    struc = make_solid(; E, ν, ρ=ρs, T=Ts, thk, W, H, zb=2.0, kw...)
    grid,dh = struc.grid,struc.dh
    nn = getnnodes(grid)
    node_dofs = WaterLilyMeshBodies.nodal_dofs(dh)
    K0 = copy(struc.K); assemble_solid!(K0, copy(struc.Fint), zeros(Ts,ndofs(dh)), dh, struc.cv, struc.ψ)
    println("  L = ",L," cells   ",getncells(grid)," hex20 cells   ",nn," nodes   E/ρU² = ",
            round(E/U^2,sigdigits=4),"   ρs/ρ = ",ρs,"   thk = ",thk," cells")

    dims = (6L,2L,3L)
    faces = WaterLilyMeshBodies.wetfaces(grid) |> backend
    X0 = T[nd.x[d] for d in 1:3, nd in grid.nodes] .+ T[4L,L,0]
    solid_pts(disp) = backend(X0 .+ T.(disp))
    solid_vel(vel) = backend(T.(vel))
    plate = MeshBody(grid; map=(x,t)->x, boundary=true, scale=T(1), mem=backend)
    # placed before the band is built, so its first (full) flood fill sees the plate in the tank
    plate = NarrowBand(WaterLilyMeshBodies.update!(plate,faces,solid_pts(zeros(Ts,3,nn)),0), dims; mem=backend)

    g = T(U^2/L)
    gravity(i,x,t) = i==3 ? -g : zero(t)
    column(x) = max(x[1]-2L, x[3]-2L)
    flow = TwoPhaseSimulation(dims, (zero(T),zero(T),zero(T)), L; T, U=T(U), ν=T(U*L/Re), g=gravity,
                              λμ=T(λμ), λρ=T(λρ), InterfaceSDF=column, body=plate, mem=backend, perdir=())
    sim = CoupledSimulation(flow; struc, relax=T(relax), maxCol, Nint=nn)

    fsi = (; node_dofs, faces, solid_pts, solid_vel, sf=SurfaceForces(plate.body), grid,
             entities=WaterLilyMeshBodies.wetentities(grid), f_ext=zeros(Ts,ndofs(dh)), d_n=zeros(Ts,ndofs(dh)),
             refactor=Ref(0), βK, K0, tip=collect(getnodeset(grid,"tip")), δ, W, H, L,
             V0=sum(flow.intf.f[inside(flow.intf.f)]))
    return sim, fsi
end

# mean streamwise deflection of the top edge over the target δ
tip(sim,fsi) = sum(sim.struc.u[1][fsi.node_dofs[1,fsi.tip]])/length(fsi.tip)/fsi.δ
# streamwise load on the plate over ρ_water U² L²
Fx(sim,fsi) = sum(@view sim.forces[1,:])/(sim.U^2*fsi.L^2)
# water volume drift
dV(sim,fsi) = (f = sim.intf.f; (sum(f[inside(f)])-fsi.V0)/fsi.V0)

# water volume fraction for the iso-surface
water!(buf,sim) = copyto!(buf, @view sim.intf.f[inside(sim.intf.f)])

function body_mesh(body)
    tris = Array(body.mesh)
    GeometryBasics.Mesh([Point3f(t[:,j]) for t in tris for j in 1:3],
                        [TriangleFace(3i-2,3i-1,3i) for i in eachindex(tris)])
end

# the solid alone, in the plate's frame: displacements scaled by `s` and coloured by u_x/δ
function solid_mesh(sim, fsi, faces, X; s=1)
    u = sim.struc.u[1][fsi.node_dofs]
    pts = [Point3f(X[:,n] .+ s .* u[:,n]) for f in faces for n in f]
    GeometryBasics.Mesh(pts, [TriangleFace(3i-2,3i-1,3i) for i in eachindex(faces)])
end
solid_color(sim, fsi, faces) = (u = sim.struc.u[1][fsi.node_dofs]; Float32[u[1,n]/fsi.δ for f in faces for n in f])

# the plate height in cells sets the whole resolution
L = 32
δ = L/8 # the flexible plate
sim,fsi = make_sim(L;backend=CuArray,δ)
coupling_logger("dambreak_fsi")

GLMakie.activate!(visible=false)
fig = Figure(size=(1600,700),figure_padding=10)
ax = Axis3(fig[1,1]; aspect=:data, azimuth=-π/2-0.6, elevation=π/7, title="flow")
viz!(sim; fig, ax, f=water!, verbose=false, body=false, algorithm=:iso, isovalue=0.5, isorange=0.1,
     colormap=[RGBf(0.35,0.55,0.8)], hidedecorations=true)
solid = Observable(body_mesh(sim.body.body))
mesh!(ax, solid; color=:white)

# the free surface hides the plate, so it gets a panel of its own, its deflection scaled up to
# read at the size of the soft plate's
faces = Array(fsi.faces); X = reduce(hcat,[nd.x for nd in fsi.grid.nodes])
s = max(1, round(Int, L/(8δ))); thk = maximum(X[1,:]); xr = max(L/2, s*δ)
ax2 = Axis3(fig[1,2]; aspect=:data, azimuth=ax.azimuth[], elevation=ax.elevation[], title="solid, displacement ×$s",
            limits=(-xr, thk+xr, -L/2-1, L/2+1, -2, L+2))
hidedecorations!(ax2); ax2.xspinesvisible = ax2.yspinesvisible = ax2.zspinesvisible = false
smesh = Observable(solid_mesh(sim,fsi,faces,X;s)); scolor = Observable(solid_color(sim,fsi,faces))
mesh!(ax2, smesh; color=scolor, colormap=:balance, colorrange=(-1,1))
x0,x1,y0,y1,z0,z1 = 0, thk, -L/2, L/2, 0, L # the undeformed plate above the floor
box = Point3f[(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0)]; top = [b .+ Point3f(0,0,z1) for b in box]
linesegments!(ax2, [(i ≤ 4 ? (box[i],box[mod1(i+1,4)]) : i ≤ 8 ? (top[i-4],top[mod1(i-3,4)]) : (box[i-8],top[i-8])) for i in 1:12];
              color=:black, linewidth=0.5)
Colorbar(fig[1,3]; colormap=:balance, limits=(-1,1), label="u_x/δ", height=Relative(0.6))
colsize!(fig.layout, 1, Relative(0.62))

video = "dambreak_fsi-soft-L$L.mp4"
t_end = 8.0
data = NTuple{5,Float64}[]
@time GLMakie.record(fig,video;framerate=30,compression=5) do io
    for tᵢ in range(t_end/400,t_end;step=t_end/400)
        try # a failure ends the recording, not the video
            while sim_time(sim) < tᵢ
                nit = sim_step!(sim,fsi)
                push!(data,(sim_time(sim),tip(sim,fsi),Fx(sim,fsi),dV(sim,fsi),nit))
            end
        catch e
            @error "stopped at t=$(round(sim_time(sim),digits=3))" exception=(e,catch_backtrace())
            break
        end
        println("t=$(round(sim_time(sim),digits=2)), Δt=$(round(sim.flow.Δt[end],digits=3)), ",
                "tip/δ=$(round(tip(sim,fsi),digits=3)), Fx=$(round(Fx(sim,fsi),digits=3)), ",
                "ΔV/V0=$(round(dV(sim,fsi),sigdigits=2)), refactors=$(fsi.refactor[])")
        flush(stdout)
        viz_step!(fig,sim,sim_time(sim)); solid[] = body_mesh(sim.body.body)
        smesh[] = solid_mesh(sim,fsi,faces,X;s); scolor[] = solid_color(sim,fsi,faces)
        GLMakie.recordframe!(io)
    end
end
println("Video saved to ",abspath(video))
jldsave("dambreak_fsi-soft-L$L.jld2"; t=getindex.(data,1), tip=getindex.(data,2), Fx=getindex.(data,3),
        dV=getindex.(data,4), nit=getindex.(data,5))
