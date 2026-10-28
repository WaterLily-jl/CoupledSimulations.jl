using WaterLily,LinearAlgebra
using WaterLilyMeshBodies,FerriteShells,CoupledSimulations
using FerriteGmsh,BiotSavartBCs
using JLD2,CUDA
using GLMakie,GeometryBasics

# A flat circular canopy of radius R with n_rings concentric rings of zero-width arc cuts,
# from KirigamiParachute.jl. Built in the (y,z) plane so its normal is the fall axis x, Q9.
# The uncut hub r < 0.6r_inner is the payload attachment. Recombination can leave a few
# triangles on fine meshes, `subdivide` splits every element into quads instead, at size 2h
# so the result is still ~h.
function make_kirigami_grid(; R, n_rings=6, n_cuts_per_ring=4, ligament_angle=0.15,
                            r_inner=0.20, r_outer=1.0, h=0.05, stagger=true, subdivide=false)
    pitch = 2π/n_cuts_per_ring
    @assert ligament_angle < pitch "ligament_angle ($ligament_angle) must be < pitch ($pitch)"
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)
    gmsh.option.setNumber("Mesh.Algorithm", 8)
    gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)
    subdivide && gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1)
    gmsh.option.setNumber("Mesh.MeshSizeMin", subdivide ? 2h : h)
    gmsh.option.setNumber("Mesh.MeshSizeMax", subdivide ? 2h : h)
    gmsh.model.add("kirigami")
    occ = gmsh.model.occ
    disk = occ.addDisk(0.0, 0.0, 0.0, 1.0, 1.0)
    c = occ.addPoint(0.0, 0.0, 0.0)
    function arc_curve(r, a1, a2)
        p1 = occ.addPoint(r*cos(a1), r*sin(a1), 0.0)
        p2 = occ.addPoint(r*cos(a2), r*sin(a2), 0.0)
        occ.addCircleArc(p1, c, p2)
    end
    arcs = Int[]
    for (k,r) in enumerate(range(r_inner, r_outer; length=n_rings))
        θ0 = (stagger && isodd(k)) ? pitch/2 : 0.0
        for j in 0:n_cuts_per_ring-1
            a1 = θ0 + j*pitch + ligament_angle/2
            push!(arcs, arc_curve(r, a1, a1 + pitch - ligament_angle))
        end
    end
    _, outmap = occ.fragment([(2, disk)], [(1, a) for a in arcs])
    occ.synchronize()
    cut_curves = unique(Int[t for m in outmap[2:end] for (d, t) in m if d == 1])
    surfs = [t for (d, t) in gmsh.model.getEntities(2)]
    gmsh.model.addPhysicalGroup(2, surfs, -1, "canopy")
    cut_pg = gmsh.model.addPhysicalGroup(1, cut_curves, -1, "cuts")
    gmsh.model.mesh.embed(0, [c], 2, surfs[1])
    for s in surfs; gmsh.model.mesh.setRecombine(2, s); end
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.setOrder(2)
    # split the coincident nodes along the cuts into a zero-width slit
    gmsh.plugin.setNumber("Crack", "Dimension", 1)
    gmsh.plugin.setNumber("Crack", "PhysicalGroup", cut_pg)
    gmsh.plugin.run("Crack")
    etypes, _ = gmsh.model.mesh.getElements(2)
    @assert all(t -> t in (10, 16), etypes) "non-quad elements present: $etypes (10=Q9, 16=Q8), try subdivide=true"
    grid2D = togrid()
    gmsh.finalize()
    # a cut on the rim (r_outer=1) has nothing to split, and Crack leaves its nodes in no cell
    used = sort(unique(n for c in grid2D.cells for n in c.nodes)); id = Dict(used .=> eachindex(used))
    cells = [typeof(c)(map(n->id[n],c.nodes)) for c in grid2D.cells]
    grid2D = Grid(cells, grid2D.nodes[used]; facetsets=grid2D.facetsets)
    grid = FerriteShells.shell_grid(grid2D; map=n->(0.0, R*n.x[1], R*n.x[2]))
    addnodeset!(grid, "hub", x -> norm(x) < 0.6r_inner*R)
    return grid
end

function make_canopy(; R, E, ν, thk, ρ, T, kw...)
    grid = make_kirigami_grid(; R, kw...)

    # material model, interpolation space and quadrature rule
    mat = LinearElastic(E, ν, thk)
    ip = Lagrange{RefQuadrilateral,2}()
    qr = QuadratureRule{RefQuadrilateral}(3)
    scv = ShellCellValues(qr, ip, ip; mitc=MITC9)

    # degrees of freedom
    dh = DofHandler(grid)
    add!(dh, :u, ip^3); add!(dh, :θ, ip^2);
    close!(dh)

    # the hub is clamped to the payload
    dbc = ConstraintHandler(dh)
    add!(dbc, Dirichlet(:u, getnodeset(grid,"hub"), x->zero(x), [1,2,3]))
    add!(dbc, Dirichlet(:θ, getnodeset(grid,"hub"), x->zeros(2), [1,2]))
    close!(dbc)

    # allocate and assemble the mass matrix for the shell problem
    M = allocate_matrix(Ferrite.SparseMatrixCSC{T,Int}, dh)
    me = zeros(T, ndofs_per_cell(dh), ndofs_per_cell(dh))
    asm = start_assemble(M)
    for cell in CellIterator(dh)
        fill!(me, 0); reinit!(scv, cell)
        mass_matrix!(me, scv, ρ, mat)
        assemble!(asm, shelldofs(cell), me)
    end
    n = ndofs(dh)
    d,v,a = zeros(T,n), zeros(T,n), zeros(T,n)
    (u=(d,v,a), dh=dh, grid=grid, mat=mat, scv=scv, dbc=dbc, M=M,
     K=allocate_matrix(Ferrite.SparseMatrixCSC{T,Int}, dh), Kt=allocate_matrix(Ferrite.SparseMatrixCSC{T,Int}, dh),
     Fint=zeros(T,n), Fn=zeros(T,n))
end

function assemble_shell!(K, F, d, dh, scv, mat)
    T = eltype(K)
    n_e = ndofs_per_cell(dh)
    ke, re = zeros(T,n_e,n_e), zeros(T,n_e)
    fill!(F,0); assembler = start_assemble(K,F)
    for cell in CellIterator(dh)
        fill!(ke,0); fill!(re,0); reinit!(scv,cell)
        u_e = d[shelldofs(cell)]
        membrane_tangent_RM!(ke, scv, u_e, mat); bending_tangent_RM!(ke, scv, u_e, mat)
        membrane_residuals_RM!(re, scv, u_e, mat); bending_residuals_RM!(re, scv, u_e, mat)
        assemble!(assembler, shelldofs(cell), ke, re)
    end
end
# the internal force alone, ~5x cheaper than with the tangent
function assemble_shell!(F, d, dh, scv, mat)
    re = zeros(eltype(F),ndofs_per_cell(dh))
    fill!(F,0)
    for cell in CellIterator(dh)
        fill!(re,0); reinit!(scv,cell)
        u_e = d[shelldofs(cell)]
        membrane_residuals_RM!(re, scv, u_e, mat); bending_residuals_RM!(re, scv, u_e, mat)
        assemble!(F, shelldofs(cell), re)
    end
end

# The flow is solved in the frame of the hub, which falls along -x at speed W, so the inflow
# is W(t) along +x. WaterLily adds dW/dt to the momentum through `accelerate!`.
falling(W,Ẇ,t₀) = (i,x,t) -> i==1 ? W + Ẇ*(t-t₀) : zero(t)

import WaterLily: sim_step!
# structural half of the partition: one HHT-α step, by modified Newton on the displacement,
# the tangent of the step's first sub-iteration is factored into `hht` and reused.
# The hub frame accelerates, so the canopy carries -Me(g-Ẇ), and Ẇ comes from the momentum of
# payload and canopy: m Ẇ = m g - F + eᵀMü, with the added mass mₐ moved to the left as in
# free_fall.jl, since the flow already returns -mₐ Ẇ for the Ẇ it was stepped with
function structure!(sim, fsi, Δt, hht; α=-0.1, maxiter=25, tol=1e-6)
    (; u, dh, scv, mat, dbc, M, K, Kt, Fint, Fn) = sim.struc
    d,v,a = u
    fsi.f_ext[fsi.node_dofs] .= sim.forces
    T = eltype(d)
    α = T(α); β,γ = T((1-α)^2/4), T(0.5-α)
    (; m, mₐ, g, Me) = fsi
    F = sum(@view sim.forces[1,:]); Ẇ₀ = fsi.fall[].Ẇ
    dn,vn,an = copy(d), copy(v), copy(a)
    if isnothing(hht[])
        assemble_shell!(K, Fn, dn, dh, scv, mat)
        Kt.nzval .= M.nzval./(β*Δt^2) .+ (1+α).*K.nzval # M, K and Kt share the dh sparsity
        Ferrite.apply!(Kt, dbc) # apply! is ambiguous with WaterLily
        hht[] = lu(Kt)
    end
    Fint .= Fn
    R0 = zero(T); Rp = T(Inf); converged = false; Ẇ = Ẇ₀
    for it in 1:maxiter
        it > 1 && assemble_shell!(Fint, d, dh, scv, mat)
        aⁿ = (d .- dn .- Δt.*vn .- Δt^2*(T(0.5)-β).*an) ./ (β*Δt^2)
        Ẇ = (m*g - F + mₐ*Ẇ₀ + dot(Me,aⁿ))/(m+mₐ)
        R = M*aⁿ .+ (1+α).*Fint .- α.*Fn .- fsi.f_ext .+ (g-Ẇ).*Me
        apply_zero!(R, dbc)
        it == 1 && (R0 = norm(R))
        if norm(R) < max(tol, tol*R0)
            converged = true; break
        end
        # the step-start tangent stalls once the ligaments bend far, refactor it where we are
        if norm(R) > Rp/2
            assemble_shell!(K, Fint, d, dh, scv, mat)
            Kt.nzval .= M.nzval./(β*Δt^2) .+ (1+α).*K.nzval
            Ferrite.apply!(Kt, dbc)
            hht[] = lu(Kt); fsi.refactor[] += 1
        end
        Rp = norm(R)
        Δd = -(hht[] \ R)
        apply_zero!(Δd, dbc)
        d .+= Δd
    end
    converged || @warn "HHT Newton did not converge" R0 maxiter
    a .= (d .- dn .- Δt.*vn .- Δt^2*(T(0.5)-β).*an) ./ (β*Δt^2)
    v .= vn .+ Δt.*((1-γ).*an .+ γ.*a)
    fsi.Ẇ[] = Ẇ
    sim.pnts .= d[fsi.node_dofs]
end

# The pressure inside the canopy is unconstrained and drifts, so we wipe it before sampling
function wipe_interior_p!(sim)
    measure_sdf!(sim.flow.σ,sim.body,sum(sim.flow.Δt);fastd²=16)
    @inside sim.flow.p[I] = ifelse(sim.flow.σ[I]<0,zero(eltype(sim.flow.p)),sim.flow.p[I])
end

function fluid!(sim,fsi,δt)
    sim.body = WaterLilyMeshBodies.update!(sim.body,fsi.faces,fsi.shell_pts(sim.pnts),fsi.shell_vel(sim.struc.u[2][fsi.node_dofs]))
    sim_step!(sim;remeasure=true)
    wipe_interior_p!(sim)
    interface_forces!(sim,fsi.sf,fsi.grid,fsi.entities)
end

# one coupled step, then the fall is advanced with the Ẇ the converged structure found, and
# the next step's inflow ramps from W at that rate
function sim_step!(sim::CoupledSimulation,fsi::NamedTuple;atol=1e-4,ftol=0.0,rtol=0.0,
                   maxiter=25,reuse=true,Δt_max=0.5)
    hht = Ref{Any}(nothing) # this step's tangent factorisation, built by its first sub-iteration
    δt = sim.flow.Δt[end]
    nit = CoupledSimulations.sim_step!(sim,(s,δt)->structure!(s,fsi,δt,hht),(s,δt)->fluid!(s,fsi,δt);
                                       atol,ftol,rtol,maxiter,reuse)
    sim.flow.Δt[end] = min(sim.flow.Δt[end],Δt_max)
    (; W, X) = fsi.fall[]; Ẇ = fsi.Ẇ[]
    T = eltype(sim.flow.p)
    fsi.fall[] = (W=W+δt*Ẇ, Ẇ, X=X-δt*(W+δt*Ẇ/2))
    sim.sim.flow = WaterLily.setproperties(sim.flow;uBC=falling(T(W+δt*Ẇ),T(Ẇ),T(WaterLily.time(sim.flow))))
    return nit
end

# The canopy radius is R cells and the domain 8R x 4R x 4R with the hub at 2R, the Biot-Savart
# BCs make the wake and the lateral faces free, so it can sit close. Following
# free_fall.jl the total mass is m = 1.5ρf R³ and g = U²/R. The canopy is given by μ = ρs·h/ρf·R,
# h/R and the Cauchy number Ca = ρf U² R³/D, D the bending stiffness; the payload is the rest of m.
function make_sim(R=32; x0=2.0, m=1.5, μ=0.2, hR=0.02, Ca=50.0, ν=0.3, U=1.0, ρf=1.0, Re=1e4,
                  relax=0.5, maxCol=8, h=0.05, Ts=Float64, T=Float32, backend=Array, kw...)

    println("Using backend: ",backend,", flow eltype: ",T,", structure eltype: ",Ts)
    thk = hR*R; ρ = μ*ρf*R/thk; E = 12(1-ν^2)*ρf*U^2*R^3/(Ca*thk^3)
    struc = make_canopy(;R,E,ν,thk,ρ,T=Ts,h,kw...)
    grid,dh = struc.grid,struc.dh
    nn = getnnodes(grid)
    node_dofs = WaterLilyMeshBodies.nodal_dofs(dh)
    e = zeros(Ts,ndofs(dh)); e[node_dofs[1,:]] .= 1; Me = struc.M*e
    ms = dot(e,Me); m = m*ρf*R^3; mₐ = 8/3*ρf*R^3 # a flat disk's added mass
    println("  R = ",R," cells   ",getncells(grid)," Q9 cells   ",nn," nodes   canopy/total mass = ",
            round(ms/m,sigdigits=3),"   Eh/ρf·U²·R = ",round(E*thk/(ρf*U^2*R),sigdigits=4))
    @assert ms < m "the canopy alone is heavier than m"

    # the canopy is built about the fall axis, X0 centres it in the domain
    dims = round.(Int,(8R,4R,4R)); cen = dims[2]/2
    faces = WaterLilyMeshBodies.wetfaces(grid) |> backend
    X0 = T[nd.x[d] for d in 1:3, nd in grid.nodes] .+ T[x0*R,cen,cen]
    shell_pts(disp) = backend(X0 .+ T.(disp))
    shell_vel(vel) = backend(T.(vel))
    canopy = MeshBody(grid; map=(x,t)->x, boundary=false, half_thk=T(2.0), scale=T(1), mem=backend)
    canopy = NarrowBand(WaterLilyMeshBodies.update!(canopy,faces,shell_pts(zeros(Ts,3,nn)),0), dims; mem=backend)

    # released from rest, the first step already accelerates as the coupled step would
    g = U^2/R; Ẇ = m*g/(m+mₐ)
    sim = CoupledSimulation(dims,falling(T(0),T(Ẇ),T(0)),R; struc, body=canopy,
                            U=T(U), ν=T(U*2R/Re), T, mem=backend, relax=T(relax),
                            pois_ctor=flow->BiotSavartPoisson(flow;mem=backend),
                            maxCol, Nint=nn)

    r = [norm(nd.x) for nd in grid.nodes]
    fsi = (; node_dofs, faces, shell_pts, shell_vel, sf=SurfaceForces(canopy.body), grid,
             entities=WaterLilyMeshBodies.wetentities(grid), f_ext=zeros(Ts,ndofs(dh)),
             m, mₐ, g, Me, Ẇ=Ref(Ẇ), refactor=Ref(0), fall=Ref((W=0.0,Ẇ,X=0.0)),
             rim=findall(>(0.97R),r), R, cen)
    return sim, fsi
end

# mean rim deflection along the fall axis over R, positive when the canopy cups into the flow
rim(sim,fsi) = sum(sim.struc.u[1][fsi.node_dofs[1,fsi.rim]])/length(fsi.rim)/fsi.R
# drag coefficient on the fall speed and the undeformed disk area
Cd(sim,fsi) = (W=fsi.fall[].W; W>0 ? 2sum(@view sim.forces[1,:])/(W^2*π*fsi.R^2) : 0.0)

function ω_LU!(buf,a)
    @inside a.flow.σ[I] = WaterLily.ω_mag(I,a.flow.u)*a.L/a.U
    copyto!(buf,@view a.flow.σ[inside(a.flow.σ)])
end

function body_mesh(body)
    tris = Array(body.mesh)
    GeometryBasics.Mesh([Point3f(t[:,j]) for t in tris for j in 1:3],
                        [TriangleFace(3i-2,3i-1,3i) for i in eachindex(tris)])
end

# the canopy radius in cells sets the whole resolution
R = 80
sim,fsi = make_sim(R;backend=CuArray)
coupling_logger("kirigami")

GLMakie.activate!(visible=false)
fig = Figure(size=(1200,700),figure_padding=10)
_,ax = viz!(sim; fig, f=ω_LU!, verbose=false, body=false,
            colormap=:linear_blue_95_50_c20_n256, colorrange=(2.0,20.0), algorithm=:mip,
            hidedecorations=true, azimuth=-π/2+0.3, elevation=π/8)
canopy = Observable(body_mesh(sim.body.body))
mesh!(ax, canopy; color=:white)

# fall for t_end convective times R/U
video = "kirigami-R$R.mp4"
t_end = 20.0
data = NTuple{7,Float64}[]
@time GLMakie.record(fig,video;framerate=30,compression=5) do io
    for tᵢ in range(0,t_end;step=t_end/400)
        while sim_time(sim) < tᵢ
            nit = sim_step!(sim,fsi)
            (; W, Ẇ, X) = fsi.fall[]
            push!(data,(sim_time(sim),W,Ẇ,X,Cd(sim,fsi),rim(sim,fsi),nit))
        end
        println("t=$(round(sim_time(sim),digits=2)), Δt=$(round(sim.flow.Δt[end],digits=2)), ",
                "W=$(round(fsi.fall[].W,digits=3)), rim=$(round(rim(sim,fsi),digits=3)), refactors=$(fsi.refactor[])")
        viz_step!(fig,sim,sim_time(sim)); canopy[] = body_mesh(sim.body.body)
        GLMakie.recordframe!(io)
    end
end
println("Video saved to ",abspath(video))
jldsave("kirigami-R$R.jld2"; t=getindex.(data,1), W=getindex.(data,2), Ẇ=getindex.(data,3),
        X=getindex.(data,4), Cd=getindex.(data,5), rim=getindex.(data,6), nit=getindex.(data,7))
