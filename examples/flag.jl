using WaterLily,LinearAlgebra
using WaterLilyMeshBodies,FerriteShells,CoupledSimulations
using JLD2,CUDA,BiotSavartBCs
using GLMakie,GeometryBasics

# helper to make the shell subproblem
function make_shell(;L, AR, nx, ny, E, ν, thk, ρ, T)

    # generate the shell grid from the corner points
    corners = [Ferrite.Vec{2}((0.0,0.0)), Ferrite.Vec{2}((L,0.0)),
               Ferrite.Vec{2}((L,L/AR)), Ferrite.Vec{2}((0.0,L/AR))]
    grid = FerriteShells.shell_grid(Ferrite.generate_grid(Ferrite.Quadrilateral, (nx,ny), corners))

    # add a facet set for clamped boundary conditions
    addfacetset!(grid, "clamped", x -> x[1] ≈ 0)

    # material model, interpolation space and quadrature rule
    mat = LinearElastic(E, ν, thk)
    ip = Lagrange{RefQuadrilateral,1}()
    qr = QuadratureRule{RefQuadrilateral}(3)
    scv = ShellCellValues(qr, ip, ip; mitc=MITC4)

    # degrees of freedom
    dh = DofHandler(grid)
    add!(dh, :u, ip^3); add!(dh, :θ, ip^2);
    close!(dh)

    # Dirichlet boundary conditions for the clamped edges
    dbc = ConstraintHandler(dh)
    add!(dbc, Dirichlet(:u, getfacetset(dh.grid,"clamped"), x->zero(x), [1,2,3]))
    add!(dbc, Dirichlet(:θ, getfacetset(dh.grid,"clamped"), x->zeros(2), [1,2]))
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
    # return the assembled shell structure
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

import WaterLily: sim_step!
# zero while the structure is held, then ramped in over t_ramp
load_factor(fsi,t) = t < fsi.t_hold ? zero(t) : min(one(t),(t-fsi.t_hold)/fsi.t_ramp)

# structural half of the partition: one HHT-α step, by modified Newton on the displacement.
# Every sub-iteration of a time step starts from the same dn, so the first one assembles
# K(dn) and Fint(dn) and factors the tangent into `hht`, and the rest reuse them
function structure!(sim, fsi, Δt, hht; α=-0.1, maxiter=15, tol=1e-6)
    (; u, dh, scv, mat, dbc, M, K, Kt, Fint, Fn) = sim.struc
    d,v,a = u
    fsi.f_ext[fsi.node_dofs] .= load_factor(fsi,sim_time(sim)).*sim.forces
    T = eltype(d)
    α = T(α); β,γ = T((1-α)^2/4), T(0.5-α)
    dn,vn,an = copy(d), copy(v), copy(a)
    if isnothing(hht[])
        assemble_shell!(K, Fn, dn, dh, scv, mat)
        Kt.nzval .= M.nzval./(β*Δt^2) .+ (1+α).*K.nzval # M, K and Kt share the dh sparsity
        Ferrite.apply!(Kt, dbc) # apply! is ambiguous with WaterLily
        hht[] = lu(Kt)
    end
    Fint .= Fn
    R0 = zero(T); converged = false
    for it in 1:maxiter
        it > 1 && assemble_shell!(Fint, d, dh, scv, mat)
        aⁿ = (d .- dn .- Δt.*vn .- Δt^2*(T(0.5)-β).*an) ./ (β*Δt^2)
        R = M*aⁿ .+ (1+α).*Fint .- α.*Fn .- fsi.f_ext
        apply_zero!(R, dbc)
        it == 1 && (R0 = norm(R))
        if norm(R) < max(tol, tol*R0)
            converged = true; break
        end
        Δd = -(hht[] \ R)
        apply_zero!(Δd, dbc)
        d .+= Δd
    end
    converged || @warn "HHT Newton did not converge" R0 maxiter
    a .= (d .- dn .- Δt.*vn .- Δt^2*(T(0.5)-β).*an) ./ (β*Δt^2)
    v .= vn .+ Δt.*((1-γ).*an .+ γ.*a)
    sim.pnts .= d[fsi.node_dofs]
end

# fluid half: displacement in, surface load out
function fluid!(sim,fsi,δt)
    sim.body = WaterLilyMeshBodies.update!(sim.body,fsi.faces,fsi.shell_pts(sim.pnts),fsi.shell_vel(sim.struc.u[2][fsi.node_dofs]))
    sim_step!(sim;remeasure=true)
    # pressure jump across each triangle, integrated against the shape functions of its cell
    interface_forces!(sim,fsi.sf,fsi.grid,fsi.entities)
end

# The pressure inside the body is unconstrained and drifts, so we wipe it for readability.
function wipe_interior_p!(sim)
    measure_sdf!(sim.flow.σ,sim.body,sum(sim.flow.Δt);fastd²=16)
    @inside sim.flow.p[I] = ifelse(sim.flow.σ[I]<0,zero(eltype(sim.flow.p)),sim.flow.p[I])
end

# fluid only while the structure is held, then the coupled step
function sim_step!(sim::CoupledSimulation,fsi::NamedTuple;atol=1e-4,ftol=0.0,rtol=0.0,
                   maxiter=25,reuse=true)
    if sim_time(sim) < fsi.t_hold
        fluid!(sim,fsi,Float64(sim.flow.Δt[end])) # keeps a live force predictor
        wipe_interior_p!(sim); return 0
    end
    hht = Ref{Any}(nothing) # this step's tangent factorisation, built by its first sub-iteration
    nit = CoupledSimulations.sim_step!(sim,(s,δt)->structure!(s,fsi,δt,hht),(s,δt)->fluid!(s,fsi,δt);
                                       atol,ftol,rtol,maxiter,reuse)
    wipe_interior_p!(sim); return nit
end

# simulation construction function, parameterised by the dimensionless groups: μ and Ca are
# held while L changes, so a resolution study is a one-parameter change. amp0 is in units of
# L and t_hold/t_ramp in convective times, for the same reason
function make_sim(L=32; AR=1, nx=8, ny=8, μ=0.78125, Ca=64.0, thk=0.5, ν=0.0, U=1.0, ρf=1.0,
                  Re=500, amp0=6.25e-4, t_hold=1.25, t_ramp=1.25, relax=0.5, maxCol=8,
                  biot=false, Ts=Float64, T=Float32, backend=Array)

    println("Using backend: ",backend,", flow eltype: ",T,", structure eltype: ",Ts)

    # thk is a gauge freedom (only ρ·thk and E·thk³ enter, and the immersed thickness is
    # half_thk), so ρ and E carry the scaling: ρ ∝ L from μ, E ∝ L³ from Ca
    ms = μ*ρf*L                  # ρs·h, structural mass per unit area
    ρ  = ms/thk
    D  = ρf*U^2*L^3/(2Ca)        # bending stiffness per unit width
    E  = 12*(1-ν^2)*D/thk^3      # ν is POISSON's ratio here, not the viscosity
    println("  L = ",L," cells   ρ = ",round(ρ,sigdigits=6),"   E = ",round(E,sigdigits=6),
            "   D = ",round(D,sigdigits=6),"   ν_fluid = U·L/Re = ",round(U*L/Re,sigdigits=4))

    # Ts=Float64: the Float32 HHT Newton stalls at ~1% residual, above the coupling tolerance
    struc = make_shell(;L,AR,nx,ny,E,ν,thk,ρ,T=Ts)
    grid,dh = struc.grid,struc.dh
    nn = getnnodes(grid)
    node_dofs = WaterLilyMeshBodies.nodal_dofs(dh)

    # the body is the triangulated shell placed in the domain, `faces` gathers the (3,nn)
    # nodal positions onto its triangles in the order `facet_loads` expects back
    faces = WaterLilyMeshBodies.wetfaces(grid) |> backend
    X0 = T[nd.x[d] for d in 1:3, nd in grid.nodes] .+ T[L/2,L/2,L]
    shell_pts(disp) = backend(X0 .+ T.(disp))
    shell_vel(vel) = backend(T.(vel))

    # break the w≡0 symmetry before the body is built
    node_id(i,j,nx) = j*(nx+1) + i + 1
    for j in 0:ny, i in 0:nx
        struc.u[1][node_dofs[3,node_id(i,j,nx)]] = Ts(amp0*L*sin(π/2*(i/nx)))
    end
    d0 = struc.u[1][node_dofs]

    # seat the body on the seeded shape at rest, then band it
    Lg = round(Int,L); dims = (4Lg,2Lg,2Lg)
    body = MeshBody(grid; map=(x,t)->x, boundary=false, half_thk=T(2.0), scale=T(1), mem=backend)
    body = NarrowBand(WaterLilyMeshBodies.update!(body,faces,shell_pts(d0),0), dims; mem=backend)

    # Nint=nn sizes both halves of the coupling vector as (3,nn); a MeshBody has no interface
    # points of its own. The coupling eltype follows struc.u[1], ie. Ts.
    # Biot-Savart far field: the domain faces take the velocity the interior vorticity induces
    # there, so the walls stop reflecting back on a flag that spans half the domain width.
    # `pois_ctor` is exactly what `BiotSimulation` hands `Simulation`, and CoupledSimulation
    # forwards its kwargs there; leaving it out restores WaterLily's own default
    biotkw = biot ? (; pois_ctor=flow->BiotSavartPoisson(flow;mem=backend)) : (;)
    sim = CoupledSimulation(dims,(T(U),zero(T),zero(T)),Lg; struc, body, U=T(U),
                            ν=T(U*L/Re), T, mem=backend, relax=T(relax), maxCol, Nint=nn, biotkw...)
    sim.pnts .= d0 # structure! never runs during the hold, so seat pnts too

    # round-trip the similarity groups from the dimensional values the solvers were handed
    KB = D/(ρf*U^2*L^3)          # Connell & Yue bending rigidity
    Us = U*L*sqrt(ms/D)          # Eloy reduced velocity, = √(μ/K_B)
    println("  μ = ρs·h/ρf·L = ",round(ms/(ρf*L),sigdigits=4),"   M* = 1/μ = ",round(ρf*L/ms,sigdigits=4),
            "   K_B = ",round(KB,sigdigits=4),"   Ca = ",round(Ca,sigdigits=4),
            "   U* = ",round(Us,sigdigits=4)," (onset U*c ≈ 7.4-10)")
    ms < 0.4*ρf*L && @warn "ρs·h below the mode-1 added mass (≈1.07·ρf·L): the coupling loop will struggle" ρs_h=ms
    Us > 12  && @warn "U* far above onset: expect runaway, not a limit cycle" Us KB
    Us < 7.4 && @warn "U* below the H*=1 onset: the flag may stay flat" Us KB

    # everything CoupledSimulation has no field for. The accepted force and displacement are
    # sim.forces and sim.pnts, both (3,nn), which is what the coupling accelerates in place
    fsi = (; node_dofs, faces, shell_pts, shell_vel, sf=SurfaceForces(body.body), grid,
             entities=WaterLilyMeshBodies.wetentities(grid), f_ext=zeros(Ts,ndofs(dh)),
             t_hold=Ts(t_hold), t_ramp=Ts(t_ramp),
             tip=node_dofs[3,node_id(nx,ny÷2,nx)]) # trailing edge, mid-span
    return sim, fsi
end

# the volume-rendered scalar for the vorticity magnitude made dimensionless with L/U
function ω_LU!(buf,a)
    @inside a.flow.σ[I] = WaterLily.ω_mag(I,a.flow.u)*a.L/a.U
    copyto!(buf,@view a.flow.σ[inside(a.flow.σ)])
end

# the body drawn from its own triangles (the mid-surface) in grid coordinates, which is
# where viz! places the volume, rather than marching cubes on the sdf every frame
function body_mesh(body)
    tris = Array(body.mesh)
    GeometryBasics.Mesh([Point3f(t[:,j]) for t in tris for j in 1:3],
                        [TriangleFace(3i-2,3i-1,3i) for i in eachindex(tris)])
end

# simulation parameters. L is the chord in cells and sets the whole resolution (the domain is 4L x 2L x 2L)
sim,fsi = make_sim(64;backend=CuArray)

# lof the convergence
coupling_logger("flag")

# render offscreen, but GLMakie still needs a real X server for the GL context, eg.
#   DISPLAY=:0 XAUTHORITY=$(ls /run/user/$UID/.mutter-Xwaylandauth.*) julia --project=. flag_twoway.jl
# handing viz! our own Figure is also what stops it calling display()
GLMakie.activate!(visible=false)
fig = Figure(size=(1200,800),figure_padding=10)
_,ax = viz!(sim; fig, f=ω_LU!, verbose=false, body=false,
            colormap=:linear_blue_95_50_c20_n256, colorrange=(0.5,6.0), algorithm=:mip,
            hidedecorations=true, azimuth=-3π/4, elevation=π/6)
shell = Observable(body_mesh(sim.body.body))
mesh!(ax, shell; color=:white)

# solve
video = "flag-twoway.mp4"
data = Tuple{Float64,Float64,Int,Float64}[]
@time GLMakie.record(fig,video;framerate=30,compression=5) do io
    for tᵢ in range(0,75;step=75/400)
        while sim_time(sim) < tᵢ
            nit = sim_step!(sim,fsi)
            push!(data,(sim_time(sim),sim.struc.u[1][fsi.tip],nit,norm(sim.forces)))
        end
        println("t=$(round(sim_time(sim),digits=2)), Δt=$(round(sim.flow.Δt[end],digits=2))")
        # make the viz
        viz_step!(fig,sim,sim_time(sim)); shell[] = body_mesh(sim.body.body)
        GLMakie.recordframe!(io)
    end
end
println("Video saved to ",abspath(video))
jldsave("flag-twoway.jld2"; t=first.(data), w=getindex.(data,2), nit=getindex.(data,3),
                            fnorm=last.(data))
