using WaterLily,LinearAlgebra
using WaterLilyMeshBodies,FerriteShells,CoupledSimulations
using JLD2,CUDA
using GLMakie,GeometryBasics

# three leaflets on a (ξ,η) ∈ [0,3]×[0,1] grid, η=0 the attachment and η=1 the free edge.
# The attachment is U-shaped on the wall, from x0 at the belly to x0+Hc at the commissures.
# The free edge sits at x0+H and runs straight from each commissure to the centre, so the
# valve starts closed, with neighbouring free edges coapting along the three radial lines.
# g>0 pulls the centre point back along each leaflet's bisector, opening a gap of g there.
function make_leaflets(;R, x0, Hc, H, g, nu, nv, E, ν, thk, ρ, T)
    @assert iseven(nu) "the free edge kinks at the centre, which needs a node at mid-leaflet"
    grid2D = Ferrite.generate_grid(Ferrite.Quadrilateral, (3nu,nv), Ferrite.Vec{2}((0.0,0.0)), Ferrite.Vec{2}((3.0,1.0)))
    # attached along the bottom and both commissures of each leaflet
    addfacetset!(grid2D, "clamped", x -> x[2] ≈ 0 || abs(x[1]-round(x[1])) < 1e-8)
    e(φ) = [cos(φ), sin(φ)]
    function leaflet(n)
        ξ,η = n.x; k = min(floor(Int,ξ),2); u = ξ-k; φ0 = 2π*k/3
        A = R*e(φ0+2π*u/3); xa = x0 + Hc*(1-sin(π*u))
        O = g/2/sin(π/3)*e(φ0+π/3)
        F = u < 0.5 ? (1-2u)*R*e(φ0) + 2u*O : (2u-1)*R*e(φ0+2π/3) + (2-2u)*O
        (xa + (x0+H-xa)*η, ((1-η)*A + η*F)...)
    end
    grid = FerriteShells.shell_grid(grid2D; map=leaflet)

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
# structural half of the partition: one HHT-α step, by modified Newton on the displacement,
# the tangent of the step's first sub-iteration is factored into `hht` and reused
function structure!(sim, fsi, Δt, hht; α=-0.1, maxiter=15, tol=1e-6)
    (; u, dh, scv, mat, dbc, M, K, Kt, Fint, Fn) = sim.struc
    d,v,a = u
    fsi.f_ext[fsi.node_dofs] .= sim.forces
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

# The pressure inside the leaflets and the pipe wall is unconstrained and drifts, so we wipe it
function wipe_interior_p!(sim)
    measure_sdf!(sim.flow.σ,sim.body,sum(sim.flow.Δt);fastd²=16)
    @inside sim.flow.p[I] = ifelse(sim.flow.σ[I]<0,zero(eltype(sim.flow.p)),sim.flow.p[I])
end

# fluid half: displacement in, surface load out. The body is pipe ∪ valve, update! only moves
# the valve, and the load is sampled on the valve alone, after the wipe as the leaflets'
# samplers reach into the pipe wall. The wall moves at the step's mean velocity, differenced in
# Ts: at the structure's vⁿ⁺¹ the light leaflets diverge from the first step
function fluid!(sim,fsi,δt)
    sim.body = WaterLilyMeshBodies.update!(sim.body,fsi.faces,fsi.shell_pts(sim.pnts),fsi.shell_vel((sim.pnts .- fsi.x_n)./δt))
    sim_step!(sim;remeasure=true)
    wipe_interior_p!(sim)
    interface_forces!(sim.body.b,sim,fsi.sf,fsi.grid,fsi.entities)
end

# Δt is capped: with the flow near rest only the viscous limit binds (Δt≈6), and against the
# closed valve that step diverges, as does Δt_max=1 at L=32
function sim_step!(sim::CoupledSimulation,fsi::NamedTuple;atol=5e-3,ftol=0.0,rtol=1e-1,
                   maxiter=25,reuse=true,Δt_max=0.5)
    hht = Ref{Any}(nothing) # this step's tangent factorisation, built by its first sub-iteration
    fsi.x_n .= sim.pnts # where the step starts
    nit = CoupledSimulations.sim_step!(sim,(s,δt)->structure!(s,fsi,δt,hht),(s,δt)->fluid!(s,fsi,δt);
                                       atol,ftol,rtol,maxiter,reuse)
    sim.flow.Δt[end] = min(sim.flow.Δt[end],Δt_max); return nit
end

# systolic inflow, a half-sine of the bulk velocity over T_sys convective times then nothing,
# with a blunt (r/R)^8 profile as the developing inflow is, scaled to that bulk velocity
function systole(R::T, cen::T, U::T, L::T, T_sys::T; n=8) where T
    Ub(t) = t < T_sys*L/U ? U*sin(π*t*U/(L*T_sys)) : zero(t)
    k = T((n+2)/n)
    (i,x,t) -> i==1 ? k*Ub(t)*max(zero(t), 1-(hypot(x[2]-cen,x[3]-cen)/R)^n) : zero(t)
end

# idealised aortic root: a pipe of radius R that bulges by a cosine bump, from R at xs to
# (1+a)R at mid-length and back to R at xs+ls, the sinus downstream of the valve. A body of
# revolution, its sdf divided by √(1+r'²) to stay a distance on the bump's flanks. Returns the
# sdf and the wall radius r(x)
function aortic_root(R::T, cen::T, xs::T, ls::T, a::T) where T
    s(x) = clamp((x-xs)/ls, zero(T), one(T))
    r(x) = R*(1 + a*(1-cos(T(2π)*s(x)))/2)
    dr(x) = R*a*T(π)/ls*sin(T(2π)*s(x))
    (x,t) -> (r(x[1]) - hypot(x[2]-cen,x[3]-cen))/√(1+dr(x[1])^2), r
end

# the pipe diameter is L cells, the sinus (1+sinus)L, and the domain 6L x ((1+sinus)L+16)². The
# sinus starts at the free edge, x0+H, as the commissures are clamped on the wall up to there,
# and is ls long. Geometry in units of L:
# attachment belly at x0, commissures at x0+Hc, free edge at x0+H. The structure is given
# by physical ratios: ρs/ρf, h/L and E/ρf·U², ie. ~1, 0.5mm/25mm, 2MPa/(1060kg/m³·1m²/s²).
# ρs/ρf=1 diverges in a few steps whatever relax or Δt, the added mass is ~50x the leaflet's
function make_sim(L=32; x0=1.0, Hc=0.4, H=0.6, g=0.0, sinus=0.4, ls=1.0, nu=12, nv=8, ρs=10.0, hL=0.02, Es=1900.0,
                  ν=0.45, U=1.0, ρf=1.0, Re=1000, T_sys=12.0, relax=0.5, maxCol=8,
                  Ts=Float64, T=Float32, backend=Array)

    println("Using backend: ",backend,", flow eltype: ",T,", structure eltype: ",Ts)
    R = L/2; nc = round(Int,(1+sinus)*L)+16; cen = nc/2
    thk = hL*L; ρ = ρs*ρf; E = Es*ρf*U^2
    println("  L = ",L," cells   h = ",round(thk,sigdigits=3)," cells   μ = ρs·h/ρf·L = ",ρs*hL,
            "   E·h/ρf·U²·L = ",round(Es*hL,sigdigits=4),"   K_B = ",round(Es*hL^3/12(1-ν^2),sigdigits=4))

    struc = make_leaflets(;R,x0=x0*L,Hc=Hc*L,H=H*L,g,nu,nv,E,ν,thk,ρ,T=Ts)
    grid,dh = struc.grid,struc.dh
    nn = getnnodes(grid)
    node_dofs = WaterLilyMeshBodies.nodal_dofs(dh)

    # the leaflets are built about the pipe axis, X0 centres them in the domain
    faces = WaterLilyMeshBodies.wetfaces(grid) |> backend
    X0 = T[nd.x[d] for d in 1:3, nd in grid.nodes] .+ T[0,cen,cen]
    shell_pts(disp) = backend(X0 .+ T.(disp))
    shell_vel(vel) = backend(T.(vel))
    valve = MeshBody(grid; map=(x,t)->x, boundary=false, half_thk=T(2.0), scale=T(1), mem=backend)
    Lg = round(Int,L)
    valve = NarrowBand(WaterLilyMeshBodies.update!(valve,faces,shell_pts(zeros(Ts,3,nn)),0), (6Lg,nc,nc); mem=backend)
    root,rw = aortic_root(T.((R,cen,(x0+H)*L,ls*L,sinus))...)
    pipe = AutoBody(root)

    sim = CoupledSimulation((6Lg,nc,nc),systole(T.((R,cen,U,L,T_sys))...),Lg; struc, body=pipe ∪ valve,
                            U=T(U), ν=T(U*L/Re), T, mem=backend, exitBC=true, relax=T(relax),
                            maxCol, Nint=nn)

    fsi = (; node_dofs, faces, shell_pts, shell_vel, sf=SurfaceForces(valve.body), grid,
             entities=WaterLilyMeshBodies.wetentities(grid), f_ext=zeros(Ts,ndofs(dh)), x_n=zeros(Ts,3,nn),
             edge=findall(nd->nd.x[1] ≈ (x0+H)*L, grid.nodes), # free edge nodes, in ξ order
             R, rw, cen, up=round(Int,(x0-0.5)*L), dn=round(Int,(x0+H+ls+0.5)*L))
    return sim, fsi
end

# geometric orifice area over the lumen area: the free edges, in ξ order, close a polygon
# in the cross-section (shoelace), 0 when the valve is closed
function goa(sim,fsi)
    d,ids,nodes = sim.struc.u[1],fsi.node_dofs,sim.struc.grid.nodes
    y = [nodes[n].x[2]+d[ids[2,n]] for n in fsi.edge]; z = [nodes[n].x[3]+d[ids[3,n]] for n in fsi.edge]
    abs(sum(y.*circshift(z,-1) .- circshift(y,-1).*z))/2/(π*fsi.R^2)
end

# transvalvular pressure drop over ½ρU², from cross-section means on the pipe core, downstream
# past the sinus
function Δp(sim,fsi)
    c,w = round(Int,fsi.cen)+1, round(Int,fsi.R/2)
    p̄(i) = sum(@view sim.flow.p[i,c-w:c+w,c-w:c+w])/(2w+1)^2
    2(p̄(fsi.up)-p̄(fsi.dn))/sim.U^2
end

# vorticity magnitude made dimensionless with L/U, kept off the wall's own boundary layer, rw(x)
# the wall radius
function ω_LU!(buf,a,rw,cen)
    @inside a.flow.σ[I] = hypot(loc(0,I)[2]-cen,loc(0,I)[3]-cen) < rw(loc(0,I)[1])-4 ? WaterLily.ω_mag(I,a.flow.u)*a.L/a.U : 0f0
    copyto!(buf,@view a.flow.σ[inside(a.flow.σ)])
end

function body_mesh(body)
    tris = Array(body.mesh)
    GeometryBasics.Mesh([Point3f(t[:,j]) for t in tris for j in 1:3],
                        [TriangleFace(3i-2,3i-1,3i) for i in eachindex(tris)])
end

# the pipe diameter in cells sets the whole resolution
L = 128
sim,fsi = make_sim(L;nu=24,nv=16,backend=CuArray)
coupling_logger("valve")

GLMakie.activate!(visible=false)
fig = Figure(size=(1200,600),figure_padding=10)
_,ax = viz!(sim; fig, f=(buf,a)->ω_LU!(buf,a,fsi.rw,fsi.cen), verbose=false, body=false,
            colormap=:linear_blue_95_50_c20_n256, colorrange=(4.0,40.0), algorithm=:mip,
            hidedecorations=true, azimuth=-π/2+0.3, elevation=π/8)
leaflets = Observable(body_mesh(sim.body.b.body))
mesh!(ax, leaflets; color=:white)

# solve one systole
video = "valve-L$L.mp4"
T_sys = 12.0
data = NTuple{5,Float64}[]
@time GLMakie.record(fig,video;framerate=30,compression=5) do io
    for tᵢ in range(0,T_sys;step=T_sys/360)
        while sim_time(sim) < tᵢ
            nit = sim_step!(sim,fsi)
            push!(data,(sim_time(sim),goa(sim,fsi),nit,norm(sim.forces),Δp(sim,fsi)))
        end
        println("t=$(round(sim_time(sim),digits=2)), Δt=$(round(sim.flow.Δt[end],digits=2)), goa=$(round(goa(sim,fsi),digits=3))")
        viz_step!(fig,sim,sim_time(sim)); leaflets[] = body_mesh(sim.body.b.body)
        GLMakie.recordframe!(io)
    end
end
println("Video saved to ",abspath(video))
jldsave("valve-L$L.jld2"; t=getindex.(data,1), goa=getindex.(data,2), nit=getindex.(data,3),
                      fnorm=getindex.(data,4), dp=getindex.(data,5))
