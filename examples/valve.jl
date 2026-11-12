using WaterLily,LinearAlgebra
using WaterLilyMeshBodies,FerriteShells,CoupledSimulations
using JLD2,CUDA,WriteVTK,StaticArrays
using GLMakie,GeometryBasics,Meshing # Meshing: the λ₂ isosurface

# Holzapfel–Gasser–Ogden leaflet, incompressible (Hyperelastic enforces det C = 1), as
# W = c10(I₁-3) + k1/2k2 Σᵢ (exp(k2⟨I₄ᵢ-1⟩²) - 1), I₄ᵢ = aᵢ·C·aᵢ, fibres in tension only.
# FerriteShells hands W the Cartesian C, so the two reference fibre directions aᵢ are held
# per cell, and `cell` must point at the cell being assembled. The tension switch ⟨E⟩ is
# smoothed over ε, (E+√(E²+ε²))/2: a sharp switch jumps the tangent by k1 at E=0, and the HHT
# Newton then 2-cycles at ~1e-4 R0 on any fibre sitting there (from t≈0.9 every other step, L=64)
struct HGO{T}
    c10::T; k1::T; k2::T; ε::T
    a::Vector{NTuple{2,Ferrite.Vec{3,T}}}
    cell::Base.RefValue{Int}
end
function (w::HGO)(C)
    W = w.c10*(tr(C) - 3)
    for a in w.a[w.cell[]]
        E = a ⋅ C ⋅ a - 1; E₊ = (E + sqrt(E^2 + w.ε^2))/2
        W += w.k1/2w.k2*(exp(w.k2*E₊^2) - 1)
    end
    W
end
# fibres at ±β from the circumferential direction (along ξ, commissure to commissure), in the
# plane of each reference cell. Ferrite quads number their nodes anticlockwise from (-1,-1).
function fibres(grid, β)
    map(grid.cells) do cell
        x = [Ferrite.Vec{3}(Tuple(grid.nodes[i].x)) for i in cell.nodes]
        e₁ = normalize(x[2]-x[1] + x[3]-x[4]); n = normalize(e₁ × (x[4]-x[1] + x[3]-x[2]))
        e₂ = n × e₁
        (cosd(β)*e₁ + sind(β)*e₂, cosd(β)*e₁ - sind(β)*e₂)
    end
end

# three leaflets on a (ξ,η) ∈ [0,3]×[0,1] grid, η=0 the attachment and η=1 the free edge.
# The attachment is U-shaped on the wall, from x0 at the belly to x0+Hc at the commissures.
# The free edge sits at x0+H and runs straight from each commissure to the centre, so the
# valve starts closed, with neighbouring free edges coapting along the three radial lines.
# g>0 pulls the centre point back along each leaflet's bisector, opening a gap of g there.
# The corner at the centre is rounded by a circular fillet tangent to both radial lines `fillet`
# cells from the centre (0: sharp), radius r = fillet·tan60°. It pulls the apex back by
# r(1/sin60°-1) ≈ 0.15r, so the closed valve has a hole of ~1 cell at the centre for
# fillet=4, inside the shell's 2-cell half-thickness. Nodes are packed towards mid-leaflet
# (spacing × ~0.25 over ~±2fillet) so the arc spans several elements: at L=128, nu=24 the 60°
# kink becomes ≤16° turns, 1.5-cell spacing at the apex, 6.4 at the commissures (5.3 uniform).
function make_leaflets(;R, x0, Hc, H, g, fillet, nu, nv, c10, k1, k2, β, thk, ρ, T)
    @assert iseven(nu) "the free edge needs a node at mid-leaflet, the apex of the fillet"
    grid2D = Ferrite.generate_grid(Ferrite.Quadrilateral, (3nu,nv), Ferrite.Vec{2}((0.0,0.0)), Ferrite.Vec{2}((3.0,1.0)))
    # attached along the bottom and both commissures of each leaflet
    addfacetset!(grid2D, "clamped", x -> x[2] ≈ 0 || abs(x[1]-round(x[1])) < 1e-8)
    e(φ) = [cos(φ), sin(φ)]
    # node grading: uniform v ↦ u with du/dv ∝ 1 - a·exp(-((v-½)/b)²), symmetric about ½
    a,b = fillet > 0 ? (0.8, min(2fillet/R, 0.15)) : (0.0, 1.0)
    vs = range(0,1,length=4097); w = @. 1 - a*exp(-((vs-0.5)/b)^2)
    us = [0; cumsum((w[1:end-1] .+ w[2:end])/2)]; us ./= us[end]
    grade(v) = (j = clamp(floor(Int,v*4096),0,4095); θ = v*4096-j; (1-θ)*us[j+1] + θ*us[j+2])
    # free edge, commissure C₁ → centre O → commissure C₂, filleted, by arc length from the apex
    function free_edge(u, C₁, C₂, O)
        σ = abs(2u-1); C = u < 0.5 ? C₁ : C₂
        fillet > 0 || return O + σ*(C-O)
        d₁,d₂ = normalize(C₁-O),normalize(C₂-O); θ = acos(clamp(d₁'d₂,-1,1))
        r = fillet*tan(θ/2); b̂ = normalize(d₁+d₂); Cc = O + b̂*fillet/cos(θ/2)
        arc = r*(π-θ)/2; ℓ = arc + norm(C-O) - fillet; λ = σ*ℓ
        d = u < 0.5 ? d₁ : d₂; τ = normalize(d - (d'b̂)*b̂)
        λ < arc ? Cc + r*(-cos(λ/r)*b̂ + sin(λ/r)*τ) : O + (fillet + λ - arc)*d
    end
    function leaflet(n)
        ξ,η = n.x; k = min(floor(Int,ξ),2); u = grade(ξ-k); φ0 = 2π*k/3
        A = R*e(φ0+2π*u/3); xa = x0 + Hc*(1-sin(π*u))
        O = g/2/sin(π/3)*e(φ0+π/3)
        F = free_edge(u, R*e(φ0), R*e(φ0+2π/3), O)
        (xa + (x0+H-xa)*η, ((1-η)*A + η*F)...)
    end
    grid = FerriteShells.shell_grid(grid2D; map=leaflet)

    # material model, interpolation space and quadrature rule
    mat = Hyperelastic(HGO(T(c10), T(k1), T(k2), T(1e-3), fibres(grid, β), Ref(1)), T(thk))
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
        fill!(ke,0); fill!(re,0); reinit!(scv,cell); mat.W.cell[] = cellid(cell)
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
        fill!(re,0); reinit!(scv,cell); mat.W.cell[] = cellid(cell)
        u_e = d[shelldofs(cell)]
        membrane_residuals_RM!(re, scv, u_e, mat); bending_residuals_RM!(re, scv, u_e, mat)
        assemble!(F, shelldofs(cell), re)
    end
end

import WaterLily: sim_step!
# structural half of the partition: one HHT-α step, by modified Newton on the displacement,
# the tangent of the step's first sub-iteration is factored into `hht` and reused. The HGO
# tangent is approximate and the fibre switch changes it, so an iteration that cuts ‖R‖ by less
# than `ρ` refactors the tangent at the current d, kept for the rest of the step
function structure!(sim, fsi, Δt, hht; α=-0.1, maxiter=15, tol=1e-6, ρ=0.5)
    (; u, dh, scv, mat, dbc, M, K, Kt, Fint, Fn) = sim.struc
    d,v,a = u
    fsi.f_ext[fsi.node_dofs] .= sim.forces
    T = eltype(d)
    α = T(α); β,γ = T((1-α)^2/4), T(0.5-α)
    dn,vn,an = copy(d), copy(v), copy(a)
    cM,cK = 1/(β*Δt^2), 1+α
    function factor!(F, x) # tangent and internal force at x
        assemble_shell!(K, F, x, dh, scv, mat)
        Kt.nzval .= cM.*M.nzval .+ cK.*K.nzval # M, K and Kt share the dh sparsity
        Ferrite.apply!(Kt, dbc) # apply! is ambiguous with WaterLily
        hht[] = lu(Kt)
    end
    isnothing(hht[]) && factor!(Fn, dn)
    Fint .= Fn
    R0 = r = zero(T); converged = false; nit = 0; nref = 0
    for it in 1:maxiter
        nit = it
        it > 1 && assemble_shell!(Fint, d, dh, scv, mat)
        aⁿ = (d .- dn .- Δt.*vn .- Δt^2*(T(0.5)-β).*an) ./ (β*Δt^2)
        R = M*aⁿ .+ (1+α).*Fint .- α.*Fn .- fsi.f_ext
        apply_zero!(R, dbc)
        r, rₚ = norm(R), r
        it == 1 && (R0 = r)
        if r < max(tol, tol*R0)
            converged = true; break
        end
        it > 1 && r > ρ*rₚ && (factor!(Fint, d); nref += 1)
        Δd = -(hht[] \ R)
        apply_zero!(Δd, dbc)
        d .+= Δd
    end
    converged || (@warn "HHT Newton did not converge" R0 maxiter; fsi.diag[:hht_fail] += 1)
    fsi.diag[:hht_it] = nit; fsi.diag[:hht_R0] = R0; fsi.diag[:hht_R] = r; fsi.diag[:hht_ref] = nref
    fsi.diag[:hht_max] = max(fsi.diag[:hht_max],nit)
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
    sim_step!(sim;remeasure=true,udf=fsi.udf)
    wipe_interior_p!(sim)
    interface_forces!(sim.body.b,sim,fsi.sf,fsi.grid,fsi.entities)
    sublog(sim,fsi,δt)
end

# one line per sub-iteration, to valve-L*-sub.csv: what the structure did with the load it was
# given (Newton iterations, its start residual), how far the wall moved over the step and how fast
# that makes it, the load the flow returned, and the clearance between leaflets and pipe wall
function sublog(sim,fsi,δt)
    d = fsi.diag; d[:sub] += 1
    io = d[:io]; io === devnull && return
    δ = maximum(sqrt.(sum(abs2,sim.pnts .- fsi.x_n;dims=1)))           # cells
    f = maximum(sqrt.(sum(abs2,sim.forces;dims=1)))
    p = maximum(sqrt.(sum(abs2,fsi.sf.pressure;dims=2)))                # on one triangle
    println(io,join((sim_time(sim),δt,d[:sub],d[:hht_it],d[:hht_ref],d[:hht_R0],d[:hht_R],δ,δ/δt/sim.U,f,norm(sim.forces),
                     p,clearance(sim,fsi)),", "))
end

# the smallest gap, in cells, between a leaflet node and the pipe wall, over the nodes that start
# more than 2 cells off it (the attachment is on the wall)
function clearance(sim,fsi)
    d,ids,nodes = sim.struc.u[1],fsi.node_dofs,fsi.grid.nodes
    minimum(fsi.away; init=Inf) do n
        x = nodes[n].x .+ (d[ids[1,n]],d[ids[2,n]],d[ids[3,n]])
        fsi.rw(x...) - hypot(x[2],x[3])
    end
end

# Δt is capped: with the flow near rest only the viscous limit binds (Δt≈6), and the opening
# leaflets need it small. rtol=0: at ρs/ρf=1 the relative floor rides a growing start residual and
# accepts a diverging opening (r₂ to 1, Inf at t=1.3, L=32); with rtol=0 those steps cap and keep
# their best sub-iterate. ρs/ρf=1, L=32: rtol=0 and Δt_max=0.25 run systole at 5.66 it/step
function sim_step!(sim::CoupledSimulation,fsi::NamedTuple;atol=5e-3,ftol=0.0,rtol=0.0,
                   maxiter=25,reuse=true,Δt_max=0.15)
    hht = Ref{Any}(nothing) # this step's tangent factorisation, built by its first sub-iteration
    fsi.diag[:sub] = 0; fsi.diag[:hht_max] = 0
    fsi.x_n .= sim.pnts # where the step starts
    nit = CoupledSimulations.sim_step!(sim,(s,δt)->structure!(s,fsi,δt,hht),(s,δt)->fluid!(s,fsi,δt);
                                       atol,ftol,rtol,maxiter,reuse)
    sim.flow.Δt[end] = min(sim.flow.Δt[end],Δt_max); return nit
end

# Pressure-driven, as Bornemann et al. (JFM 2026): the domain is periodic in x and a uniform body
# force G = Δp/Lx imposes the mean pressure drop over one period, which the valve takes almost
# all of. The flow rate is an outcome. Δp is a half-sine of peak Δp₀ (over ½ρU²) across systole
function systole(Δp₀::T, U::T, L::T, Lx::T, T_sys::T) where T
    G(t) = (τ = t*U/L; τ < T_sys ? Δp₀*U^2/(2Lx)*sin(T(π)*τ/T_sys) : zero(t))
    G, (i,x,t) -> i==1 ? G(t) : zero(t)
end

# The fringe ahead of the periodic wrap (Nordström et al. 1999): over [x1,x2] relax u towards the
# blunt (r/R)^n profile carrying the current flux Q, lateral components to 0, so the jet doesn't
# re-enter the inlet. The target carries Q, so the fringe adds no net driving. A = the lumen
# area, from μ₀ on the slice is where Q is measured, set by make_sim
function fringe(R::T, cen::T, x1::Int, x2::Int, is::Int, λ::T; n=8) where T
    k = T((n+2)/n); A = Ref{T}(0)
    function f!(flow,u,t)
        Q = sum(@view u[is,:,:,1]); Ub = Q/A[]
        f = flow.f
        WaterLily.@loop f[Ii] -= λ*sin(T(π)*(loc(Ii,T)[1]-x1)/(x2-x1))^2*(u[Ii] -
            (last(Ii)==1 ? k*Ub*max(zero(T),1-(hypot(loc(Ii,T)[2]-cen,loc(Ii,T)[3]-cen)/R)^n) : zero(T))) over Ii ∈ CartesianIndices((x1+1:x2+1,axes(f,2),axes(f,3),1:3))
    end
    f!, A
end

# idealised aortic root: a pipe of radius R with three sinuses, one behind each leaflet, from
# its U-shaped attachment x0+Hc(1-sin πu) up to the sinotubular junction at xj, above the free
# edge x0+H. Upstream of the attachment the wall is the pipe, so the clamped edge stays on it;
# behind the leaflet it bulges by aR·sin(πu)·sin(πs), s along the sinus, deepest mid-lobe, 0 at
# the commissures. u ∈ [0,1] is the leaflets' own angular coordinate. The sdf r_w - r divided by
# the norm of the wall's slope, axial and tangential (central differences over one cell), to stay
# a distance on the bulge. Returns the sdf and the wall radius r_w(x,y,z), y,z off the axis.
# xj = x0+H, the junction level with the free edge, failed at L=32, ρs/ρf=1: the open free edge,
# carried past it, closes each sinus to within the BDIM kernels, the fluid trapped behind the
# leaflet stalls the coupling (5 capped steps in a row by t=3.8 at Re=3500, t=4.85 at Re=1000).
# 0.25 above the free edge runs systole at Re=1000
function aortic_root(R::T, cen::T, x0::T, Hc::T, xj::T, a::T) where T
    function rw(x,y,z)
        u = mod(atan(z,y),T(2π/3))*T(3/2π)
        xa = x0 + Hc*(1-sinpi(u)); s = (x-xa)/(xj-xa)
        R*(1 + (zero(T) < s < one(T) ? a*sinpi(u)*sinpi(s) : zero(T)))
    end
    function sdf(x,t)
        y,z = x[2]-cen,x[3]-cen; r = hypot(y,z)
        δ = one(T)/max(r,one(T)); c,sn = cos(δ),sin(δ)        # a one-cell arc
        rx = (rw(x[1]+1,y,z) - rw(x[1]-1,y,z))/2
        rφ = (rw(x[1],c*y-sn*z,sn*y+c*z) - rw(x[1],c*y+sn*z,-sn*y+c*z))/2
        (rw(x[1],y,z) - r)/√(1+rx^2+rφ^2)
    end
    sdf, rw
end

# the pipe diameter is L cells, the sinuses (1+sinus)L across at their deepest, and the domain
# 6L x ((1+sinus)L+16)², periodic in x with the fringe over its last lf·L. Geometry in units of L:
# attachment belly at x0, commissures at x0+Hc, free edge at x0+H, sinotubular junction stj
# above it. The structure is given by physical ratios: ρs/ρf and h/L, ie. ~1 and 0.5mm/25mm,
# and the HGO constants of Auricchio et al. 2014 (as used by Bornemann et al. JFM 2026) in Pa,
# scaled by P₀ = ρf·U² = 1060kg/m³·1m²/s². β is the angle of each fibre family to the
# circumferential direction, 60° between the two. Small-strain shear modulus 2c10 ≈ 40kPa,
# the fibres stiffen exponentially from there (k2), the old linear model had E = 2MPa.
# With L/U=25ms systole is 0.3s, and ½ρU²≈4mmHg, so Δp₀=5 is a peak gradient of ~20mmHg
function make_sim(L=32; x0=1.0, Hc=0.4, H=0.6, g=0.0, fillet=4.0, sinus=0.4, stj=0.25, nu=12, nv=8, ρs=10.0, hL=0.02,
                  c10=20.1e3, k1=54.62e3, k2=30.86, β=29.88, P₀=1060.0,
                  U=1.0, ρf=1.0, Re=1000, T_sys=12.0, Δp₀=5.0, lf=1.0, λf=0.5,
                  relax=0.5, maxCol=8,
                  Ts=Float64, T=Float32, backend=Array)

    println("Using backend: ",backend,", flow eltype: ",T,", structure eltype: ",Ts)
    R = L/2; nc = round(Int,(1+sinus)*L)+16; cen = nc/2
    thk = hL*L; ρ = ρs*ρf; c10,k1 = (c10,k1) .* (ρf*U^2/P₀)
    println("  L = ",L," cells   h = ",round(thk,sigdigits=3)," cells   μ = ρs·h/ρf·L = ",ρs*hL,
            "   c10/ρf·U² = ",round(c10,sigdigits=4),"   k1/ρf·U² = ",round(k1,sigdigits=4),"   k2 = ",k2,"   β = ",β,"°")

    struc = make_leaflets(;R,x0=x0*L,Hc=Hc*L,H=H*L,g,fillet,nu,nv,c10,k1,k2,β,thk,ρ,T=Ts)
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
    root,rw = aortic_root(T.((R,cen,x0*L,Hc*L,(x0+H+stj)*L,sinus))...)
    pipe = AutoBody(root)

    G,drive = systole(T.((Δp₀,U,L,6Lg,T_sys))...)
    x1 = round(Int,(6-lf)*L); is = round(Int,L/2) # fringe start, flux slice in the straight inlet
    udf,A = fringe(T.((R,cen))...,x1,6Lg,is,T(λf))
    sim = CoupledSimulation((6Lg,nc,nc),(0,0,0),Lg; struc, body=pipe ∪ valve, U=T(U), ν=T(U*L/Re),
                            g=drive, perdir=(1,), T, mem=backend, relax=T(relax), maxCol, Nint=nn)
    A[] = sum(@view sim.flow.μ₀[is,:,:,1])

    fsi = (; node_dofs, faces, shell_pts, shell_vel, sf=SurfaceForces(valve.body), grid,
             entities=WaterLilyMeshBodies.wetentities(grid), f_ext=zeros(Ts,ndofs(dh)), x_n=zeros(Ts,3,nn),
             edge=findall(nd->nd.x[1] ≈ (x0+H)*L, grid.nodes), # free edge nodes, in ξ order
             R, rw, cen, up=round(Int,(x0-0.5)*L), dn=round(Int,(x0+H+stj+1)*L), G, udf, is, A,
             away=findall(nd->rw(nd.x...)-hypot(nd.x[2],nd.x[3]) > 2, grid.nodes),
             diag=Dict{Symbol,Any}(:sub=>0,:hht_it=>0,:hht_R0=>0.0,:hht_R=>0.0,:hht_ref=>0,:hht_max=>0,:hht_fail=>0,:io=>devnull))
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
# past the sinus. p is periodic, the imposed mean gradient G is added back
function Δp(sim,fsi)
    c,w = round(Int,fsi.cen)+1, round(Int,fsi.R/2)
    p̄(i) = sum(@view sim.flow.p[i,c-w:c+w,c-w:c+w])/(2w+1)^2
    2(p̄(fsi.up)-p̄(fsi.dn)+fsi.G(WaterLily.time(sim.flow))*(fsi.dn-fsi.up))/sim.U^2
end

# bulk velocity in the straight inlet, over U
Ub(sim,fsi) = sum(@view sim.flow.u[fsi.is,:,:,1])/fsi.A[]/sim.U

# λ₂ in (U/L)² for the isosurface, more than 4 cells off pipe ∪ valve, whose own boundary layers
# otherwise show as staircased sheets. σ holds the distance until λ₂ overwrites it, cell by cell.
# Past √fastd² the mesh sdf returns √fastd² itself, so it must exceed the threshold
function λ₂_LU!(buf,a)
    measure_sdf!(a.flow.σ,a.body,sim_time(a);fastd²=25)
    @inside a.flow.σ[I] = a.flow.σ[I] > 4 ? WaterLily.λ₂(I,a.flow.u)*a.L^2/a.U^2 : 0f0
    copyto!(buf,@view a.flow.σ[inside(a.flow.σ)])
end

function body_mesh(body)
    tris = Array(body.mesh)
    GeometryBasics.Mesh([Point3f(t[:,j]) for t in tris for j in 1:3],
                        [TriangleFace(3i-2,3i-1,3i) for i in eachindex(tris)])
end

# the pipe diameter in cells sets the whole resolution. The drive is the T_sys systole, the run
# stops at t_end
L = 128
T_sys, t_end, dt_print = 12.0, 6.0, 0.05
sim,fsi = make_sim(L;nu=3L÷16,nv=L÷8,ρs=1.0,Re=3500,T_sys,backend=CuArray)
coupling_logger("valve-L$L")

# every dt_print, the flow (u, p, λ₂ in (U/L)², the distance to pipe ∪ valve) and the leaflet
# triangles with the load on each, as two vtk time series in vtk_data/. The load is one vector per
# triangle: an N×3 matrix is transposed by save! and, 3N being the point count (unshared
# vertices), written as one scalar per point
vtk_d(a) = (measure_sdf!(a.flow.σ,a.body,sim_time(a);fastd²=16); Array(a.flow.σ))
vtk_λ₂(a) = (@inside a.flow.σ[I] = WaterLily.λ₂(I,a.flow.u)*a.L^2/a.U^2; Array(a.flow.σ))
wr = vtkWriter("valve-L$L"; attrib=Dict("u"=>a->Array(a.flow.u),"p"=>a->Array(a.flow.p),"d"=>vtk_d,"λ₂"=>vtk_λ₂))
wr_shell = vtkWriter("valve-L$L-shell"; attrib=Dict("pressure"=>a->[SVector{3}(r) for r in eachrow(Array(fsi.sf.pressure))]))
save_vtk() = (save!(wr,sim); save!(wr_shell,sim.body,sim_time(sim)))

# Failure guards, both dump the state and stop: a stall (Δt below Δt_min for n_stall steps in a
# row; the full-cycle L=128 run sat at Δt=0.0033 for hours, writing nothing) and n_cap capped steps
# in a row (the ρs=1 L=128 run capped every step from t=7.07, accepting r₂ up to 36, while Δt
# bounced around Δt_min and kept resetting the stall count). Any error dumps the state too
const Δt_min, n_stall, n_cap, maxiter = 0.02, 200, 5, 25
stalled, capped = Ref(0), Ref(0)

# node positions in leaflet coordinates (axis along x, centre on the axis), 3×nnodes
nodal(d) = [n.x[k]+d[fsi.node_dofs[k,i]] for k in 1:3, (i,n) in pairs(fsi.grid.nodes)]

# the λ₂ = -10 isosurface and the leaflets
GLMakie.activate!(visible=false)
fig = Figure(size=(1200,600),figure_padding=10)
_,ax = viz!(sim; fig, f=λ₂_LU!, isomesh=-10, verbose=false, body=false,
            hidedecorations=true, azimuth=-π/2+0.3, elevation=π/8)
leaflets = Observable(body_mesh(sim.body.b.body))
mesh!(ax, leaflets; color=:white)

# solve to t_end, without contact between the leaflets: a frame and the leaflet nodes every
# dt_print/3, the vtk every dt_print, the time series so far every 36 frames, so a crash keeps
# them. Per step: the time series below, and the structural state of the last n_hist steps
# (d,v,a and the load), dumped on failure. Per sub-iteration: valve-L*-sub.csv, see `sublog`
video = "valve-L$L.mp4"
tf = range(0,t_end;step=dt_print/3)
data = NamedTuple[]
frames = Matrix{Float64}[]
const n_hist = 40
hist = NamedTuple[]
function save_data()
    isempty(data) && return
    cols = (; (k=>getproperty.(data,k) for k in keys(data[1]))...)
    jldsave("valve-L$L.jld2"; cols..., X=stack(frames), quads=[c.nodes for c in fsi.grid.cells],
            tf=collect(tf[1:length(frames)]), L, R=fsi.R, x0=1.0L, Hc=0.4L, H=0.6L, g=0.0)
end
function dump_state(why)
    @warn "dumping the state: $why"
    save_data(); save_vtk()
    jldsave("valve-L$L-fail.jld2"; why, hist=copy(hist), u=Array(sim.flow.u), p=Array(sim.flow.p),
            t=sim_time(sim), Δt=copy(sim.flow.Δt))
end
KE(sim) = (v = sim.struc.u[2]; dot(v,sim.struc.M*v)/2)
umax(sim) = maximum(abs,sim.flow.u)/sim.U
function step!(sim,fsi)
    nit = sim_step!(sim,fsi;maxiter)
    d,v,a = sim.struc.u
    push!(data,(t=sim_time(sim), goa=goa(sim,fsi), nit=nit, fnorm=norm(sim.forces), dp=Δp(sim,fsi),
                Ub=Ub(sim,fsi), Δt=Float64(sim.flow.Δt[end-1]), hht_max=fsi.diag[:hht_max],
                hht_fail=fsi.diag[:hht_fail], vmax=maximum(sqrt.(sum(abs2,v[fsi.node_dofs];dims=1)))/sim.U,
                dmax=maximum(abs,d), KE=KE(sim), umax=umax(sim), gap=clearance(sim,fsi)))
    push!(hist,(t=sim_time(sim), nit, d=copy(d), v=copy(v), a=copy(a), f=copy(sim.forces)))
    length(hist) > n_hist && popfirst!(hist)
    stalled[] = sim.flow.Δt[end] < Δt_min ? stalled[]+1 : 0
    capped[] = nit ≥ maxiter ? capped[]+1 : 0
    stalled[] ≥ n_stall && error("stalled: Δt=$(sim.flow.Δt[end]) < $Δt_min for $n_stall steps at t=$(sim_time(sim))")
    capped[] ≥ n_cap && error("$n_cap capped steps in a row at t=$(sim_time(sim))")
end

fsi.diag[:io] = open("valve-L$L-sub.csv","w")
println(fsi.diag[:io],"t, dt, sub, hht_it, hht_ref, hht_R0, hht_R, dmax, vwall, fmax, fnorm, ftri, gap")
try
    @time GLMakie.record(fig,video;framerate=30,compression=5) do io
        for (k,tᵢ) in enumerate(tf)
            while sim_time(sim) < tᵢ
                step!(sim,fsi)
            end
            flush(fsi.diag[:io])
            r = isempty(data) ? (t=0.0,Δt=0.0,nit=0,goa=0.0,Ub=0.0,dp=0.0,gap=NaN) : data[end]
            println("t=$(round(r.t,digits=2)), Δt=$(round(r.Δt,digits=3)), nit=$(r.nit), goa=$(round(r.goa,digits=3)), Ub=$(round(r.Ub,digits=3)), Δp=$(round(r.dp,digits=2)), gap=$(round(r.gap,digits=1))")
            flush(stdout)
            viz_step!(fig,sim,sim_time(sim)); leaflets[] = body_mesh(sim.body.b.body)
            GLMakie.recordframe!(io)
            push!(frames, nodal(sim.struc.u[1]))
            (k-1)%3==0 && save_vtk()
            (k-1)%36==0 && save_data()
        end
    end
catch e
    dump_state(sprint(showerror,e))
    rethrow()
finally
    close(fsi.diag[:io]); close(wr); close(wr_shell)
end
println("Video saved to ",abspath(video))
save_data()
