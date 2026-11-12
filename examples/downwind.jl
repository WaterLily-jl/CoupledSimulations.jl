using WaterLily,LinearAlgebra
using WaterLilyMeshBodies,FerriteShells,CoupledSimulations
using FerriteGmsh,JLD2,CUDA,BiotSavartBCs
using GLMakie,GeometryBasics
import WaterLily: sim_step!

# The kite alone from the yacht's sail plan, in mm. Surfaces 1-3 are the kite's body, head and
# foot panels and 4 is the main; the panels share their seam nodes, merged into one shell
function kite_grid(file; drop=[(2,4)])
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal",0)
    gmsh.open(file); gmsh.model.removeEntities(drop,true)
    gmsh.model.mesh.removeDuplicateNodes()
    tags,x,_ = gmsh.model.mesh.getNodes()
    etypes,_,en = gmsh.model.mesh.getElements(2)
    gmsh.finalize()
    @assert etypes == [2] "kite_grid expects 3-node triangles only, got $etypes"
    used = sort(unique(en[1])); id = Dict(used .=> eachindex(used))
    X = Dict(tags .=> eachcol(reshape(x,3,:)))
    nodes = [Node(Ferrite.Vec{3}(Tuple(1e-3X[t]))) for t in used]
    Grid([Ferrite.Triangle(Tuple(id[t] for t in tri)) for tri in Iterators.partition(en[1],3)], nodes)
end

# the head, tack and clew: the three sharpest turns of the boundary loop
function corners(grid)
    X = [n.x for n in grid.nodes]
    edges = Dict{Tuple{Int,Int},Int}()
    for c in grid.cells, (a,b) in ((1,2),(2,3),(3,1))
        e = minmax(c.nodes[a],c.nodes[b]); edges[e] = get(edges,e,0)+1
    end
    nb = Dict{Int,Vector{Int}}()
    for ((a,b),n) in edges
        n==1 && (push!(get!(nb,a,Int[]),b); push!(get!(nb,b,Int[]),a))
    end
    @assert all(length(v)==2 for v in values(nb)) "the kite's boundary is not a single loop"
    turn(i) = dot(normalize(X[nb[i][1]]-X[i]),normalize(X[nb[i][2]]-X[i])) # cos of the inner angle
    partialsort(collect(keys(nb)),1:3;by=turn,rev=true)
end

# apparent wind in the boat frame (x forward, y to port, z up): the true wind's power-law
# profile from TWA on port tack, the kite set to starboard, less the boat speed
function apparent(z; TWS, TWA, Vs, α, zref)
    U = TWS*(abs(z)/zref)^α
    -U*cosd(TWA)-Vs, -U*sind(TWA)
end

# the cloth: linear triangles, pinned at the corners
function make_kite(grid; E, ν, thk, ρ, T)
    addnodeset!(grid, "corners", Set(corners(grid)))
    # no tension field: its wrinkling relaxation leaves a stress-free start with no tangent and
    # the Newton diverges, so the cloth carries some compression here
    mat = LinearElastic(E, ν, thk)
    ip = Lagrange{RefTriangle,1}()
    qr = QuadratureRule{RefTriangle}(2)
    scv = ShellCellValues(qr, ip, ip)

    # degrees of freedom
    dh = DofHandler(grid)
    add!(dh, :u, ip^3); add!(dh, :θ, ip^2);
    close!(dh)

    # pinned: the corners keep their place and are free to turn
    dbc = ConstraintHandler(dh)
    add!(dbc, Dirichlet(:u, getnodeset(grid,"corners"), x->zero(x), [1,2,3]))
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

# zero while the kite is held, then ramped in over t_ramp
load_factor(fsi,t) = t < fsi.t_hold ? zero(t) : min(one(t),(t-fsi.t_hold)/fsi.t_ramp)

# structural half of the partition: one HHT-α step, by modified Newton on the displacement,
# the tangent of the step's first sub-iteration is factored into `hht` and reused, and
# refactored where we are if it stalls (the tension field changes as the cloth wrinkles)
function structure!(sim, fsi, Δt, hht; α=-0.1, maxiter=25, tol=1e-6)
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
    R0 = zero(T); Rp = T(Inf); converged = false
    for it in 1:maxiter
        it > 1 && assemble_shell!(Fint, d, dh, scv, mat)
        aⁿ = (d .- dn .- Δt.*vn .- Δt^2*(T(0.5)-β).*an) ./ (β*Δt^2)
        R = M*aⁿ .+ (1+α).*Fint .- α.*Fn .- fsi.f_ext
        apply_zero!(R, dbc)
        it == 1 && (R0 = norm(R))
        if norm(R) < max(tol, tol*R0)
            converged = true; break
        end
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
    sim.pnts .= d[fsi.node_dofs]
end

# The pressure inside the body is unconstrained and drifts, so we wipe it before sampling
function wipe_interior_p!(sim)
    measure_sdf!(sim.flow.σ,sim.body,sum(sim.flow.Δt);fastd²=16)
    @inside sim.flow.p[I] = ifelse(sim.flow.σ[I]<0,zero(eltype(sim.flow.p)),sim.flow.p[I])
end

# fluid half: displacement and velocity in, surface load out
function fluid!(sim,fsi,δt)
    sim.body = WaterLilyMeshBodies.update!(sim.body,fsi.faces,fsi.shell_pts(sim.pnts),fsi.shell_vel(sim.struc.u[2][fsi.node_dofs]))
    sim_step!(sim;remeasure=true)
    wipe_interior_p!(sim)
    interface_forces!(sim,fsi.sf,fsi.grid,fsi.entities)
end

# the rigid kite while it is held (t_hold=Inf is the static case), then the coupled step
function sim_step!(sim::CoupledSimulation,fsi::NamedTuple;atol=1e-4,ftol=0.0,rtol=0.0,
                   maxiter=25,reuse=true)
    if sim_time(sim) < fsi.t_hold
        sim_step!(sim;remeasure=false)
        wipe_interior_p!(sim)
        interface_forces!(sim,fsi.sf,fsi.grid,fsi.entities); return 0
    end
    hht = Ref{Any}(nothing) # this step's tangent factorisation, built by its first sub-iteration
    CoupledSimulations.sim_step!(sim,(s,δt)->structure!(s,fsi,δt,hht),(s,δt)->fluid!(s,fsi,δt);
                                 atol,ftol,rtol,maxiter,reuse)
end

# force coefficients on ½ρA_w²S in the boat frame: drive, side and vertical
coeffs(sim,fsi) = fsi.R'*vec(sum(sim.forces,dims=2))./(fsi.S/2)

# L is the kite's head height h in cells, the length scale and the profile's reference height.
# U=1 is the apparent wind A at the head, along +x: the domain is turned to it, and the wind
# twists away below. With Vs=TWS (a fast yacht) AWA(h)=TWA/2, so TWA=110° gives the 55° of the
# AC33 wind tunnel tests (Viola et al. 2014, Ocean Eng. 90). The flow only sees TWS/Vs, the
# cloth also sees TWS through the dynamic pressure.
# The cloth is a best estimate for 0.75 oz spinnaker nylon: ms = 40 g/m² with coating and
# seams, 50 μm thick and E·t ≈ 50 kN/m (E = 1 GPa). In the flow's units (ρ=1, U=1, h=L) it
# is set by μ = ms/ρₐh and Ca = ρₐA²h/E·t, and t keeps its share of h, which sets the bending.
# μ ≈ 0.005 is a heavy added mass: with maxCol=8 the IQN stalls at the cap once the load is in,
# 30 secant pairs converge it (7 it/step at full load, L=64)
function make_sim(L=64; mesh=joinpath(homedir(),"Workspace/WaterLilyPreCICE/meshes/sail/kite_main.msh"),
                  TWS=6.0, TWA=110.0, Vs=6.0, α=0.1, Re=1e5, half_thk=2.0, ρₐ=1.225,
                  ms=0.040, Et=5e4, thk=50e-6, νs=0.3, t_hold=4.0, t_ramp=2.0,
                  relax=0.5, maxCol=30, Ts=Float64, T=Float32, backend=Array)

    grid = kite_grid(mesh); nn = getnnodes(grid)
    X = reduce(hcat,[collect(n.x) for n in grid.nodes])
    h = maximum(X[3,:])
    ax,ay = apparent(h; TWS, TWA, Vs, α, zref=h); A = hypot(ax,ay); φ = atan(ay,ax)
    R = [cos(φ) sin(φ) 0; -sin(φ) cos(φ) 0; 0 0 1] # boat to domain frame
    AWA(z) = (u=apparent(z; TWS, TWA, Vs, α, zref=h); round(atand(-u[2],-u[1]),digits=1))
    println("head h = ",round(h,digits=3)," m   AWS(h) = ",round(A,digits=2)," m/s   AWA(h) = ",
            AWA(h),"°   AWA(h/4) = ",AWA(h/4),"°")

    # the kite centred in a 3L×2L×1.5L domain whose floor z=0 is the sea, a symmetry plane
    dims = (3L,2L,3L÷2)
    Xg = (L/h).*(R*X); c = (maximum(Xg,dims=2).+minimum(Xg,dims=2))./2
    Xg .+= [L-c[1], L-c[2], 0]
    @assert all(0 .< minimum(Xg,dims=2)) && all(maximum(Xg,dims=2) .< dims) "kite outside the domain"
    S = sum(c->norm(cross(Xg[:,c.nodes[2]]-Xg[:,c.nodes[1]],Xg[:,c.nodes[3]]-Xg[:,c.nodes[1]]))/2,grid.cells)
    println("  L = ",L," cells   S = ",round(S*(h/L)^2,digits=3)," m²   dims = ",dims)

    # the twisted profile as the domain BC, even in z for the ghosts below the sea. The Biot-Savart
    # BCs act on the perturbation from it, which is an Euler solution over the slip floor
    tw,vs,ct,st,cφ,sφ,a,Lz = T(TWS/A),T(Vs/A),T(cosd(TWA)),T(sind(TWA)),T(cos(φ)),T(sin(φ)),T(α),T(L)
    function uBC(i,x,t)
        Ut = tw*(abs(x[3])/Lz)^a
        ux,uy = -Ut*ct-vs, -Ut*st
        i==1 ? cφ*ux+sφ*uy : i==2 ? cφ*uy-sφ*ux : zero(Ut)
    end

    # the cloth in the flow's units, on the kite placed in the domain
    μ, Ca = ms/(ρₐ*h), ρₐ*A^2*h/Et
    thk_g = thk/h*L
    struc = make_kite(Grid(grid.cells,[Node(Ferrite.Vec{3}(Tuple(x))) for x in eachcol(Xg)]);
                      E=L/(Ca*thk_g), ν=νs, thk=thk_g, ρ=μ*L/thk_g, T=Ts)
    grid,dh = struc.grid,struc.dh
    node_dofs = WaterLilyMeshBodies.nodal_dofs(dh)
    println("  μ = ms/ρₐh = ",round(μ,sigdigits=3),"   Ca = ρₐA²h/E·t = ",round(Ca,sigdigits=3),
            "   corners at z/h = ",round.(sort(Xg[3,collect(getnodeset(grid,"corners"))])./L,digits=3))

    # the body is the triangulated shell, `faces` gathers the (3,nn) nodal positions onto its
    # triangles in the order `facet_loads` expects back
    faces = WaterLilyMeshBodies.wetfaces(grid) |> backend
    X0 = T.(Xg)
    shell_pts(disp) = backend(X0 .+ T.(disp))
    shell_vel(vel) = backend(T.(vel))
    body = MeshBody(grid; map=(x,t)->x, boundary=false, half_thk=T(half_thk), scale=T(1), mem=backend)
    body = NarrowBand(WaterLilyMeshBodies.update!(body,faces,shell_pts(zeros(Ts,3,nn)),0), dims; mem=backend)
    sim = CoupledSimulation(dims,uBC,L; struc, body, U=one(T), ν=T(L/Re), T, mem=backend,
                            relax=T(relax), maxCol, Nint=nn,
                            pois_ctor=flow->BiotSavartPoisson(flow;symmetry=(-3,),mem=backend))

    fsi = (; node_dofs, faces, shell_pts, shell_vel, sf=SurfaceForces(body.body), grid,
             entities=WaterLilyMeshBodies.wetentities(grid), f_ext=zeros(Ts,ndofs(dh)),
             t_hold=Ts(t_hold), t_ramp=Ts(t_ramp), refactor=Ref(0), R, S, ub=copy(sim.flow.u))
    return sim, fsi
end

# largest displacement of the cloth over h
δmax(sim,fsi) = maximum(norm,eachcol(sim.pnts))/sim.L

# vorticity of the perturbation from the profile, made dimensionless with L/U
function ω′_LU!(buf,a,ub)
    @inside a.flow.σ[I] = √sum(abs2,WaterLily.ω(I,a.flow.u)-WaterLily.ω(I,ub))*a.L/a.U
    copyto!(buf,@view a.flow.σ[inside(a.flow.σ)])
end

# the body drawn from its own triangles (the mid-surface) in grid coordinates
function body_mesh(body)
    tris = Array(body.mesh)
    GeometryBasics.Mesh([Point3f(t[:,j]) for t in tris for j in 1:3],
                        [TriangleFace(3i-2,3i-1,3i) for i in eachindex(tris)])
end

# the kite held rigid for t_hold while the flow develops, then released over t_ramp
L = 128 # the rigid kite at 64 runs to t=25 in 2 min, flexible in 17; 176 is the largest that fits an 11 GB card with the video
sim,fsi = make_sim(L;backend=CuArray)
coupling_logger("downwind")

# render offscreen, see flag.jl for the X server this needs
GLMakie.activate!(visible=false)
fig = Figure(size=(1200,800),figure_padding=10)
_,ax = viz!(sim; fig, f=(buf,a)->ω′_LU!(buf,a,fsi.ub), verbose=false, body=false,
            colormap=:linear_blue_95_50_c20_n256, colorrange=(8.0,50.0), algorithm=:mip,
            hidedecorations=true, azimuth=-3π/4, elevation=π/6)
kite = Observable(body_mesh(sim.body.body))
mesh!(ax, kite; color=:white)

# solve
video = "downwind-fsi-L$L.mp4"
data = Tuple{Float64,Float64,Float64,Float64,Float64,Int}[]
@time GLMakie.record(fig,video;framerate=30,compression=5) do io
    for tᵢ in range(25/750,25;length=750)
        while sim_time(sim) < tᵢ
            nit = sim_step!(sim,fsi)
            (sim.flow.Δt[end]==0 || !isfinite(sim.flow.Δt[end])) && error("diverged at t=$(sim_time(sim))")
            push!(data,(sim_time(sim),coeffs(sim,fsi)...,δmax(sim,fsi),nit))
        end
        println("t=$(round(sim_time(sim),digits=2)), Δt=$(round(sim.flow.Δt[end],digits=2)), C=",
                round.(data[end][2:4],digits=3),", δ/h=",round(data[end][5],digits=4),", nit=",data[end][6],
                ", refactors=",fsi.refactor[])
        viz_step!(fig,sim,sim_time(sim)); kite[] = body_mesh(sim.body.body)
        GLMakie.recordframe!(io)
    end
end
println("Video saved to ",abspath(video))
jldsave("downwind-fsi-L$L.jld2"; t=getindex.(data,1), Cx=getindex.(data,2), Cy=getindex.(data,3),
        Cz=getindex.(data,4), δ=getindex.(data,5), nit=getindex.(data,6))
