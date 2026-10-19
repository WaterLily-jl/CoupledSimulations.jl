using WaterLily,InterfaceAdvection,LinearAlgebra
using WaterLilyMeshBodies,Ferrite
using JLD2,CUDA
using GLMakie,GeometryBasics

# The plate of plate.jl, 20-node hexes, thk along x, W across and H high, with the first
# element layer buried zb below the floor
function make_plate_grid(; thk, W, H, nt=2, nw=8, nh=8, zb=2.0)
    grid = generate_grid(SerendipityQuadraticHexahedron, (nt,nw,nh+1), Ferrite.Vec{3}((0.0,-W/2,0.0)), Ferrite.Vec{3}((thk,W/2,nh+1.0)))
    transform_coordinates!(grid, x -> Ferrite.Vec{3}((x[1], x[2], x[3] < 1 ? zb*(x[3]-1) : (x[3]-1)*H/nh)))
    return grid
end

# A 3D dam break on a static plate in a closed tank, all walls slip. The plate is L high, L wide
# and L/8 thick, its front face 4L from the back wall of a 6L x 2L x 3L tank. The water column
# is 2L long and 2L high over the full width, and g = U²/L.
function make_sim(L=32; Re=1e4, λρ=1e-3, λμ=1e-2, U=1.0, T=Float32, backend=Array)
    dims = (6L,2L,3L)
    grid = make_plate_grid(; thk=L/8, W=L, H=L)
    faces = WaterLilyMeshBodies.wetfaces(grid) |> backend
    X = T[nd.x[d] for d in 1:3, nd in grid.nodes] .+ T[4L,L,0]
    plate = MeshBody(grid; map=(x,t)->x, boundary=true, size=dims, scale=T(1), mem=backend)
    plate = WaterLilyMeshBodies.update!(plate,faces,backend(X),0)
    # the flood-fill cache is seeded where the grid was built, at the origin, and its warm start
    # never un-reaches a cell, so the core of the plate would stay outside: reseed it in place
    t₀, map = zero(T), plate.map
    WaterLilyMeshBodies.outside!(plate.cache[2], plate.bvh, x->map(x,t₀))

    g = T(U^2/L)
    gravity(i,x,t) = i==3 ? -g : zero(t)
    column(x) = max(x[1]-2L, x[3]-2L)
    sim = TwoPhaseSimulation(dims, (zero(T),zero(T),zero(T)), L; T, U=T(U), ν=T(U*L/Re), g=gravity,
                             λμ=T(λμ), λρ=T(λρ), InterfaceSDF=column, body=plate, mem=backend, perdir=())

    # the body is static, so its interior is fixed, beyond the BDIM kernel half-width
    measure_sdf!(sim.flow.σ, plate, zero(T); fastd²=16)
    inbody = sim.flow.σ .< -1
    println("  L = ",L,"   ",dims,"   interior cells beyond the kernel: ",sum(inbody))
    return sim, (; sf=SurfaceForces(plate), inbody, V0=sum(sim.intf.f[inside(sim.intf.f)]), L)
end

# The pressure inside the plate is unconstrained and drifts, so we wipe it before sampling
function wipe_interior_p!(sim)
    measure_sdf!(sim.flow.σ,sim.body,sum(sim.flow.Δt);fastd²=16)
    @inside sim.flow.p[I] = ifelse(sim.flow.σ[I]<0,zero(eltype(sim.flow.p)),sim.flow.p[I])
end

# load on the plate (minus ∮p n dA) over ρ_water U² L², water volume drift, and the water
# fraction and peak velocity in the plate's interior, which BDIM should keep at zero
function diagnostics(sim,d)
    wipe_interior_p!(sim)
    WaterLilyMeshBodies.surface_pressure!(d.sf, sim)
    F = -sum(Array(d.sf.pressure), dims=1)[:]/d.L^2
    f = sim.intf.f
    V = sum(f[inside(f)])
    (F..., (V-d.V0)/d.V0, sum(f .* d.inbody)/sum(d.inbody), maximum(abs.(sim.flow.u) .* d.inbody))
end

# water volume fraction for the iso-surface
water!(buf,sim) = copyto!(buf, @view sim.intf.f[inside(sim.intf.f)])

function body_mesh(body)
    tris = Array(body.mesh)
    GeometryBasics.Mesh([Point3f(t[:,j]) for t in tris for j in 1:3],
                        [TriangleFace(3i-2,3i-1,3i) for i in eachindex(tris)])
end

L = 32
sim,d = make_sim(L; backend=CuArray)

GLMakie.activate!(visible=false)
fig = Figure(size=(1200,700),figure_padding=10)
_,ax = viz!(sim; fig, f=water!, verbose=false, body=false, algorithm=:iso, isovalue=0.5, isorange=0.1,
            colormap=[RGBf(0.35,0.55,0.8)], hidedecorations=true, azimuth=-π/2-0.6, elevation=π/7)
mesh!(ax, body_mesh(sim.body); color=:white)

video = "dambreak-L$L.mp4"
t_end = 8.0
data = NTuple{7,Float64}[]
@time GLMakie.record(fig,video;framerate=30,compression=5) do io
    for tᵢ in range(t_end/400,t_end;step=t_end/400)
        while sim_time(sim) < tᵢ
            sim_step!(sim)
            push!(data,(sim_time(sim),diagnostics(sim,d)...))
        end
        (t,Fx,Fy,Fz,dV,Vin,uin) = data[end]
        println("t=$(round(t,digits=2)), Δt=$(round(sim.flow.Δt[end],digits=3)), Fx=$(round(Fx,digits=3)), ",
                "ΔV/V0=$(round(dV,sigdigits=2)), f_in=$(round(Vin,sigdigits=3)), |u|_in=$(round(uin,sigdigits=3))")
        flush(stdout)
        viz_step!(fig,sim,sim_time(sim))
        GLMakie.recordframe!(io)
    end
end
println("Video saved to ",abspath(video))
jldsave("dambreak-L$L.jld2"; t=getindex.(data,1), Fx=getindex.(data,2), Fy=getindex.(data,3), Fz=getindex.(data,4),
        dV=getindex.(data,5), Vin=getindex.(data,6), uin=getindex.(data,7))
