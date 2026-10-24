module WaterLilyMeshBodiesExt

using CoupledSimulations
import CoupledSimulations: store_body, revert_body, interface_forces!
import WaterLilyMeshBodies
import WaterLilyMeshBodies: MeshBody, NarrowBand

# `MeshBody.update!` mutates `.mesh`/`.velocity` in place, unlike `ParametricBody`'s
# wholesale-replaced NURBS control points, so the generic `AbstractBody` fallback
# (reference-only) never actually snapshots anything: `store_body` would alias the
# very arrays `update!` goes on to mutate. Copy them out explicitly instead.
store_body(body::MeshBody) = (copy(body.mesh),copy(body.velocity))
function revert_body(body::MeshBody, stored)
    mesh,velocity = stored
    body.velocity .= velocity
    WaterLilyMeshBodies.update!(body,mesh,0) # restores mesh and rebuilds the BVH
end
# a `NarrowBand` keeps its band cache: the reverted body is within a step's motion of it
store_body(body::NarrowBand) = store_body(body.body)
revert_body(body::NarrowBand, stored) = WaterLilyMeshBodies.WaterLilyNarrowBand.rewrap(body, revert_body(body.body, stored))

"""
    interface_forces!(sim, sf::SurfaceForces, grid...; kwargs...)

Sample the surface pressure into `sf` and write the load on the body into `sim.forces`: per
triangle (`3×ntriangles`) on its own, or as consistent nodal loads with a Ferrite `grid`
(and optionally its wet `entities`), through `WaterLilyMeshBodies.facet_loads`. `kwargs` go
to `surface_pressure!`. When the `MeshBody` is one part of a `SetBody`, eg. a valve in a pipe,
call `interface_forces!(meshbody, sim, sf, grid...)` with that part.
"""
function interface_forces!(body::MeshBody, sim, sf, grid...; kwargs...)
    WaterLilyMeshBodies.surface_pressure!(sf, sim; body, kwargs...)
    F = Array(sf.pressure)
    # MINUS: surface_pressure! returns ∮p·n dA, the force on the fluid, not on the body
    sim.forces .= .-(isempty(grid) ? permutedims(F) : WaterLilyMeshBodies.facet_loads(grid[1], F, grid[2:end]...))
end
interface_forces!(body::NarrowBand, sim, sf, grid...; kwargs...) = interface_forces!(body.body, sim, sf, grid...; kwargs...)

end
