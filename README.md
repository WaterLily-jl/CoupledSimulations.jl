# CoupledSimulations.jl

## Overview

Partitioned, implicitly-coupled fluid-structure interaction on top of
[WaterLily.jl](https://github.com/WaterLily-jl/WaterLily.jl). Each time step sub-iterates
between a structural solver of your choice and the flow until the interface displacement and
force agree, accelerated by IQN-ILS quasi-Newton (preCICE's scheme, with secant reuse across
time steps) or by constant relaxation. The structural solver is not part of the package: you
hand it in through two callbacks.

Bodies from [ParametricBodies.jl](https://github.com/WaterLily-jl/ParametricBodies.jl) and
[WaterLilyMeshBodies.jl](https://github.com/marinlauber/WaterLilyMeshBodies.jl) work out of the
box through package extensions, which load when you load those packages.

## Usage

```julia
using CoupledSimulations

# `struc` is your structural state; all the coupling needs is `struc.u = (d, v, a)`
sim = CoupledSimulation((4L,2L,2L), (U,0,0), L; body, struc, Nint, mem=CuArray)

# the partition: both exchange data through the interface arrays `sim.pnts` and `sim.forces`
function structure!(sim, δt)   # sim.forces -> advance the structure -> sim.pnts
    ...
end
function fluid!(sim, δt)       # sim.pnts -> move the body, sim_step!(sim) -> sim.forces
    ...
end

coupling_logger("my-case")     # optional, see Logging
while sim_time(sim) < 10
    sim_step!(sim, structure!, fluid!; atol=5e-3, rtol=3e-1, maxiter=25)
end
```

`sim_step!` checkpoints the flow, the structure and the body, then repeats `structure!`,
`fluid!` and `update!(sim.cpl, sim.pnts, sim.forces)` until the coupling converges, reverting
the whole state after every rejected sub-iteration. It returns the number of sub-iterations.
`CoupledSimulation` takes WaterLily's `Simulation` arguments, plus:

| kwarg | default | |
|---|---|---|
| `struc` | required | structural state exposing `u = (d, v, a)`, checkpointed by `store!`/`revert!` |
| `QuasiNewton` | `true` | IQN-ILS, or `false` for constant relaxation |
| `relax`, `maxCol` | `0.1`, `10` | initial relaxation, and the number of secant pairs IQN keeps |
| `Nint` | `100` | number of interface points, when the body does not define them (see below) |
| `Tc` | `eltype(struc.u[1])` | precision of the interface and of the checkpoints |

## Logging

`coupling_logger("name")` writes the pressure solver to `name.log`, exactly as
`WaterLily.logger` does, and the coupling to `name_coupling.log`, one line per sub-iteration:

```
t, Δt, iter, r₂, ‖r‖, floor, converged
```

Warnings, such as a step that hits `maxiter`, still go to the console.

## Coupling your own body or solver

Anything case-specific goes in the two callbacks. The package only needs to know how to undo
a rejected sub-iteration, and the hooks for that dispatch on the body type. To support your
own body, extend them:

```julia
import CoupledSimulations: store_body, revert_body, body_pnts, interface_forces!

# checkpoint: called by `store!` at the start of every time step
store_body(body::MyBody) = copy(body.state)

# restore: called by `revert!` after every rejected sub-iteration, returns the body
function revert_body(body::MyBody, stored)
    body.state .= stored
    return body
end
```

- **`store_body` / `revert_body`.** The fallback keeps a reference to the body and puts it
  back, which is right for an immutable body that `fluid!` replaces wholesale, such as an
  `AutoBody`. A body mutated *in place* must copy its state: otherwise the checkpoint aliases
  the arrays the next sub-iteration overwrites, and the revert silently does nothing. Both
  bodies covered by the extensions are of this kind: `ParametricBody` (its NURBS control
  points) and `MeshBody` (its mesh and velocity, with the BVH rebuilt on revert).
- **`body_pnts(body)`** returns the interface points that size `sim.pnts`; a
  `ParametricBody` returns its control points. The fallback, `zeros(0,0)`, gives the
  displacement the same `(ndims, Nint)` shape as the forces.
- **`interface_forces!(body::MyBody, sim, args...)`** writes the load on the body into
  `sim.forces`, and your `fluid!` calls it as `interface_forces!(sim, args...)`. It is
  optional: `fluid!` can always fill `sim.forces` directly.

The structural solver needs nothing beyond `struc.u = (d, v, a)`. Any other state it keeps,
such as a factorised tangent, lives in your callbacks, and must either be rebuilt on every
sub-iteration or depend only on the state at the start of the step.

### MeshBody forces

With WaterLilyMeshBodies loaded, `interface_forces!(sim, sf::SurfaceForces)` samples the
surface pressure and writes the load on the body per triangle, `(3, ntriangles)`.
`interface_forces!(sim, sf, grid, entities)` instead turns it into consistent nodal loads on
a Ferrite `grid`, through `WaterLilyMeshBodies.facet_loads`. Both apply the sign for you:
`surface_pressure!` returns `∮p·n dA`, which is the force on the *fluid*.

```julia
function fluid!(sim, δt)
    sim.body = WaterLilyMeshBodies.update!(sim.body, faces, nodes(sim.pnts), δt)
    sim_step!(sim; remeasure=true)
    interface_forces!(sim, sf, grid, entities)
end
```

## Contributing

Run the tests with `julia --project=. -e 'using Pkg; Pkg.test()'`; the GPU tests run when
`CUDA.functional()`.
