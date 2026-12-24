# CoupledSimulations.jl

[![CI](https://github.com/WaterLily-jl/CoupledSimulations.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/WaterLily-jl/CoupledSimulations.jl/actions/workflows/ci.yml)

Differentiable partitioned fluid-structure interaction simulations on top of [WaterLily.jl](https://github.com/WaterLily-jl/WaterLily.jl).


![heart valve](examples/valve.gif)


Each time step sub-iterates between a structural solver of your choice and the flow until the interface displacement and force match.
To accelerate convergence you can choose between constant relaxation and an interface quasi-Newton scheme (IQN-ILS). I greatly recommend the second one.
The structural solver is not part of the package; you can either use a pre-existing one ([Ferrite.jl](https://github.com/Ferrite-FEM/Ferrite.jl) or [FerriteShells.jl](https://github.com/marinlauber/FerriteShells.jl)), or implement your own, see [Coupling your own body or solver](#coupling-your-own-body-or-solver) below.

## Installation

This package is not registered yet. You can install it using:

```julia
import Pkg
Pkg.add(url="https://github.com/WaterLily-jl/CoupledSimulations.jl")
```

## Usage

To use this package, first import it with `using CoupledSimulations`. Then, create a `CoupledSimulation` instance with the required arguments and define the `structure!` and `fluid!` functions that will be called during each coupling step.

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

#### Logging

The coupling logger provides detailed information about each sub-iteration of the coupling process. It is useful for debugging and analyzing the convergence behavior of the partitioned simulation. You can enable it by calling `coupling_logger("name")` before starting the simulation loop. `coupling_logger("name")` writes the pressure solver to `name.log`, exactly as `WaterLily.logger` does, and the coupling to `name_coupling.log`, one line per sub-iteration:

```
t, Δt, iter, r₂, ‖r‖, floor, converged
```

Warnings, such as a step that hits `maxiter`, still go to the console.

## Coupling your own body or solver

Coupling your own structural code to WaterLily is relatively straightforward: first, you need to decide how to immerse your geometry. For simple cases under rigid body motion, `AutoBody` and `RigidMap` can be used with your own time-integration of the equations of motion, see the [cylinder](examples/spring_cylinder_ad.jl) example. For flexible structures, the ecosystem provides [WaterLilyMeshBodies.jl](https://github.com/marinlauber/WaterLilyMeshBodies.jl) which enables immersing mesh-based bodies, and [ParametricBodies.jl](https://github.com/WaterLily-jl/ParametricBodies.jl) which can be used for parametric geometries. For other representations, you can implement your own body type by subtyping `AbstractBody` and implementing the required callbacks.

Once you decide how to represent your body, you need to implement a few callbacks that the `CoupledSimulation` calls during `sim_step!`. For a `RigidMap` this is a simple case since you just need to provide a `structure!` and `fluid!` function to update the state of each sub-problem.
For flexible structures, you will need to implement a function to transform your structural mesh into the selected body representation. The simplest way to do that is to transform your mesh into a `GeometryBasics.Mesh` and then use `MeshBody` to wrap it. For example, if you are using a finite element code that provides a mesh representation, you can transform it into a `MeshBody` as follows:

```julia
using GeometryBasics, WaterLilyMeshBodies

# your FE code provides a mesh representation, e.g. `YourFEACode`
structure = YourFEACode(...)

# transform the mesh into a GeometryBasics.Mesh
function vertices(mesh)
    # extract vertices from your FE code's mesh representation
end
function faces(mesh)
    # extract faces from your FE code's mesh representation
end
mesh = GeometryBasics.Mesh(vertices(structure), faces(structure))

# wrap the mesh into a MeshBody
body = MeshBody(mesh; scale, map, boundary, mem)
```

Currently, `WaterLilyMeshBodies.jl` provides extension to transform `Ferrite.jl` and `FerriteShells.jl` meshes into `MeshBody` representations directly. If you are using a different structural solver, you will need to implement your own transformation function, see above.

If you decide to implement your own body type because the existing ones do not cover your case, you will need to implement the following callbacks (on top of a `sdf` and a `measure!` function that computes the interface points and forces for `WaterLily`):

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

The role of these functions is to checkpoint and restore the body state, which is necessary for the sub-iteration loop in `sim_step!`. The `store_body` function should return a copy of the body state, while the `revert_body` function should restore the body state from the stored copy.

- **`store_body` / `revert_body`.** The fallback keeps a reference to the body and puts it back. Make sure a body mutated *in place* must copy its state: otherwise the checkpoint aliases the arrays the next sub-iteration overwrites, and the revert does nothing.
- **`body_pnts(body)`** returns the interface points that size `sim.pnts`. The fallback, `zeros(0,0)`, gives the displacement the same `(ndims, Nint)` shape as the forces.
- **`interface_forces!(body::MyBody, sim, args...)`** writes the load on the body into `sim.forces`, and your `fluid!` calls it as `interface_forces!(sim, args...)`. It is optional: `fluid!` can always fill `sim.forces` directly.

The structural solver needs nothing beyond `struc.u = (d, v, a)`. Any other state it keeps, such as a factorised tangent, lives in your package, and must either be rebuilt on every sub-iteration or depend only on the state at the start of the step.

### Surface forces

If you use `WaterLilyMeshBodies`, we provide `interface_forces!(sim, sf::SurfaceForces)` that samples the surface pressure and writes the load on the body per triangle, `(3, ntriangles)`. In case you use a Ferrite-based `MeshBody`, `interface_forces!(sim, sf, grid, entities)` turns it into consistent nodal loads on a Ferrite `grid`, through `WaterLilyMeshBodies.facet_loads`. Both apply the sign for you: `surface_pressure!` returns `∮p·n dA`, which is the force on the *fluid*.

```julia
function fluid!(sim, δt)
    sim.body = WaterLilyMeshBodies.update!(sim.body, faces, nodes(sim.pnts), δt)
    sim_step!(sim; remeasure=true)
    interface_forces!(sim, sf, grid, entities)
end
```

## Automatic differentiation

A coupled simulation can be differentiated with [ForwardDiff.jl](https://github.com/JuliaDiff/ForwardDiff.jl). The flow, the structure, the interface and the coupling all take their element type from the parameter you differentiate with respect to, so a `Dual` carries the derivative through every sub-iteration, every `revert!` and the IQN least squares.

The example below ([`examples/spring_cylinder_ad.jl`](examples/spring_cylinder_ad.jl)) releases a cylinder on a spring from an offset into a cross flow, `m ÿ + k y = F_y`, and computes the derivative of its displacement after 10 coupled steps with respect to the stiffness `k`:

```julia
using CoupledSimulations, ForwardDiff, StaticArrays

function spring_cylinder(k; D=8, Re=100, m_ratio=2, y0=0.1, nsteps=10, atol=1e-8, ptol=1e-9)
    T = typeof(k)                                   # Float64, or a Dual under ForwardDiff
    R = D/2; m = T(m_ratio*π*R^2)
    struc = (u=(T[y0*D], T[0], T[0]),)
    body = AutoBody((x,t)->√sum(abs2,x)-R, RigidMap(SA{T}[2D, 2D+y0*D]))
    sim = CoupledSimulation((6D,4D),(1,0),D; body, struc, Nint=1, ν=D/Re, T, relax=0.5)
    function structure!(sim,δt)                     # Newmark, average acceleration
        d,v,a = sim.struc.u; F = sim.forces[2,1]; β = δt^2/4
        d¹ = (d[1] + δt*v[1] + β*(a[1] + F/m))/(1 + k*β/m); a¹ = (F - k*d¹)/m
        v[1] += δt/2*(a[1]+a¹); a[1] = a¹; d[1] = d¹
        sim.pnts[2,1] = d¹
    end
    function fluid!(sim,δt)
        yⁿ, yⁿ⁺¹ = sim.dˢ[1], sim.pnts[2,1]
        sim.body = setmap(sim.body; x₀=SA[2D, 2D+yⁿ⁺¹], V=SA[zero(yⁿ⁺¹), (yⁿ⁺¹-yⁿ)/δt])
        measure!(sim)
        sim_step!(sim; remeasure=false, poisson_kwargs=(tol=ptol, itmx=200))
        sim.forces[:,1] .= -WaterLily.total_force(sim)   # the force on the body
    end
    for _ in 1:nsteps; sim_step!(sim, structure!, fluid!; atol); end
    return sim.struc.u[1][1]
end

ForwardDiff.derivative(spring_cylinder, 2.0)        # -0.0391932244, central FD: -0.0391932239
```

Things to keep in mind:
- **Build everything from the parameter's type.** Pass `T=typeof(k)` to the flow and allocate the structural state in `T`; the interface follows `eltype(struc.u[1])`.
- **`RigidMap` needs a WaterLily with the Dual-time fix** (branch `fix/rigidmap-dual-time`). Before it, the map took the flow's `Dual` time for its own velocity seed and `measure!` failed under AD. An `AutoBody` with a closure map works with any version.
- **Converge the solvers tightly.** ForwardDiff differentiates the iterations, and only the primal is checked for convergence. At WaterLily's default pressure tolerance (`2e-3`) the number of Poisson iterations changes with `k`, so `y(k)` is only piecewise smooth and the derivative is ~0.3% off; at `tol=1e-9` AD and finite differences agree to ~1e-8. The same goes for a loose coupling `atol`.

## Contributing

If you successfully couple your own structural solver to WaterLily, please consider contributing it back to the ecosystem. You can do this by creating an extension that implements the required callbacks and provides the necessary functionality for coupling with WaterLily.

When contributing, please ensure that your code is well-documented and includes tests to verify its correctness. Additionally, provide examples of how to use your structural solver with WaterLily, similar to the examples provided in this repository.
