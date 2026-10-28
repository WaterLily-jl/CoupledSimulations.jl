# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

CoupledSimulations.jl implements partitioned, implicitly-coupled fluid-structure interaction (FSI)
on top of **WaterLily.jl** (immersed-boundary CFD solver, reexported wholesale). It mirrors
preCICE's IQN-ILS quasi-Newton coupling numerics (QR2-filtered incremental QR) in a lightweight
Julia package. The structural solver is not part of the package: the user supplies it through two
callbacks. Bodies from **ParametricBodies.jl** and **WaterLilyMeshBodies.jl** are supported
through package extensions. Early-stage/WIP: expect the `CoupledSimulation` constructor kwargs and
`IQNCoupling` internals to keep shifting.

Two drivers use it in anger, both outside this repo: `~/Workspace/WaterLilyMeshBodies.jl/example/
flag_twoway.jl` (Ferrite shell + `MeshBody`, 3D flag) and `~/Workspace/flexible-cylinder-project/
cases/case_GPU.jl` (Splines.jl beam + `ParametricBody`). Check a change against both.

## Commands

```bash
julia --project=. -e 'using Pkg; Pkg.test()'   # run full test suite (uses test/Project.toml stacked env)
julia --project=. -e 'using Pkg; Pkg.instantiate()'   # install/resolve deps
```

There is no single-test-file runner script — `test/runtests.jl` is one file with one `@testset`
per `src/` file or feature. To run just one testset during development, comment out the others,
or wrap the block you care about in a scratch script.

GPU (CuArray) tests only execute if `CUDA.functional()` returns true at test time (see
`test/runtests.jl`: `const ARRAYS = CUDA.functional() ? (Array,CUDA.CuArray) : (Array,)`). CI has
no GPU, so it always runs the `Array`-only path; run with `CUDA_VISIBLE_DEVICES=""` locally to
match it (or when a GPU run is using the card). `CUDA` is a test-only dependency
(`test/Project.toml`) — it must never be added to the main `Project.toml`; double check with
`git diff Project.toml` after running `Pkg.add` and make sure you used `--project=test`, not
`--project=.`. The same goes for `ImplicitBVH` (test-only, to build a `MeshBody`).

The test env resolves the **registered** WaterLilyMeshBodies 0.1.3, which has no
`SurfaceForces`/`surface_pressure!`/`facet_loads` (those are on its `ferriteshell-ext` branch,
unreleased, version not bumped). So the package tests cover the `MeshBody` checkpointing only;
`interface_forces!` for a `MeshBody` was checked against the flag driver, in an env that devs the
local checkouts.

CI (`.github/workflows/ci.yml`) runs `julia-buildpkg` + `julia-runtest` + `julia-processcoverage`
+ Codecov upload on push to `master` and on PRs touching `src/`, `test/`, or `Project.toml`.

## Architecture

**The time step** (`sim_step!(sim, structure!, fluid!; atol, ftol, rtol, maxiter, reuse)`):
checkpoints with `store!`, then per sub-iteration runs `structure!(sim,δt)` (reads `sim.forces`,
writes `sim.pnts`), `fluid!(sim,δt)` (reads `sim.pnts`, moves the body, steps the flow, writes
`sim.forces`), and `update!(sim.cpl, sim.pnts, sim.forces)`, which accelerates both arrays in
place; on failure it `revert!`s everything and repeats. Returns the sub-iteration count. At
`maxiter` it warns and accepts the step from its best sub-iterate (smallest logged r₂), not its
last: it reverts, replays `structure!`/`fluid!` from that sub-iterate's input force, sets
`cpl.x` to it, and logs the replay as an `iter=0` line. The replay costs one sub-iteration;
keeping a second flow checkpoint would cost a copy of `u`,`p` per improvement. `δt` is read inside the loop on purpose (see the docstring). Anything case-specific —
load ramps, a fluid-only hold phase, diagnostics, the structural solver's own caches (eg. a
factorised tangent) — belongs in the callbacks, not in the loop.

**Convergence.** `isconverged`: `‖Δ‖ < atol‖x‖ + floor`. The floor is `ftol` (absolute) or
`rtol`×(the residual the window started from, preCICE's residual-relative measure), see
`window_floor!`. `new_window!` clears that stored residual at each step; `reset_window!` drops
the IQN secant history (`reuse=false`), which by default rolls across time steps.

**Logging.** `coupling_logger(name)` calls `WaterLily.logger(name)` (pressure solver ->
`name.log`), deletes `ENV["JULIA_DEBUG"]` (else the console child prints every debug message),
and tees in a `FormatLogger` for the custom level `_coupling = LogLevel(-124)` (next to
WaterLily's `_psolver = -123`) writing `name_coupling.log`, plus a console logger at `Warn`. One
line per sub-iteration, `t, Δt, iter, r₂, ‖r‖, floor, converged`: the prefix is logged by
`sim_step!`, the rest by each scheme's `update!`, with `@cplog` (not exported, since WaterLily
exports `@log`). There is no `verbose` kwarg any more; nothing is printed.

**Coupling variable layout.** All coupling schemes operate on a single flat vector `x` that packs
two physical quantities — a "primary" variable (e.g. structural displacement/interface points,
`n₁ × m₁`) and a "secondary" variable (e.g. forces, `n₂ × m₂`) — via index ranges `subs`. This
happens in `utils.jl`'s `concatenate!`/`revert!` and is threaded through every coupling struct's
constructor (`Relaxation`, `IQNCoupling` each build their own `subs` from `size(primary)`/
`size(secondary)`). `svec` in `IQNCoupling` is a coarser split (primary-block vs secondary-block)
used only by the residual-sum preconditioner. When modifying the packing scheme, `concatenate!`,
`revert!`, and both coupling constructors must stay in sync.

**Coupling scheme dispatch.** `AbstractCoupling` is defined in `CoupledSimulations.jl`, with
`Relaxation` (`Relaxation.jl`) and `IQNCoupling` (`QuasiNewton.jl`) as the two implementations.
Both implement `update!(cp, xᵏ; atol, ftol, rtol, kwargs...) -> Bool` (converged?, always a Bool)
operating on the flat vector, plus a `update!(cp::AbstractCoupling, primary, secondary; kwargs...)`
wrapper (defined once, generically, in `CoupledSimulations.jl`) that does the
concatenate/update/revert dance so callers never touch the flat vector directly.

**IQN-ILS internals** (`QuasiNewton.jl` + `QRFactorization.jl` + `Preconditionner.jl`): each
`update!` call either (a) accumulates a new column into the `V`/`W` difference matrices
(`update_VW!`, ring-buffer style via `roll!`), (b) recomputes the QR factorization of `V` via
`apply_QR!` (incremental Givens-rotation QR with a QR2 singularity filter that drops
near-linearly-dependent columns via `popCol!`), and (c) solves the least-squares problem
`R \ (-Q'r)` to get relaxation coefficients — this solve always happens on the CPU (see below)
even when running on GPU. `ResidualSum` (`Preconditionner.jl`) rescales `V`'s rows by
per-`svec`-block residual magnitude before/after the QR step so primary and secondary variables
of very different scale don't dominate the least-squares fit.

**GPU dispatch pattern.** Every stateful struct (`Relaxation`, `IQNCoupling`, `QRFactorization`,
`NoPreconditionner`, `ResidualSum`, `CoupledSimulation`) takes a `mem=Array` keyword that's piped
down to `zeros(...) |> mem` allocations, matching the WaterLily.jl convention (`mem=CuArray` for
GPU). Exception, by design: `QRFactorization.R` (the small M×M dense triangular bookkeeping
matrix) is always CPU-resident regardless of `mem`, because the Givens-rotation updates are
small and inherently sequential — only `Q` (N×M, N potentially large) is genuinely
GPU-resident. Because of this split, the final least-squares coefficient solve (`backsub`) runs
on the CPU and its result is copied back to the GPU-resident `cp.c` via `copyto!` before use in
GPU arithmetic (a raw broadcast mixing a CPU `Vector` into a `CuArray`-targeted broadcast fails
GPU kernel compilation). When writing GPU-compatible code here: no scalar `getindex`/
`setindex!` on `CuArray` (use broadcasting, `sum`/`norm`/`dot`/`any` reductions, or `copyto!`
instead of `for I in CartesianIndices(...)`), and check struct field type annotations aren't
narrower than `AbstractArray`/`AbstractMatrix` — a concrete `Matrix{T}` field silently forces
CPU via implicit `convert` inside the constructor, making a `mem=CuArray` argument a no-op.
The interface arrays `sim.pnts`/`sim.forces` and the structural checkpoints are always on the
CPU, whatever `mem` is.

**`CoupledSimulation`** (`CoupledSimulations.jl`) wraps a WaterLily `Simulation` (`sim`), a
structural solver (`struc`, untyped — any object exposing `.u = (d, v, a)`), and an
`AbstractCoupling` (`cpl`). `getproperty`/`setproperty!` are overloaded so `sim.flow`, `sim.body`,
etc. transparently proxy to the inner `sim.sim` — only fields actually declared on
`CoupledSimulation` resolve locally, everything else falls through. The interface and the
checkpoints carry the structure's precision (`Tc = eltype(struc.u[1])`), not the flow's: a
Float32 round trip on every `revert!` put a noise floor under the coupling tolerance. `Nint`
sizes both halves of the coupling vector when the body has no `body_pnts`.

**Checkpointing for implicit sub-iterations** (`store!`/`revert!`): saves/restores flow state
(`u`, `p`), structural state (`d`, `v`, `a`), the WaterLily `Δt` and Poisson-solver iteration
history (popped on revert, found through `pois_n`, which walks into wrapping solvers such as
`BiotSavartPoisson`), and body state.

**Body hooks and extensions.** Everything that depends on a body type dispatches on it:
`body_pnts` (sizes `sim.pnts`), `store_body`/`revert_body` (checkpoint), and
`interface_forces!(body, sim, args...)` (writes the load on the body into `sim.forces`, called
as `interface_forces!(sim, args...)`; the `AbstractBody` fallback throws). The generic
fallbacks live in `src/`: the checkpoint just keeps a reference, which is safe for
`AutoBody`/`NoBody`/etc. because they are immutable and replaced wholesale. Bodies mutated in
place need real copies, and those methods live in `ext/`, loaded with their package
(`ParametricBodies`, `WaterLilyMeshBodies` are `[weakdeps]`):
- `ext/ParametricBodiesExt.jl`: `body_pnts` (control points), and a checkpoint copying
  `curve.pnts`/`dotS.pnts`; `revert_body` rebuilds the locator through
  `ParametricBodies.update!`, never a bare `NurbsLocator(curve)` (that drops the cached
  far-field bound and silently disables the cheap rejection).
- `ext/WaterLilyMeshBodiesExt.jl`: a checkpoint copying `mesh`/`velocity` (the fallback would
  alias the arrays `update!` mutates) and rebuilding the BVH on revert; and
  `interface_forces!(sim, sf::SurfaceForces[, grid, entities])`, which applies the minus sign
  (`surface_pressure!` returns `∮p·n dA`, the force on the *fluid*) and, given a Ferrite grid,
  maps to nodal loads via `facet_loads`.
When adding a body type that is mutated in place, add an extension rather than changing the
generic fallback to deep-copy. The README documents these hooks for users.

## Deliberately not in the package (decided 2026-10-14)

The flag driver bundles its extra state in a NamedTuple `fsi`; it was reviewed for anything
generic enough to become a `CoupledSimulation` field, and the answer was no:
- `node_dofs`, `f_ext` — structural (Ferrite dof map, load vector); `f_ext` belongs in `struc`.
- `faces`, `shell_pts`, `sf`, `grid`, `entities` — the body/structure interface maps. Every
  coupling has some (the cylinder passes `Sᵢ`, `u⁰` instead), but their contents differ
  completely, so they cannot be typed fields. An untyped `interface` field next to `struc`,
  letting `interface_forces!(sim)` find its arguments, was considered and left out.
- `t_hold`, `t_ramp` — the start-up schedule, case-specific (the cylinder uses a force kick).
- `tip` — a diagnostic probe.
The one piece that IS shared is a function: `wipe_interior_p!` (zero the unconstrained,
drifting pressure inside the body before sampling forces) is copied verbatim in both drivers.
It is the candidate if anything moves in later, as a WaterLily utility or a `sim_step!` hook.
