
"""
    relative residual norm, bounded
"""
function res(xᵏ::AbstractArray{T},xᵏ⁺¹::AbstractArray{T}) where T
    s = sum(abs2,xᵏ⁺¹.-xᵏ); r = sum(abs2,xᵏ)
    return sqrt(s)/sqrt(r+eps(T))
end

"""
    isconverged(xᵏ,xᵏ⁺¹,atol,ftol=0)

The convergence test every coupling scheme uses: `‖Δ‖ < atol‖xᵏ‖ + ftol`, ie. relative to
`atol` with an absolute floor `ftol`. With `ftol=0` this is exactly `res(xᵏ,xᵏ⁺¹) < atol`,
the pure relative test, which is the default and what every existing caller gets.

Set `ftol` when the coupling variable passes through zero. `res` divides by ‖xᵏ‖, so near a
zero state an absolutely tiny mismatch is a large *relative* one and the loop sub-iterates
against noise: a flapping flag held flat through its start-up transient carries |w| ≈ 0.04
against a limit-cycle envelope of 28, and that phase is where every iteration-cap hit in a
9710-step run occurred -- none in the saturated cycle. A floor a little below the smallest
interface value you care to resolve removes the class without loosening the converged state,
where the relative test is the binding one anyway.

The difference is formed here and again in `res` when a scheme reports both. That is one
extra reduction over the coupling vector per sub-iteration, against a Poisson solve.
"""
function isconverged(xᵏ::AbstractArray{T},xᵏ⁺¹::AbstractArray{T},atol,ftol=zero(T)) where T
    return resnorm(xᵏ,xᵏ⁺¹) < atol*sqrt(sum(abs2,xᵏ)+eps(T)) + ftol
end

"absolute residual norm, the numerator of [`res`](@ref)"
resnorm(xᵏ::AbstractArray{T},xᵏ⁺¹::AbstractArray{T}) where T = sqrt(sum(abs2,xᵏ⁺¹.-xᵏ))

"""
    window_floor!(cp, xᵏ, ftol, rtol)

The absolute floor to hand [`isconverged`](@ref) this sub-iteration: `ftol`, or `rtol` times
the residual the current time window started from, whichever is larger.

That second measure is preCICE's `residual-relative-convergence-measure`, and it is what to
reach for when `ftol` would have to be guessed. It converges a step once its residual has
fallen by a factor below the one the explicit predictor left behind, so it carries no scale of
its own: nothing to measure, nothing to rescale when the case changes resolution or units.
`ftol` is an absolute number in the units of the coupling variable, which has to come from
somewhere -- a measured load, a dynamic pressure -- and is wrong again as soon as that changes.

[`new_window!`](@ref) clears the stored residual, so the first `update!` of each window sets
it. `rtol=0`, the default, skips all of this and leaves `ftol` alone.
"""
function window_floor!(cp, xᵏ, ftol, rtol)
    iszero(rtol) && return ftol
    iszero(cp.r₀[]) && (cp.r₀[] = resnorm(cp.x,xᵏ))
    return max(ftol, rtol*cp.r₀[])
end

# utility function; subs = (primary range, secondary range) into the flat coupling vector x
# a,b may live on a different device than x (e.g. CoupledSimulation keeps pnts/forces on the
# CPU regardless of `mem`), so copyto! is used rather than broadcast, which requires same-device
# operands
function concatenate!(x, a, b, subs)
    copyto!(view(x,subs[1]),vec(a))
    copyto!(view(x,subs[2]),vec(b))
end

function revert!(x, a, b, subs)
    copyto!(vec(a),view(x,subs[1]))
    copyto!(vec(b),view(x,subs[2]))
end