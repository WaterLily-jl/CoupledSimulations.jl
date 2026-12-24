
"""
    relative residual norm, bounded
"""
function res(xᵏ::AbstractArray{T},xᵏ⁺¹::AbstractArray{T}) where T
    s = sum(abs2,xᵏ⁺¹.-xᵏ); r = sum(abs2,xᵏ)
    return sqrt(s)/sqrt(r+eps(T))
end

"""
    isconverged(xᵏ,xᵏ⁺¹,atol,ftol=0)

Check the convergence at every sub-iteration: `‖Δ‖ < atol‖xᵏ‖ + ftol` ie. relative to
`atol` with an absolute floor `ftol`. With `ftol=0` this is exactly `res(xᵏ,xᵏ⁺¹) < atol`,
the pure relative test, which is the default.

Set `ftol` when the coupling variable passes through zero.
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
"""
    wipe_interior_p!(sim; below=-1)

Zero the pressure in the cells whose signed distance to the body is under `below`.
"""
function wipe_interior_p!(sim; below=-1)
    measure_sdf!(sim.flow.σ,sim.body,WaterLily.time(sim)+sim.clock.Δt;fastd²=16)
    T = eltype(sim.flow.p); b = T(below)
    @inside sim.flow.p[I] = ifelse(sim.flow.σ[I]<b,zero(T),sim.flow.p[I])
end
