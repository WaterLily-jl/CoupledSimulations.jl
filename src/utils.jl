
"""
    relative residual norm, bounded
"""
function res(xᵏ::AbstractArray{T},xᵏ⁺¹::AbstractArray{T}) where T
    s = sum(abs2,xᵏ⁺¹.-xᵏ); r = sum(abs2,xᵏ)
    return sqrt(s)/sqrt(r+eps(T))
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