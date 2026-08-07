
"""
    relative residual norm, bounded
"""
function res(xᵏ::AbstractArray{T},xᵏ⁺¹::AbstractArray{T}) where T
    s = sum(abs2,xᵏ⁺¹.-xᵏ); r = sum(abs2,xᵏ)
    return sqrt(s)/sqrt(r+eps(T))
end

# utility function; subs = (primary range, secondary range) into the flat coupling vector x
function concatenate!(x, a, b, subs)
    view(x,subs[1]) .= vec(a)
    view(x,subs[2]) .= vec(b)
end

function revert!(x, a, b, subs)
    a .= reshape(view(x,subs[1]),size(a))
    b .= reshape(view(x,subs[2]),size(b))
end