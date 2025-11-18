
"""
    relative residual norm, bounded
"""
function res(xᵏ::AbstractArray{T},xᵏ⁺¹::AbstractArray{T}) where T
    s = zero(T); r = zero(T)
    for I ∈ CartesianIndices(xᵏ)
        s += (xᵏ⁺¹[I]-xᵏ[I])^2; r += xᵏ[I]^2
    end
    return sqrt(s)/sqrt(r+eps(T))
end

# utility function
function concatenate!(vec, a, b, subs)
    vec[subs[1]] = a[1,:]; vec[subs[2]] = a[2,:];
    vec[subs[4]] = b[1,:]; vec[subs[5]] = b[2,:];
    if size(a,1)==3
        vec[subs[3]] = a[3,:];
        vec[subs[6]] = b[3,:];
    end
end

function revert!(vec, a, b, subs)
    a[1,:] = vec[subs[1]]; a[2,:] = vec[subs[2]];
    b[1,:] = vec[subs[4]]; b[2,:] = vec[subs[5]];
    if size(a,1)==3
        a[3,:] = vec[subs[3]];
        b[3,:] = vec[subs[6]];
    end
end