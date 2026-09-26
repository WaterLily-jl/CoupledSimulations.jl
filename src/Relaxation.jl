"""
    Relaxation

Standard Relaxation coupling scheme for implicit fluid-structure interaction simulations.

"""
struct Relaxation{T,Vf<:AbstractArray{T}} <: AbstractCoupling
    ω :: T    # relaxation parameter
    x :: Vf   # vector of coupling variable
    r :: Vf   # vector of rediuals
    subs :: Tuple # indices
    r₀ :: Base.RefValue{T} # residual this time window started from, for `rtol`
    function Relaxation(z::AbstractVector{T};relax=0.5,subs=(),mem=Array) where T
        N = length(z)
        x⁰,r = zeros(T,N) |> mem, zeros(T,N) |> mem
        new{T,typeof(x⁰)}(relax,x⁰,r,subs,Ref(zero(T)))
    end
end
function Relaxation(primary::AbstractArray{T},secondary::AbstractArray{T};
                    relax::T=0.5,mem=Array,maxCol=nothing) where T
    Na,Nb = length(primary),length(secondary)
    subs = (1:Na, Na+1:Na+Nb)
    x = zeros(T,Na+Nb)
    concatenate!(x,primary,secondary,subs)
    Relaxation(x;relax,subs,mem)
end
function update!(cp::Relaxation{T}, xᵏ; atol=10eps(T), ftol=zero(T), rtol=zero(T), verbose=false, kwargs...) where T
    # check convergence; the floor is `ftol` or `rtol`·(this window's first residual)
    r₂ = res(cp.x, xᵏ); converged = isconverged(cp.x, xᵏ, atol, window_floor!(cp, xᵏ, ftol, rtol))
    verbose && println(" r₂: $r₂ converged: : $converged")
    converged && return true
    # store variable and residual
    cp.r .= xᵏ .- cp.x
    # relaxation updates
    xᵏ .= cp.x .+ cp.ω.*cp.r; cp.x .= xᵏ
    return false # NOT the implicit `cp.x`: callers dispatch on a Bool, see `sim_step!`
end
