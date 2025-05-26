"""
    Relaxation

Standard Relaxation coupling scheme for implicit fluid-structure interaction simulations.

"""
struct Relaxation{T,Vf<:AbstractArray{T}} <: AbstractCoupling
    ω :: T    # relaxation parameter
    x :: Vf   # vector of coupling variable
    r :: Vf   # vector of rediuals
    subs :: Tuple # indices
    function Relaxation(z::AbstractVector{T};relax=0.5,subs=(),mem=Array) where T
        N = length(z)
        x⁰,r = zeros(T,N) |> mem, zeros(T,N) |> mem
        new{T,typeof(x⁰)}(relax,x⁰,r,subs)
    end
end
function Relaxation(primary::AbstractArray{T},secondary::AbstractArray{T};
                    relax::T=0.5,mem=Array,maxCol=nothing) where T
    n₁,m₁=size(primary); n₂,m₂=size(secondary); N = m₁*n₁+m₂*n₂
    subs = (1:m₁, m₁+1:2*m₁, 2*m₁+1:n₁*m₁, n₁*m₁+1:n₁*m₁+m₂, n₁*m₁+m₂+1:n₁*m₁+2*m₂, n₁*m₁+2*m₂+1:N) ###
    x = zeros(N)
    concatenate!(x,primary,secondary,subs)
    Relaxation(x;relax,subs,mem)
end
function update!(cp::Relaxation{T}, xᵏ; atol=10eps(T), kwargs...) where T
    # check convergence
    r₂ = res(cp.x, xᵏ); converged = r₂<atol
    println(" r₂: $r₂ converged: : $converged")
    converged && return true
    # store variable and residual
    cp.r .= xᵏ .- cp.x
    # relaxation updates
    xᵏ .= cp.x .+ cp.ω.*cp.r; cp.x .= xᵏ;
end
