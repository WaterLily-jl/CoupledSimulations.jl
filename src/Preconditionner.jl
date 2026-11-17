# Preconditionner

abstract type AbstractPreconditionner end

"""
    No preconditionner
"""
struct NoPreconditionner{T,Vf<:AbstractVector{T}} <: AbstractPreconditionner
    residualSum :: Vf
    w :: Vf
    iw :: Vf
    function NoPreconditionner(N;T=Float64,mem=Array)
        w = ones(T,N) |> mem
        new{T,typeof(w)}(w,w,w)
    end
end
# do nothing, regardless of the step
update_P!(P::NoPreconditionner,r,svec,arg) = nothing

"""
    Residual sum preconditionner
"""
struct ResidualSum{T,Vf<:AbstractVector{T}} <: AbstractPreconditionner
    residualSum :: Vf
    w :: Vf
    iw :: Vf
    function ResidualSum(N;T=Float64,mem=Array)
        r₀, w, iw = zeros(T,N) |> mem, ones(T,N) |> mem, ones(T,N) |> mem
        new{T,typeof(w)}(r₀,w,iw)
    end
end
# reset the summation
function update_P!(pr::ResidualSum,r,svec,reset::Val{true})
    @debug "reset preconditioner scaling factor"
    pr.residualSum .= 0;
end
# update the summation
function update_P!(pr::ResidualSum,r,svec,reset::Val{false})
    for s in svec
        pr.residualSum[s] .+= norm(view(r,s))/norm(r)
    end
    for s in svec
        @debug "updating preconditioner scaling factor for range $s"
        # residualSum[s] is uniform across the range (each entry gets the same increment above),
        # so `any` avoids a GPU scalar read while being equivalent to checking a single entry
        if any(!iszero,view(pr.residualSum,s))
            pr.w[s] .= inv.(view(pr.residualSum,s))
            pr.iw[s] .= view(pr.residualSum,s)
        end
    end
end