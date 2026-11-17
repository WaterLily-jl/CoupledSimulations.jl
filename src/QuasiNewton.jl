"""
    QuasiNewton
"""
struct IQNCoupling{T,Vf<:AbstractVector{T},Mf<:AbstractMatrix{T},P<:AbstractPreconditionner,
                   QRf<:QRFactorization{T},S<:Tuple} <: AbstractCoupling
    ω :: T                 # intial relaxation
    x :: Vf                # primary variable
    x̃ :: Vf                # old solver iter (not relaxed)
    r :: Vf                # primary residual
    V :: Mf                # primary residual difference
    W :: Mf                # primary variable difference
    c :: Vf                # least-square coefficients
    P :: P                 # preconditionner
    QR :: QRf              # QR factorization
    subs :: S              # (primary range, secondary range) into the flat coupling vector
    iter :: Dict{Symbol,Int64}      # iteration counter #### origin: Int16
    r₀ :: Base.RefValue{T}          # residual this time window started from, for `rtol`
    function IQNCoupling(z::AbstractVector{T};relax=0.5,maxCol::Integer=100,
                         Preconditionner=ResidualSum,subs=(),mem=Array) where T
        N = length(z); M = min(N÷3,maxCol) ###
        x,x̃,r =  zeros(T,N) |> mem, zeros(T,N) |> mem, zeros(T,N) |> mem
        copyto!(x,z) # `z` is the initial guess, and may live on another device
        V, W, c = zeros(T,(N,M)) |> mem, zeros(T,(N,M)) |> mem, zeros(T,M) |> mem
        P, QR = Preconditionner(N;T,mem), QRFactorization(V,0,0;f=mem)
        new{T,typeof(x),typeof(V),typeof(P),typeof(QR),typeof(subs)}(T(relax),x,x̃,r,V,W,c,P,QR,subs,
                                                                     Dict(:k=>0,:first=>1),Ref(zero(T)))
    end
end
function IQNCoupling(primary::AbstractArray{T},secondary::AbstractArray{T};
                     relax=0.5,maxCol::Integer=100,mem=Array) where T
    Na,Nb = length(primary),length(secondary)
    subs = (1:Na, Na+1:Na+Nb)
    x⁰ = zeros(T,Na+Nb)
    concatenate!(x⁰,primary,secondary,subs)
    IQNCoupling(x⁰;relax,maxCol,subs,mem)
end

function update!(cp::IQNCoupling{T}, xᵏ; atol=10eps(T), ftol=zero(T), rtol=zero(T), stol=1e-2, kwargs...) where T # k=iteration steps
    # compute the residuals; the floor is `ftol` or `rtol`·(this window's first residual)
    rᵏ = xᵏ .- cp.x; rmin = window_floor!(cp, xᵏ, ftol, rtol)
    converged = isconverged(cp.x, xᵏ, atol, rmin)
    @cplog ", $(res(cp.x, xᵏ)), $(resnorm(cp.x, xᵏ)), $rmin, $converged\n"
    # check convergence, if converged add this to the QR
    if converged
       # update V and W matrix
        k = update_VW!(cp,xᵏ,rᵏ)
        # apply the residual sum preconditioner, without recalculating
        apply_P!(cp.V,cp.P.w)
        # QR decomposition and filter columns
        apply_QR!(cp.QR, cp.V, cp.W, k, singularityLimit=zero(T))
        apply_P!(cp.V,cp.P.iw) # revert scaling
        # reset the preconditionner
        cp.P.residualSum .= 0; cp.iter[:first]=1
        return true
    end
    # first step is relaxation
    if cp.iter[:k]==0
        # compute residual and store variable
        cp.r .= rᵏ; cp.x̃.=xᵏ
        # relaxation update
        xᵏ .= cp.x .+ cp.ω*cp.r; cp.x .= xᵏ
    else
        k = min(cp.iter[:k],cp.QR.dims[1]) # default we do not insert a column
        if !Bool(cp.iter[:first]) # on a first iteration, we simply apply the relaxation
            @debug "updating V and W matrix"
            k = update_VW!(cp,xᵏ,rᵏ)
        end
        cp.r .= rᵏ; cp.x̃ .= xᵏ # save old solver iter
        # residual sum preconditioner
        update_P!(cp.P,rᵏ,cp.subs,Val(false))
        # apply precondiotnner
        apply_P!(cp.V,cp.P.w)
        # recompute QR decomposition and filter columns
        ε = Bool(cp.iter[:first]) ? zero(T) : T(stol)
        @debug "updating QR factorization with ε=$ε and k=$k"
        apply_QR!(cp.QR, cp.V, cp.W, k, singularityLimit=ε)
        apply_P!(cp.V,cp.P.iw) # revert scaling
        # solve least-square problem
        R = @view cp.QR.R[1:cp.QR.dims[1],1:cp.QR.dims[1]]
        Q = @view cp.QR.Q[:,1:cp.QR.dims[1]]
        apply_P!(rᵏ,cp.P.w) # apply preconditioer to the residuals
        # compute coefficients; R is CPU-resident (see QRFactorization.jl), so the small rhs is brought to the CPU too
        cᵏ = backsub(R,-Vector(Q'*rᵏ)); copyto!(view(cp.c,1:length(cᵏ)),cᵏ)
        @debug "least-square coefficients: $cᵏ"
        # update for next step; use cp.c (device-matched to cp.W) rather than the CPU cᵏ directly
        xᵏ .= cp.x .+ (@view cp.W[:,1:length(cᵏ)])*(@view cp.c[1:length(cᵏ)]) .+ cp.r; cp.x .= xᵏ
    end
    cp.iter[:k]+=1; cp.iter[:first]=0
    return false
end

function update_VW!(cp,x,r)
    roll!(cp.V); roll!(cp.W)
    cp.V[:,1] .= r .- cp.r
    cp.W[:,1] .= x .- cp.x̃
    min(cp.iter[:k],cp.QR.dims[1]+1)
end
# broadcasting a length-N vector against an N×M matrix scales each row, matching `apply_P!`'s old per-row scaling
apply_P!(A::AbstractArray,p::AbstractVector) = (A .*= p)
function popCol!(A::AbstractArray,k)
    n = size(A,2)
    A[:,k:n-1] .= @view A[:,k+1:n] # shift columns k+1:n left by one
    A[:,end] .= 0
end
function roll!(A::AbstractArray)
    n = size(A,2)
    A[:,2:n] .= @view A[:,1:n-1] # shift columns 1:n-1 right by one
end