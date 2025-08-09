using KernelAbstractions
using LinearAlgebra: cross,dot

# function forces!(sim::AbstractSimulation, args...)
#     # forces_gpu = force_kernel(sim, args...)
#     forces_gpu = pressure_kernel(sim, args...)
#     copyto!(sim.forces, forces_gpu)
# end
# function pressure_kernel(sim::AbstractSimulation,n,R1,R2,L,tapper,integration_points;T=promote_type(Float64,eltype(sim.flow.p)))
#     mem = typeof(sim.flow.p).name.wrapper
#     # utils
#     nn = 64; dθ = 2π/nn
#     # make working arrays
#     forces = mem(zeros(3,n,nn))
#     int_pnts = mem(reshape([(integration_points[i],(j-1)*dθ) for j in 1:nn for i in 1:n],(n,nn)))
#     # integrate all at one
#     _pressure_kernel!(get_backend(sim.flow.p),64)(forces,sim.body.curve,sim.flow.p,int_pnts,
#                       R1,R2,dθ,tapper,L,ndrange=size(int_pnts))
#     return dropdims(sum(forces,dims=3),dims=3) # output is 3xN
# end

# @kernel function _pressure_kernel!(forces,@Const(curve),@Const(p),@Const(int_pnts),@Const(R1),@Const(R2),@Const(dθ),@Const(tapper),@Const(L))
#     # get index and integration point coordinates
#     I = @index(Global,Cartesian)
#     s,θ = int_pnts[I]
#     # physical point, diff length, unit normal
#     xᵢ = curve(s,0); tᵢ = ParametricBodies.tangent(curve,s,0)
#     # find mapping vector and rotation
#     n0 = SA{eltype(p)}[1.,0.,0.]
#     # careful with norm
#     k = cross(n0,tᵢ)/(eps(eltype(p))+norm(cross(n0,tᵢ)))
#     γ = acos(dot(n0,tᵢ)/(norm(n0)*norm(tᵢ)))
#     # manage the tapper end
#     if s > tapper
#         RR = ((R2-R1)/(1-tapper))*s + (R2-(R2-R1)/(1-tapper))
#         α = atan((R1-R2)/((1-tapper)*L))
#         cosα = cos(α); sinα = sin(α) 
#     else
#         RR = R1; cosα = 1; sinα = 1
#     end
#     # Rodrigue's formula for rotation
#     xp = SA{eltype(p)}[0, RR*cos(θ), RR*sin(θ)]
#     xp = cos(γ)*xp + (1-cos(γ))*(dot(k,xp))*k + sin(γ)*cross(k,xp)
#     nᵢ = -xp/(norm(xp)) .* SA{eltype(p)}[sinα,cosα,cosα]
#     # integrate here
#     forces[:,I] .= WaterLily.interp(xᵢ+xp, p).*nᵢ*dθ*RR
# end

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