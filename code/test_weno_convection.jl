using Test
using Printf
include(joinpath(@__DIR__, "..", "weno_convection.jl"))

# One periodic tile plus a fluid halo so the actual x/y flux routines use
# full interior stencils at both ends of the measured tile.
function smooth_flux_error(n, scheme; shear=false)
    h = 2pi/n
    m = n+8
    grid = (; solid=falses(m,m))
    xc(i) = (i-4.5)*h
    s1, s2 = sinc(1/n), sinc(2/n)
    cell_mean(phase,i,j) = s1^2*sin(xc(i)+xc(j)+phase)
    fields = ntuple(k -> [cell_mean(0.3k,i-1,j-1) for i in 1:m+2, j in 1:m+2], 2)
    # Opposite flow directions exercise both upwind stencil orientations.
    B, E = shear ? (0.25, 0.15) : (0.0, 0.0)
    ax = [1+B*s1*cos(xc(j)) for i in 1:m+1, j in 1:m]
    ay = [-0.4+E*s1*cos(xc(i)) for i in 1:m, j in 1:m+1]
    function error_for(qs)
        fx = transport_fluxes(qs, ax, grid, 1, scheme)
        fy = transport_fluxes(qs, ay, grid, 2, scheme)
        return maximum(eachindex(qs)) do k
            phase = 0.3k
            err = 0.0
            for j in 5:n+4, i in 5:n+4
                x, y = xc(i), xc(j)
                exact = 0.6*s1^2*cos(x+y+phase) +
                    B/2*s1*(cos(x+phase) + s2*cos(x+2y+phase)) +
                    E/2*s1*(cos(y+phase) + s2*cos(2x+y+phase))
                div = (fx[k][i+1,j]-fx[k][i,j]+fy[k][i,j+1]-fy[k][i,j])/h
                err += (exact-div)^2
            end
            sqrt(err)/n
        end
    end
    return (momentum=error_for(fields), temperature=error_for((fields[1],)))
end

@testset "Smooth finite-volume convective divergence" begin
    for scheme in (:weno5, :linear5), shear in (false, true)
        previous = nothing
        for n in (24, 48, 96)
            errors = smooth_flux_error(n, scheme; shear)
            if isnothing(previous)
                @printf("%s shear=%s N=%d  L2(u,v)=%.4e  L2(T)=%.4e\n",
                        scheme, shear, n, errors.momentum, errors.temperature)
            else
                orders = log2.(Tuple(previous) ./ Tuple(errors))
                @printf("%s shear=%s N=%d  L2(u,v)=%.4e  L2(T)=%.4e  p=%.2f, %.2f\n",
                        scheme, shear, n, errors.momentum, errors.temperature, orders...)
                @test minimum(orders) > (shear ? 3.4 : 4.5)
            end
            previous = errors
        end
    end
end

@testset "Solid exclusion and short-stencil closure" begin
    solid = falses(10,10)
    solid[4,4] = true
    grid = (; solid)
    q = [Float64(i) for i in 1:12, j in 1:12]
    q[5,5] = NaN  # leakage into a neighboring stencil is directly detectable
    for scheme in (:upwind, :linear5, :weno5), sign in (-1,1)
        fx = only(transport_fluxes((q,), fill(sign,11,10), grid, 1, scheme))
        fy = only(transport_fluxes((q,), fill(sign,10,11), grid, 2, scheme))
        @test all(isfinite, fx) && all(isfinite, fy)
        @test fx[4,4] == fx[5,4] == fy[4,4] == fy[4,5] == 0
        face = sign > 0 ? 7 : 6
        @test fx[face,4] == sign*q[face+(sign<0),5]
    end
end
