using Test
include(joinpath(@__DIR__, "..", "finalproject.jl"))

@testset "Square wall quadrature and normalization" begin
    g = generate_grid(nD=6)
    u = zeros(g.nx+2,g.ny+2)
    v, p = zero(u), fill(18.0,size(u))
    state = (; u,v,p)
    rho, nu, Uin, Tw, Tinf = 2.0, 0.3, 0.5, 10.0, 2.0
    T = fill(Tw,size(u))
    loads() = cylinder_loads(state,T,g; rho,nu,Uin,Tw,Tinf)
    @test all(iszero, values(loads()))
    # Prescribe fluid-side wall data at the actual padded array indices.
    left, right = first(g.ic), last(g.ic)+2
    bottom, top = first(g.jc), last(g.jc)+2
    js, is = g.jc .+ 1, g.ic .+ 1
    p[left,js] .+= 3
    p[is,bottom] .+= 2
    p[is,top] .+= 2
    @test loads().Fx ≈ 3g.D
    @test loads().Fy == 0
    p[is,bottom] .+= 1
    @test loads().Fy ≈ g.D
    u[is,top] .= 1.5g.dy/2
    u[is,bottom] .= 1.5g.dy/2
    v[left,js] .= -0.7g.dx/2
    v[right,js] .= -0.7g.dx/2
    # Uniform independently prescribed outward heat gradient on all four walls.
    for i in (left,right)
        T[i,js] .-= 3g.dx/2
    end
    for j in (bottom,top)
        T[is,j] .-= 3g.dy/2
    end
    r = loads()
    scale = rho*Uin^2*g.D/2
    @test r.Cd_viscous ≈ 3rho*nu*g.D/scale
    @test r.Cl_viscous ≈ -1.4rho*nu*g.D/scale
    @test r.Cd ≈ r.Cd_pressure+r.Cd_viscous
    @test r.Cl ≈ r.Cl_pressure+r.Cl_viscous
    @test r.Nu ≈ 3g.D/(Tw-Tinf)
    p .+= 100
    @test loads() == r
end

@testset "Whole-cycle statistics with variable steps" begin
    times = [i*0.027+0.003sin(i) for i in 0:2000]
    samples(amp) = [(tstar=t, Cl=amp(t)*sinpi(t/2), Cd=1.5+0.2cospi(t/2),
                     Nu=5+0.5sinpi(t/2)) for t in times]
    r = shedding_statistics(samples(t -> 2.0))
    @test r.cycles == 5
    @test r.St ≈ 0.25 atol=1e-6
    @test r.Cd_mean ≈ 1.5 atol=1e-5
    @test r.Cl_rms ≈ sqrt(2) atol=1e-5
    @test r.Nu_mean ≈ 5 atol=1e-5
    @test isnothing(shedding_statistics(samples(t -> 0.0)))
    @test isnothing(shedding_statistics(samples(t -> exp(0.05t))))
    @test isnothing(shedding_statistics(samples(t -> 2.0)[1:100]))
end

@testset "Symmetric projected flow gives zero lift" begin
    g = generate_grid(nD=4)
    fluid = fluid_indexing(g)
    op = fluid_pressure_operator(g, fluid; solver=:cholesky)
    Uin, rho, nu, Tinf, Tw = 0.1, 1000.0, 1e-5, 293.15, 310.0
    s = initialize_incompressible_flow(g, fluid, op; Uin, rho, scheme=:weno5)
    T = initialize_temperature(g; T0=Tinf,Tinf,Tw)
    for _ in 1:8
        s = direct_pressure_step(s.u,s.v,s.uf,s.vf,g,fluid,op;
                                 dt=0.001,nu,rho,Uin,scheme=:weno5)
        loads = cylinder_loads(s,T,g; rho,nu,Uin,Tw,Tinf)
        @test abs(loads.Cl) < 1e-10
        @test loads.Cd > 0
    end
end
