using Test
include(joinpath(@__DIR__, "..", "finalproject.jl"))

@testset "Sparse pressure operator and Jacobi" begin
    grid = generate_grid(; nD=2, upstream=1, downstream=2, side=1)
    fluid = fluid_indexing(grid)
    op = fluid_pressure_operator(grid, fluid)
    @test issparse(op.A)
    @test issymmetric(op.A)
    @test isposdef(Symmetric(op.A))
    @test op.A*ones(fluid.nfluid) ≈ op.outlet_weights

    # Manufactured field checks the assembled operator against independent
    # face gradients, including a nonzero outlet pressure and obstacle faces.
    pexact = [sin(i/3) + cos(j/4) for (i, j) in Tuple.(fluid.cells)]
    pout = 1.7
    gradients = pressure_face_gradients(pexact, grid, fluid; pout)
    @test op.A*pexact - op.outlet_weights*pout ≈
          -face_divergence(gradients.gx, gradients.gy, grid, fluid)
    rhs = op.A*pexact
    guess = zeros(fluid.nfluid)
    result = pressure_jacobi(op, rhs; p0=guess, atol=1e-7)
    @test maximum(abs, op.A*result.p-rhs) <= 1e-7
    @test result.p ≈ pexact atol=1e-9
    @test all(iszero, guess)
    @test pressure_jacobi(op, zeros(fluid.nfluid); maxiter=0).iterations == 0
    @test_throws ErrorException pressure_jacobi(op, rhs; maxiter=0)
    @test_throws DimensionMismatch pressure_jacobi(op, rhs; p0=zeros(2))
    @test_throws ArgumentError pressure_jacobi(op, rhs; atol=0)
end

@testset "Projected flow and scalar transport" begin
    grid = generate_grid(; nD=2, upstream=1, downstream=2, side=1)
    fluid = fluid_indexing(grid)
    jacobi = fluid_pressure_operator(grid, fluid; solver=:jacobi)
    direct = fluid_pressure_operator(grid, fluid; solver=:cholesky)
    Uin, rho, nu = 0.1, 1000.0, 1e-5
    state = initialize_incompressible_flow(grid, fluid, jacobi; Uin, rho)
    reference = initialize_incompressible_flow(grid, fluid, direct; Uin, rho)
    @test state.maxdiv <= 1e-8
    @test state.uf ≈ reference.uf atol=1e-9
    @test state.vf ≈ reference.vf atol=1e-9

    # A constant pressure offset at the outlet must not change velocities.
    shifted = initialize_incompressible_flow(grid, fluid, direct; Uin, rho, pout=7.0)
    @test shifted.uf ≈ reference.uf atol=1e-10
    @test shifted.vf ≈ reference.vf atol=1e-10
    @test shifted.pvec ≈ reference.pvec .+ 7.0

    Tinf, Tw = 293.15, 310.0
    alpha = nu/0.71
    T = initialize_temperature(grid; T0=Tinf, Tinf, Tw)
    Tmin, Tmax = 0.0, 0.0
    pguess = nothing
    for step in 1:8
        dt = min(momentum_dt(state.uf, state.vf, grid, fluid; nu),
                 temperature_dt(state.uf, state.vf, grid, fluid; alpha, Tinf, Tw))
        # Conservative transport preserves a uniform scalar when the stored
        # face velocities are solenoidal (no nonconservative correction needed).
        constant = initialize_temperature(grid; T0=Tinf)
        transported = temperature_predictor(constant, state.uf, state.vf, grid, fluid; dt)
        @test maximum(abs, transported-constant) < 1e-7
        T = temperature_predictor(T, state.uf, state.vf, grid, fluid; dt, alpha, Tinf, Tw)
        vals = [(T[I+CartesianIndex(1,1)]-Tinf)/(Tw-Tinf) for I in fluid.cells]
        Tmin, Tmax = min(Tmin, minimum(vals)), max(Tmax, maximum(vals))

        direct_step = direct_pressure_step(state.u, state.v, state.uf, state.vf,
                                           grid, fluid, direct; dt, nu, rho, Uin)
        state = direct_pressure_step(state.u, state.v, state.uf, state.vf,
                                     grid, fluid, jacobi; dt, nu, rho, Uin, p0=pguess)
        pguess = state.pvec
        @test state.maxdiv <= 1e-8
        @test state.uf ≈ direct_step.uf atol=1e-9
        @test state.vf ≈ direct_step.vf atol=1e-9
        @test state.pvec ≈ direct_step.pvec atol=1e-6
        @test all(state.uf[1, :] .≈ Uin)
        @test all(iszero, state.vf[:, 1]) && all(iszero, state.vf[:, end])
        @test sum(state.uf[1, :]) ≈ sum(state.uf[end, :]) atol=1e-8
        @test all(I -> begin
            i, j = Tuple(I)
            state.uf[i,j] == state.uf[i+1,j] == state.vf[i,j] == state.vf[i,j+1] == 0
        end, findall(grid.solid))
    end
    @test Tmin >= -1e-8
    @test 0 < Tmax <= 1+1e-8
end
