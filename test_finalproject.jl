using Test
include(joinpath(@__DIR__, "..", "finalproject.jl"))

@testset "Temperature transport without pressure" begin
    grid = generate_grid(; nD=4, upstream=2, downstream=3, side=2)
    fluid = fluid_indexing(grid)
    fields = initialize_fields(grid)
    faces = velocity_faces(fields.u, fields.v, grid)
    alpha = 1.4e-7
    dt = temperature_dt(faces.uf, faces.vf, grid, fluid;
                        alpha, form=:advective)
    T = initialize_temperature(grid)
    original = copy(T)
    values(A) = [A[I + CartesianIndex(1, 1)] for I in fluid.cells]

    # Obstacle-blocked velocities have nonzero divergence. A uniform passive
    # temperature must nevertheless remain uniform in the advective form.
    for _ in 1:50
        T = temperature_predictor(T, faces.uf, faces.vf, grid, fluid;
                                  dt, alpha, form=:advective)
    end
    @test maximum(abs.(T .- original)) < 1e-10

    # Transport a nonuniform field for many steps: no overshoot or undershoot.
    T = copy(original)
    for I in fluid.cells
        i, j = Tuple(I)
        T[i+1, j+1] = 300 + 5sin(i)*cos(j)
    end
    old = copy(T)
    lower, upper = extrema(values(T))
    for _ in 1:100
        T = temperature_predictor(T, faces.uf, faces.vf, grid, fluid;
                                  dt, alpha, form=:advective)
    end
    @test minimum(values(T)) >= lower - 1e-10
    @test maximum(values(T)) <= upper + 1e-10
    @test T[2:end-1, 2:end-1][grid.solid] == old[2:end-1, 2:end-1][grid.solid]

    # With no velocity, both forms reduce to insulated conservative diffusion.
    uf, vf = zero(faces.uf), zero(faces.vf)
    dt0 = temperature_dt(uf, vf, grid, fluid; alpha)
    Tc = temperature_predictor(old, uf, vf, grid, fluid; dt=dt0, alpha)
    Ta = temperature_predictor(old, uf, vf, grid, fluid;
                               dt=dt0, alpha, form=:advective)
    @test Tc == Ta
    @test sum(values(Tc)) ≈ sum(values(old))

    # Converging flow has two incoming faces at one cell but only one outgoing
    # face at each neighbor. The advective time-step bound must account for both.
    uf[3, 3], uf[4, 3] = 1.0, -1.0
    @test temperature_dt(uf, vf, grid, fluid; CFL=1, form=:advective) ≈ grid.dx/2
    @test temperature_dt(uf, vf, grid, fluid; CFL=1) ≈ grid.dx
    @test_throws ArgumentError temperature_dt(uf, vf, grid, fluid; form=:invalid)
    @test_throws ArgumentError temperature_predictor(old, uf, vf, grid, fluid;
                                                   dt, form=:invalid)
end

@testset "Constant-temperature heated square" begin
    grid = generate_grid(; nD=4, upstream=2, downstream=3, side=2)
    fluid = fluid_indexing(grid)
    Tinf, Tw = 293.15, 310.0
    Uin, Re, Pr = 0.1, 100.0, 0.71
    nu = Uin*grid.D/Re
    alpha = nu/Pr
    @test nu/alpha ≈ 0.71
    T = initialize_temperature(grid; T0=Tinf, Tinf, Tw)
    values(A) = [A[I + CartesianIndex(1, 1)] for I in fluid.cells]
    @test all(==(Tinf), values(T))
    @test all(==(Tw), T[2:end-1, 2:end-1][grid.solid])

    uf = zeros(grid.nx+1, grid.ny)
    vf = zeros(grid.nx, grid.ny+1)
    dt = temperature_dt(uf, vf, grid, fluid; alpha, CFL=1, Tinf, Tw)
    @test dt ≈ grid.dx^2/(6alpha) # Two far-field Dirichlet faces at inlet corners.
    dt *= 0.1
    Tnew = temperature_predictor(T, uf, vf, grid, fluid;
                                dt, alpha, form=:advective, Tinf, Tw)
    # The first-step heating must use the distance dx/2 on EACH wall.
    left, right = first(grid.ic)-1, last(grid.ic)+1
    bottom, top = first(grid.jc)-1, last(grid.jc)+1
    i, j = first(grid.ic), first(grid.jc)
    expected = Tinf + 2alpha*dt*(Tw-Tinf)/grid.dx^2
    for (ii, jj) in ((left, j), (right, j), (i, bottom), (i, top))
        @test Tnew[ii+1, jj+1] ≈ expected
    end
    # Integrated first-step heat input is exactly the sum over 4*nD wall faces.
    @test sum(values(Tnew) .- Tinf)*grid.dx*grid.dy ≈ 8grid.nD*alpha*dt*(Tw-Tinf)
    @test T == initialize_temperature(grid; T0=Tinf, Tinf, Tw)

    # Check prescribed outer face temperatures and the zero-gradient outlet.
    Tnew[2, 4] = 300.0
    Tnew[4, 2] = 301.0
    Tnew[4, end-1] = 302.0
    apply_temperature_bc!(Tnew, grid; Tinf, Tw)
    @test (Tnew[1, 4]+Tnew[2, 4])/2 ≈ Tinf
    @test (Tnew[4, 1]+Tnew[4, 2])/2 ≈ Tinf
    @test (Tnew[4, end]+Tnew[4, end-1])/2 ≈ Tinf
    @test Tnew[end, 2:end-1] == Tnew[end-1, 2:end-1]

    fields = initialize_fields(grid; Uin)
    faces = velocity_faces(fields.u, fields.v, grid)
    dt = temperature_dt(faces.uf, faces.vf, grid, fluid;
                        alpha, CFL=0.5, form=:advective, Tinf, Tw)
    lo, hi = 0.0, 0.0
    for _ in 1:300
        T = temperature_predictor(T, faces.uf, faces.vf, grid, fluid;
                                  dt, alpha, form=:advective, Tinf, Tw)
        Tmin, Tmax = extrema((values(T) .- Tinf)./(Tw-Tinf))
        lo, hi = min(lo, Tmin), max(hi, Tmax)
    end
    @test lo >= -1e-10
    @test 0 < hi <= 1+1e-10
    @test all(==(Tw), T[2:end-1, 2:end-1][grid.solid])
end
