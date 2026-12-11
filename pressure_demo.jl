include(joinpath(@__DIR__, "finalproject.jl"))

function run_pressure_demo(; nsteps::Int=3, nD::Int=2)
    nsteps >= 0 || throw(ArgumentError("nsteps must be nonnegative"))
    grid = generate_grid(; nD)
    fluid = fluid_indexing(grid)
    op = fluid_pressure_operator(grid, fluid; solver=:jacobi)
    Uin, nu, rho = 0.1, 1.0e-5, 1000.0
    state = initialize_incompressible_flow(grid, fluid, op;
                                          Uin, rho, walls=:noslip, divtol=1e-8)
    println("Pressure matrix size: ", size(op.A))
    println("Initial maximum divergence: ", state.maxdiv)
    pguess = nothing  # Initialization pressure is auxiliary.
    t = 0.0
    for step in 1:nsteps
        dt = momentum_dt(state.uf, state.vf, grid, fluid; nu, CFL=0.5)
        state = direct_pressure_step(state.u, state.v, state.uf, state.vf,
                                     grid, fluid, op;
                                     dt, nu, rho, Uin, pout=0.0, walls=:noslip,
                                     p0=pguess, divtol=1e-8, maxiter=200_000)
        pguess = state.pvec
        t += dt
        println("Step ", step, " | time = ", t,
                " | Jacobi iterations = ", state.iterations,
                " | max divergence = ", state.maxdiv)
    end
    return (; grid, fluid, state, time=t)
end

if abspath(PROGRAM_FILE) == @__FILE__
    result = run_pressure_demo()
end
