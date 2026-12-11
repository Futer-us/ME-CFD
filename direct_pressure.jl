using SparseArrays
using LinearAlgebra

# Geometry-specific open faces carry prescribed pressure; closed walls have zero normal gradient.
pressure_boundaries(grid) = (east=true, north=false)

"""
Assemble A = -div(grad(p)) on fluid cells. Interior fluid faces use the
two-point pressure difference, ensuring the same operator is used in the
face-velocity correction. Prescribed-pressure boundaries use the half-cell
distance. The square-cylinder grid uses the east outlet; a closed grid uses
a pressure gauge. Other boundaries have zero normal pressure gradient.
Choose :jacobi for debugging or :cholesky to factor this fixed SPD matrix once.
"""
function fluid_pressure_operator(grid, fluid; solver::Symbol=:jacobi)
    solver in (:jacobi, :cholesky) || throw(ArgumentError("Unknown pressure solver: $solver"))
    bc = pressure_boundaries(grid)
    rows, cols, vals = Int[], Int[], Float64[]
    diagonal = zeros(fluid.nfluid)
    outlet_weights = zeros(fluid.nfluid)
    for (k, I) in enumerate(fluid.cells)
        i, j = Tuple(I)
        for (di, dj, weight) in ((-1, 0, 1/grid.dx^2), (1, 0, 1/grid.dx^2),
                                 (0, -1, 1/grid.dy^2), (0, 1, 1/grid.dy^2))
            ni, nj = i+di, j+dj
            if 1 <= ni <= grid.nx && 1 <= nj <= grid.ny
                neighbor = fluid.id[ni, nj]
                if neighbor > 0
                    diagonal[k] += weight
                    push!(rows, k); push!(cols, neighbor); push!(vals, -weight)
                end
            elseif (ni == grid.nx+1 && bc.east) || (nj == grid.ny+1 && bc.north)
                outlet_weights[k] += 2weight
                diagonal[k] += 2weight
            end
        end
        # Rank-one pressure gauge for a closed cavity. Net wall flux is zero,
        # so summing the equations gives p[1]=0 without changing face fluxes.
        if k == 1 && !bc.east && !bc.north
            diagonal[k] += 1/grid.dx^2
        end
        push!(rows, k); push!(cols, k); push!(vals, diagonal[k])
    end
    A = sparse(rows, cols, vals, fluid.nfluid, fluid.nfluid)
    factor = solver == :cholesky ? cholesky(Symmetric(A)) : nothing
    return (; A, diagonal, outlet_weights, solver, factor)
end

function pressure_jacobi(op, rhs; p0=nothing, atol=1e-8, maxiter::Int=200_000)
    isfinite(atol) && atol > 0 || throw(ArgumentError("atol must be finite and positive"))
    maxiter >= 0 || throw(ArgumentError("maxiter must be nonnegative"))
    n = length(rhs)
    n > 0 && size(op.A) == (n, n) && length(op.diagonal) == n ||
        throw(DimensionMismatch("Pressure matrix, diagonal and RHS must agree"))
    all(x -> isfinite(x) && x > 0, op.diagonal) ||
        throw(ArgumentError("Jacobi requires a finite positive diagonal"))
    p = isnothing(p0) ? zeros(n) : Float64.(p0)
    length(p) == n || throw(DimensionMismatch("Wrong pressure length"))
    residual = zeros(n)
    for k in 0:maxiter
        mul!(residual, op.A, p)
        @. residual = rhs - residual
        err = maximum(abs, residual)
        isfinite(err) || error("Non-finite pressure residual")
        err <= atol && return (; p, iterations=k, residual=err)
        k == maxiter && error("Jacobi did not converge: residual=$err, target=$atol")
        # Residual was fully evaluated before updating any pressure entry.
        @. p = p + residual/op.diagonal
    end
end

function face_divergence(uf, vf, grid, fluid)
    size(uf) == (grid.nx+1, grid.ny) && size(vf) == (grid.nx, grid.ny+1) ||
        throw(DimensionMismatch("Wrong face velocity dimensions"))
    return [(uf[i+1, j]-uf[i, j])/grid.dx + (vf[i, j+1]-vf[i, j])/grid.dy
            for (i, j) in Tuple.(fluid.cells)]
end

function pressure_face_gradients(pvec, grid, fluid; pout=0.0)
    length(pvec) == fluid.nfluid || throw(DimensionMismatch("Wrong pressure length"))
    gx = zeros(grid.nx+1, grid.ny)
    gy = zeros(grid.nx, grid.ny+1)
    for j in 1:grid.ny, i in 2:grid.nx
        left, right = fluid.id[i-1, j], fluid.id[i, j]
        if left > 0 && right > 0
            gx[i, j] = (pvec[right]-pvec[left])/grid.dx
        end
    end
    bc = pressure_boundaries(grid)
    if bc.east
        for j in 1:grid.ny
            gx[end,j] = 2*(pout-pvec[fluid.id[grid.nx,j]])/grid.dx
        end
    end
    if bc.north
        for i in 1:grid.nx
            gy[i,end] = 2*(pout-pvec[fluid.id[i,grid.ny]])/grid.dy
        end
    end
    for j in 2:grid.ny, i in 1:grid.nx
        bottom, top = fluid.id[i, j-1], fluid.id[i, j]
        if bottom > 0 && top > 0
            gy[i, j] = (pvec[top]-pvec[bottom])/grid.dy
        end
    end
    return (; gx, gy)
end

function pressure_field(pvec, grid, fluid; pout=0.0)
    p = zeros(grid.nx+2, grid.ny+2)
    for (k, I) in enumerate(fluid.cells)
        p[I + CartesianIndex(1, 1)] = pvec[k]
    end
    p[1, 2:end-1] .= p[2, 2:end-1]
    bc = pressure_boundaries(grid)
    p[end, 2:end-1] .= bc.east ? 2pout .- p[end-1, 2:end-1] : p[end-1, 2:end-1]
    p[:, 1] .= p[:, 2]
    p[:, end] .= bc.north ? 2pout .- p[:, end-1] : p[:, end-1]
    return p
end

"""
Nonincremental pressure projection: solve A*p = -rho/dt*div(u*) + outlet BC.
Correct face fluxes directly, and cell velocities with averaged face gradients.
Cell velocities are for momentum; projected faces are retained for transport.
With this sign convention, div(u_new) = -dt/rho * (rhs - A*p).
"""
function project_velocity(ustar, vstar, ufstar, vfstar, grid, fluid, op;
                          dt, rho=1000.0, Uin=0.1, pout=0.0, walls=:noslip,
                          p0=nothing, divtol=1e-8, maxiter=200_000)
    isfinite(dt) && dt > 0 || throw(ArgumentError("dt must be finite and positive"))
    isfinite(rho) && rho > 0 || throw(ArgumentError("rho must be finite and positive"))
    isfinite(divtol) && divtol > 0 || throw(ArgumentError("divtol must be finite and positive"))
    isfinite(pout) || throw(ArgumentError("pout must be finite"))
    divstar = face_divergence(ufstar, vfstar, grid, fluid)
    rhs = -(rho/dt).*divstar .+ op.outlet_weights.*pout
    # Reserve margin for floating-point error in the velocity correction.
    atol = 0.1*rho/dt*divtol
    solution = if op.solver == :jacobi
        pressure_jacobi(op, rhs; p0, atol, maxiter)
    else
        p = op.factor \ rhs
        residual = maximum(abs, rhs - op.A*p)
        isfinite(residual) && residual <= atol ||
            error("Direct pressure residual $residual exceeds target $atol")
        (; p, iterations=1, residual)
    end
    pvec = solution.p
    gradients = pressure_face_gradients(pvec, grid, fluid; pout)
    uf = ufstar .- (dt/rho).*gradients.gx
    vf = vfstar .- (dt/rho).*gradients.gy
    u, v = copy(ustar), copy(vstar)
    for I in fluid.cells
        i, j = Tuple(I)
        u[i+1, j+1] -= dt/rho*(gradients.gx[i, j]+gradients.gx[i+1, j])/2
        v[i+1, j+1] -= dt/rho*(gradients.gy[i, j]+gradients.gy[i, j+1])/2
    end
    apply_viscous_bc!(u, v, grid; Uin, walls)
    # Do NOT replace uf,vf by velocity_faces(u,v,grid) after this correction.
    maxdiv = maximum(abs, face_divergence(uf, vf, grid, fluid))
    isfinite(maxdiv) && maxdiv <= divtol ||
        error("Projected divergence $maxdiv exceeds target $divtol")
    p = pressure_field(pvec, grid, fluid; pout)
    return (; u, v, p, pvec, uf, vf, maxdiv,
            iterations=solution.iterations, residual=solution.residual)
end

function initialize_incompressible_flow(grid, fluid, op;
                                        Uin=0.1, rho=1000.0, walls=:noslip,
                                        divtol=1e-8, maxiter=200_000, pout=0.0, scheme=:upwind, startup_seed=0.0)
    fields = initialize_fields(grid; Uin)
    isfinite(startup_seed) || throw(ArgumentError("startup_seed must be finite"))
    if !iszero(startup_seed)
        for I in fluid.cells
            i, j = Tuple(I)
            r2 = (grid.x[i]/grid.D-2)^2 + (grid.y[j]/grid.D)^2
            fields.v[i+1,j+1] = startup_seed*Uin*exp(-4r2)
        end
    end
    apply_viscous_bc!(fields.u, fields.v, grid; Uin, walls)
    faces = velocity_faces(fields.u, fields.v, grid; high_order=scheme != :upwind)
    # The dt=1 pressure is auxiliary: its gradient initializes solenoidal fluxes,
    # and must not be interpreted as the physical pressure at t=0.
    return project_velocity(fields.u, fields.v, faces.uf, faces.vf, grid, fluid, op;
                            dt=1.0, rho, Uin, pout, walls, divtol, maxiter)
end

function direct_pressure_step(u, v, uf, vf, grid, fluid, op;
                              dt, nu, rho=1000.0, Uin=0.1, pout=0.0,
                              walls=:noslip, p0=nothing, divtol=1e-8, maxiter=200_000, scheme=:upwind)
    pred = momentum_predictor(u, v, grid, fluid;
                              dt, nu, Uin, walls, scheme, transport_faces=(; uf, vf))
    predicted_faces = velocity_faces(pred.ustar, pred.vstar, grid; high_order=scheme != :upwind)
    return project_velocity(pred.ustar, pred.vstar,
                            predicted_faces.uf, predicted_faces.vf, grid, fluid, op;
                            dt, rho, Uin, pout, walls, p0, divtol, maxiter)
end
