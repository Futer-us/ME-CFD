# Save figures without requiring a GUI when run from the terminal.
if !isinteractive() && !haskey(ENV, "GKSwstype")
    ENV["GKSwstype"] = "100"
end
using Plots
using Printf
function generate_grid(; D::Real=0.01, nD::Int=20,
                       upstream::Int=5, downstream::Int=15, side::Int=5)

    isfinite(D) && D > 0 ||
        throw(ArgumentError("D must be finite and positive"))
    nD > 0 ||
        throw(ArgumentError("nD must be positive"))
    min(upstream, downstream, side) > 0 ||
        throw(ArgumentError("Boundary distances must be positive"))

    D = Float64(D)
    dx = D / nD
    dy = dx

    # Total number of cells.
    nx = (upstream + 1 + downstream) * nD
    ny = (2 * side + 1) * nD

    # Cell-face coordinates.
    xf = collect(-upstream*nD:(1 + downstream)*nD) .* dx
    yf = collect(-side*nD:(1 + side)*nD) .* dy .- D/2

    # Cell-center coordinates: u, v, p, T are stored here.
    x = (xf[1:end-1] .+ xf[2:end]) ./ 2
    y = (yf[1:end-1] .+ yf[2:end]) ./ 2

    # Index ranges occupied by the square cylinder.
    ic = (upstream*nD + 1):((upstream + 1)*nD)
    jc = (side*nD + 1):((side + 1)*nD)

    # true = solid cell; false = fluid cell.
    solid = falses(nx, ny)
    solid[ic, jc] .= true

    return (; D, nD, nx, ny, dx, dy, x, y, xf, yf,
            solid, ic, jc, blockage=D/(yf[end] - yf[1]))
end

function initialize_fields(grid; Uin::Real=0.1)
    isfinite(Uin) && Uin > 0 ||
        throw(ArgumentError("Uin must be finite and positive"))

    u = fill(Float64(Uin), grid.nx + 2, grid.ny + 2)
    v = zeros(grid.nx + 2, grid.ny + 2)
    p = zeros(grid.nx + 2, grid.ny + 2)

    apply_velocity_bc!(u, v, grid; Uin=Uin)

    return (; u, v, p)
end

function apply_velocity_bc!(u, v, grid; Uin::Real=0.1)
    nx, ny = grid.nx, grid.ny

    expected = (nx + 2, ny + 2)
    size(u) == size(v) == expected ||
        throw(DimensionMismatch("Velocity arrays must have size $expected"))

    for j in 2:ny+1
        # Left: u = Uin, v = 0 at the inlet face.
        u[1, j] = 2*Uin - u[2, j]
        v[1, j] = -v[2, j]

        # Right: du/dx = dv/dx = 0.
        u[nx+2, j] = u[nx+1, j]
        v[nx+2, j] = v[nx+1, j]
    end

    for i in 2:nx+1
        # Bottom: du/dy = 0, v = 0.
        u[i, 1] = u[i, 2]
        v[i, 1] = -v[i, 2]

        # Top: du/dy = 0, v = 0.
        u[i, ny+2] = u[i, ny+1]
        v[i, ny+2] = -v[i, ny+1]
    end

    # Storage placeholders inside the cylinder.
    # These cells must be excluded from fluid updates.
    for j in 1:ny, i in 1:nx
        if grid.solid[i, j]
            u[i+1, j+1] = 0.0
            v[i+1, j+1] = 0.0
        end
    end

    return nothing
end

include(joinpath(@__DIR__, "weno_convection.jl"))

function velocity_faces(u, v, grid; high_order=false)
    nx, ny = grid.nx, grid.ny

    uf = zeros(nx + 1, ny)  # Normal velocity on vertical faces
    vf = zeros(nx, ny + 1)  # Normal velocity on horizontal faces

    # Interpolate from neighboring cell centers.
    for j in 1:ny, i in 1:nx+1
        uf[i, j] = (u[i, j+1] + u[i+1, j+1]) / 2
    end

    for j in 1:ny+1, i in 1:nx
        vf[i, j] = (v[i+1, j] + v[i+1, j+1]) / 2
    end

    # Fourth-order centered face averages from four fluid cell averages.
    if high_order
        for j in 1:ny, i in 3:nx-1
            if !any(@view grid.solid[i-2:i+1, j])
                uf[i,j] = (7*(u[i,j+1]+u[i+1,j+1])-u[i-1,j+1]-u[i+2,j+1])/12
            end
        end
        for j in 3:ny-1, i in 1:nx
            if !any(@view grid.solid[i, j-2:j+1])
                vf[i,j] = (7*(v[i+1,j]+v[i+1,j+1])-v[i+1,j-1]-v[i+1,j+2])/12
            end
        end
    end

    # Block all faces touching solid cells.
    for j in 1:ny, i in 1:nx
        if grid.solid[i, j]
            uf[i, j]   = 0.0
            uf[i+1, j] = 0.0
            vf[i, j]   = 0.0
            vf[i, j+1] = 0.0
        end
    end

    return (; uf, vf)
end

# ------------------------------------------------------------
# 1. Assign equation numbers to fluid cells only.
# ------------------------------------------------------------
function fluid_indexing(grid)
    cells = findall(.!grid.solid)
    id = zeros(Int, grid.nx, grid.ny)

    for (k, I) in enumerate(cells)
        id[I] = k
    end

    # id[i,j] = 0 means solid.
    # cells[k] gives the grid location of fluid unknown k.
    return (; id, cells, nfluid=length(cells))
end


# ------------------------------------------------------------
# 2. Estimate a time step for explicit upwind convection.
# ------------------------------------------------------------
function convection_dt(uf, vf, grid, fluid; CFL::Real=0.5)
    isfinite(CFL) && 0 < CFL <= 1 ||
        throw(ArgumentError("CFL must be in (0, 1]"))

    max_rate = 0.0

    for I in fluid.cells
        i, j = Tuple(I)

        # Sum the outgoing normal velocities divided by spacing.
        rate_x = (
            max(uf[i+1, j], 0.0) +
            max(-uf[i, j], 0.0)
        ) / grid.dx

        rate_y = (
            max(vf[i, j+1], 0.0) +
            max(-vf[i, j], 0.0)
        ) / grid.dy

        max_rate = max(max_rate, rate_x + rate_y)
    end

    return max_rate > 0 ? CFL / max_rate : Inf
end


# ------------------------------------------------------------
# 3. Compute one pressure-free convection predictor.
#
# For q = u or v:
#
# qstar = q - dt * [d(uf*q_face)/dx + d(vf*q_face)/dy]
#
# u and v include one ghost-cell layer.
# Physical cell (i,j) is stored at array index (i+1,j+1).
# ------------------------------------------------------------
function convection_predictor(
    u, v, grid, fluid;
    dt::Real,
    Uin::Real=0.1,
    transport_faces=nothing,
    scheme::Symbol=:upwind
)
    isfinite(dt) && dt > 0 ||
        throw(ArgumentError("dt must be finite and positive"))

    isfinite(Uin) && Uin > 0 ||
        throw(ArgumentError("Uin must be finite and positive"))

    nx, ny = grid.nx, grid.ny
    dx, dy = grid.dx, grid.dy

    # Preserve the input fields.
    un = copy(u)
    vn = copy(v)

    # Refresh known boundary/ghost values.
    apply_velocity_bc!(un, vn, grid; Uin=Uin)

    # Interpolate normal face velocities.
    # The Step 2 function blocks faces touching solid cells.
    # After projection, corrected face fluxes are authoritative. Rebuilding
    # them from cell velocities would discard discrete mass conservation.
    faces = isnothing(transport_faces) ? velocity_faces(un, vn, grid; high_order=scheme != :upwind) : transport_faces
    uf, vf = faces.uf, faces.vf
    size(uf) == (nx+1, ny) && size(vf) == (nx, ny+1) ||
        throw(DimensionMismatch("Wrong transport face dimensions"))

    Fxu, Fxv = transport_fluxes((un, vn), uf, grid, 1, scheme; inlet=(Uin, 0.0))
    Fyu, Fyv = transport_fluxes((un, vn), vf, grid, 2, scheme)

    # Forward Euler: advance fluid cells only.
    # All fluxes above were evaluated from the old fields.
    # --------------------------------------------------------
    ustar = copy(un)
    vstar = copy(vn)

    for I in fluid.cells
        i, j = Tuple(I)

        convection_u =
            (Fxu[i+1, j] - Fxu[i, j]) / dx +
            (Fyu[i, j+1] - Fyu[i, j]) / dy

        convection_v =
            (Fxv[i+1, j] - Fxv[i, j]) / dx +
            (Fyv[i, j+1] - Fyv[i, j]) / dy

        ustar[i+1, j+1] =
            un[i+1, j+1] - dt * convection_u

        vstar[i+1, j+1] =
            vn[i+1, j+1] - dt * convection_v
    end

    # Refresh ghost values for the predicted fields.
    apply_velocity_bc!(ustar, vstar, grid; Uin=Uin)

    return (; ustar, vstar)
end

function apply_viscous_bc!(
    u, v, grid;
    Uin=0.1,
    walls::Symbol=:noslip
)
    walls in (:noslip, :slip) ||
        throw(ArgumentError("walls must be :noslip or :slip"))

    # Existing function handles inlet, outlet and normal wall velocity.
    apply_velocity_bc!(u, v, grid; Uin=Uin)

    if walls == :noslip
        for i in 2:grid.nx+1
            u[i, 1] = -u[i, 2]
            u[i, grid.ny+2] = -u[i, grid.ny+1]
        end
    end

    # v is already reflected at top/bottom by apply_velocity_bc!.
    return nothing
end

function viscous_laplacian(q, grid, fluid)
    Lq = zeros(size(q))
    nx, ny = grid.nx, grid.ny

    for I in fluid.cells
        i, j = Tuple(I)

        # Array indices, accounting for the outer ghost layer.
        ii, jj = i+1, j+1
        qP = q[ii, jj]

        # Cylinder neighbor: use a virtual no-slip ghost.
        # Otherwise: use the neighboring fluid or outer ghost value.
        qE = (i < nx && grid.solid[i+1, j]) ?
             -qP : q[ii+1, jj]

        qW = (i > 1 && grid.solid[i-1, j]) ?
             -qP : q[ii-1, jj]

        qN = (j < ny && grid.solid[i, j+1]) ?
             -qP : q[ii, jj+1]

        qS = (j > 1 && grid.solid[i, j-1]) ?
             -qP : q[ii, jj-1]

        Lq[ii, jj] =
            (qE - 2*qP + qW)/grid.dx^2 +
            (qN - 2*qP + qS)/grid.dy^2
    end

    return Lq
end

function momentum_predictor(
    u, v, grid, fluid;
    dt::Real,
    nu::Real,
    Uin::Real=0.1,
    walls::Symbol=:noslip,
    transport_faces=nothing,
    scheme::Symbol=:upwind
)
    isfinite(nu) && nu >= 0 ||
        throw(ArgumentError("nu must be finite and nonnegative"))

    isfinite(dt) && dt > 0 ||
        throw(ArgumentError("dt must be finite and positive"))

    isfinite(Uin) && Uin > 0 ||
        throw(ArgumentError("Uin must be finite and positive"))

    # Old velocity fields with viscous boundary conditions.
    un, vn = copy(u), copy(v)
    apply_viscous_bc!(un, vn, grid; Uin=Uin, walls=walls)

    # Existing explicit convection step.
    pred = convection_predictor(
        un, vn, grid, fluid;
        dt, Uin, transport_faces, scheme
    )

    ustar, vstar = pred.ustar, pred.vstar

    # Viscosity also uses OLD velocities.
    Lu = viscous_laplacian(un, grid, fluid)
    Lv = viscous_laplacian(vn, grid, fluid)

    for I in fluid.cells
        i, j = Tuple(I)

        ustar[i+1, j+1] += dt*nu*Lu[i+1, j+1]
        vstar[i+1, j+1] += dt*nu*Lv[i+1, j+1]
    end

    apply_viscous_bc!(
        ustar, vstar, grid;
        Uin=Uin, walls=walls
    )

    return (; ustar, vstar)
end

function momentum_dt(
    uf, vf, grid, fluid;
    nu::Real,
    CFL::Real=0.5
)
    isfinite(nu) && nu >= 0 ||
        throw(ArgumentError("nu must be finite and nonnegative"))

    isfinite(CFL) && 0 < CFL <= 1 ||
        throw(ArgumentError("CFL must be in (0, 1]"))

    nx, ny = grid.nx, grid.ny
    max_rate = 0.0

    for I in fluid.cells
        i, j = Tuple(I)

        adv =
            (max(uf[i+1, j], 0.0) +
             max(-uf[i, j], 0.0))/grid.dx +
            (max(vf[i, j+1], 0.0) +
             max(-vf[i, j], 0.0))/grid.dy

        # Diffusion loss weights:
        # fluid neighbor = 1
        # prescribed-velocity boundary = 2
        # zero-gradient outlet = 0
        wE = i == nx ? 0.0 : (grid.solid[i+1, j] ? 2.0 : 1.0)
        wW = i == 1  ? 2.0 : (grid.solid[i-1, j] ? 2.0 : 1.0)
        wN = j == ny ? 2.0 : (grid.solid[i, j+1] ? 2.0 : 1.0)
        wS = j == 1  ? 2.0 : (grid.solid[i, j-1] ? 2.0 : 1.0)

        diff = nu * (
            (wE + wW)/grid.dx^2 +
            (wN + wS)/grid.dy^2
        )

        max_rate = max(max_rate, adv + diff)
    end

    return max_rate > 0 ? CFL/max_rate : Inf
end

include(joinpath(@__DIR__, "direct_pressure.jl"))
include(joinpath(@__DIR__, "cylinder_diagnostics.jl"))

function apply_temperature_bc!(T, grid; Tinf=nothing, Tw=nothing)
    nx, ny = grid.nx, grid.ny

    size(T) == (nx + 2, ny + 2) ||
        throw(DimensionMismatch("T must include one ghost-cell layer"))

    isnothing(Tinf) || isfinite(Tinf) || throw(ArgumentError("Tinf must be finite"))
    isnothing(Tw) || isfinite(Tw) || throw(ArgumentError("Tw must be finite"))

    # Prescribed free-stream temperature at the inlet; zero-gradient outlet.
    # Omitting Tinf retains the original insulated outer boundaries for tests.
    for j in 2:ny+1
        T[1, j] = isnothing(Tinf) ? T[2, j] : 2*Tinf - T[2, j]
        T[nx+2, j] = T[nx+1, j]
    end

    # Top/bottom are far-field boundaries at Tinf when specified.
    for i in 1:nx+2
        T[i, 1] = isnothing(Tinf) ? T[i, 2] : 2*Tinf - T[i, 2]
        T[i, ny+2] = isnothing(Tinf) ? T[i, ny+1] : 2*Tinf - T[i, ny+1]
    end

    # Solid storage is for display only. The wall flux uses the half-cell
    # distance to the surface, rather than a solid-cell center temperature.
    if !isnothing(Tw)
        for I in findall(grid.solid)
            T[I + CartesianIndex(1, 1)] = Tw
        end
    end
    return nothing
end


function initialize_temperature(grid; T0::Real=293.15, Tinf=nothing, Tw=nothing)
    isfinite(T0) ||
        throw(ArgumentError("T0 must be finite"))

    T = fill(Float64(T0), grid.nx + 2, grid.ny + 2)
    apply_temperature_bc!(T, grid; Tinf, Tw)

    return T
end

function temperature_predictor(
    T, uf, vf, grid, fluid;
    dt::Real,
    alpha::Real=0.0,
    form::Symbol=:conservative,
    scheme::Symbol=:upwind,
    Tinf=nothing,
    Tw=nothing
)
    form in (:conservative, :advective) ||
        throw(ArgumentError("form must be :conservative or :advective"))
    isfinite(dt) && dt > 0 ||
        throw(ArgumentError("dt must be finite and positive"))

    isfinite(alpha) && alpha >= 0 ||
        throw(ArgumentError("alpha must be finite and nonnegative"))

    nx, ny = grid.nx, grid.ny
    dx, dy = grid.dx, grid.dy

    size(uf) == (nx+1, ny) ||
        throw(DimensionMismatch("uf must have size (nx+1, ny)"))
    size(vf) == (nx, ny+1) ||
        throw(DimensionMismatch("vf must have size (nx, ny+1)"))

    # Use old temperature throughout this Euler step.
    Tn = copy(T)
    apply_temperature_bc!(Tn, grid; Tinf, Tw)

    farfield = isnothing(Tinf) ? nothing : (Tinf,)
    Fx = only(transport_fluxes((Tn,), uf, grid, 1, scheme; farfield))
    Fy = only(transport_fluxes((Tn,), vf, grid, 2, scheme; farfield))

    # Vertical-face fluxes.
    for j in 1:ny, i in 1:nx+1
        solidL = i > 1 && grid.solid[i-1, j]
        solidR = i <= nx && grid.solid[i, j]

        if solidL || solidR
            # No penetration, but heat diffuses from a constant-temperature
            # wall over dx/2. Both-solid faces carry no flux.
            if !isnothing(Tw) && xor(solidL, solidR)
                Fx[i, j] = solidL ? 2*alpha*(Tw - Tn[i+1, j+1])/dx :
                                   2*alpha*(Tn[i, j+1] - Tw)/dx
            end
            continue
        end

        TL = Tn[i, j+1]
        TR = Tn[i+1, j+1]
        Fx[i, j] -= alpha*(TR - TL)/dx
    end

    # Horizontal-face fluxes.
    for j in 1:ny+1, i in 1:nx
        solidB = j > 1 && grid.solid[i, j-1]
        solidT = j <= ny && grid.solid[i, j]

        if solidB || solidT
            if !isnothing(Tw) && xor(solidB, solidT)
                Fy[i, j] = solidB ? 2*alpha*(Tw - Tn[i+1, j+1])/dy :
                                   2*alpha*(Tn[i+1, j] - Tw)/dy
            end
            continue
        end

        TB = Tn[i+1, j]
        TT = Tn[i+1, j+1]
        Fy[i, j] -= alpha*(TT - TB)/dy
    end

    # Advance only fluid cells.
    Tnew = copy(Tn)

    for I in fluid.cells
        i, j = Tuple(I)

        Tnew[i+1, j+1] = Tn[i+1, j+1] - dt * (
            (Fx[i+1, j] - Fx[i, j])/dx +
            (Fy[i, j+1] - Fy[i, j])/dy
        )

        if form == :advective
            # div(u*T) - T*div(u) = u dot grad(T).
            # Use this passive-temperature equation for prescribed velocities
            # that need not be divergence-free. This is not an energy-conserving
            # incompressible flow solver; no pressure equation is introduced.
            aW = i > 1 && grid.solid[i-1, j] ? 0.0 : uf[i, j]
            aE = i < nx && grid.solid[i+1, j] ? 0.0 : uf[i+1, j]
            bS = j > 1 && grid.solid[i, j-1] ? 0.0 : vf[i, j]
            bN = j < ny && grid.solid[i, j+1] ? 0.0 : vf[i, j+1]
            div_u = (aE - aW)/dx + (bN - bS)/dy
            Tnew[i+1, j+1] += dt * Tn[i+1, j+1] * div_u
        end
    end

    apply_temperature_bc!(Tnew, grid; Tinf, Tw)

    return Tnew
end

function temperature_dt(
    uf, vf, grid, fluid;
    alpha::Real=0.0,
    CFL::Real=0.5,
    form::Symbol=:conservative,
    Tinf=nothing,
    Tw=nothing
)
    form in (:conservative, :advective) ||
        throw(ArgumentError("form must be :conservative or :advective"))
    isfinite(alpha) && alpha >= 0 ||
        throw(ArgumentError("alpha must be finite and nonnegative"))

    isfinite(CFL) && 0 < CFL <= 1 ||
        throw(ArgumentError("CFL must be in (0, 1]"))

    nx, ny = grid.nx, grid.ny
    max_rate = 0.0

    for I in fluid.cells
        i, j = Tuple(I)

        aW = i > 1 && grid.solid[i-1, j] ? 0.0 : uf[i, j]
        aE = i < nx && grid.solid[i+1, j] ? 0.0 : uf[i+1, j]
        bS = j > 1 && grid.solid[i, j-1] ? 0.0 : vf[i, j]
        bN = j < ny && grid.solid[i, j+1] ? 0.0 : vf[i, j+1]

        # The advective form has an INCOMING-flux diagonal coefficient;
        # the conservative form has an outgoing-flux coefficient.
        rate = if form == :advective
            (max(aW, 0.0) + max(-aE, 0.0))/grid.dx +
            (max(bS, 0.0) + max(-bN, 0.0))/grid.dy
        else
            (max(aE, 0.0) + max(-aW, 0.0))/grid.dx +
            (max(bN, 0.0) + max(-bS, 0.0))/grid.dy
        end

        # Fixed-temperature faces are half a cell away (weight 2).
        # Insulated faces contribute 0; neighboring fluid cells contribute 1.
        outer_weight = isnothing(Tinf) ? 0.0 : 2.0
        wall_weight = isnothing(Tw) ? 0.0 : 2.0
        wW = i == 1  ? outer_weight : (grid.solid[i-1, j] ? wall_weight : 1.0)
        wE = i == nx ? 0.0          : (grid.solid[i+1, j] ? wall_weight : 1.0)
        wS = j == 1  ? outer_weight : (grid.solid[i, j-1] ? wall_weight : 1.0)
        wN = j == ny ? outer_weight : (grid.solid[i, j+1] ? wall_weight : 1.0)
        rate += alpha*((wW + wE)/grid.dx^2 + (wS + wN)/grid.dy^2)

        max_rate = max(max_rate, rate)
    end

    return max_rate > 0 ? CFL/max_rate : Inf
end

function temperature_map(T, grid, t; Tinf=293.15, Tw=310.0, Uin=0.1)
    values = permutedims((T[2:end-1, 2:end-1] .- Tinf) ./ (Tw-Tinf))
    values[permutedims(grid.solid)] .= NaN
    fig = heatmap(
        grid.x ./ grid.D, grid.y ./ grid.D, values;
        xlabel="x / D", ylabel="y / D",
        title=@sprintf("T* | t = %.2f s | t* = %.1f", t, t*Uin/grid.D),
        c=:inferno, clims=(0, 1), colorbar_title="T*",
        aspect_ratio=:equal, xlims=(grid.xf[1], grid.xf[end])./grid.D,
        ylims=(grid.yf[1], grid.yf[end])./grid.D, legend=false, colorbar=true
    )
    plot!(fig, Shape([0, 1, 1, 0], [-0.5, -0.5, 0.5, 0.5]);
          color=:gray, linecolor=:white, linewidth=1, label="")
    return fig
end

function temperature_view(T, grid, t; Re, Pr, Uin, Tinf, Tw)
    map = temperature_map(T, grid, t; Tinf, Tw, Uin)
    profiles = plot(; xlabel="x / D", ylabel="T* = (T - Tinf) / (Tw - Tinf)",
                    title="Temperature along two horizontal cuts",
                    xlims=(grid.xf[1], grid.xf[end])./grid.D,
                    ylims=(-0.03, 1.03), legend=:topright)
    for (ycut, label, color) in ((0.0, "y / D ~ 0 (through cylinder)", :royalblue),
                                (0.6, "y / D ~ 0.6 (above cylinder)", :darkorange))
        j = argmin(abs.(grid.y ./ grid.D .- ycut))
        values = (T[2:end-1, j+1] .- Tinf) ./ (Tw-Tinf)
        values[grid.solid[:, j]] .= NaN
        plot!(profiles, grid.x ./ grid.D, values; label, color, linewidth=2)
    end
    return plot(map, profiles; layout=(2, 1), size=(1000, 800),
                plot_title=@sprintf("Heated square | pressure projection | Re = %.0f | Pr = %.2f", Re, Pr),
                margin=5Plots.mm)
end

function flow_view(state, grid, t; Uin, rho)
    panels = Plots.Plot[]
    speed = sqrt.(state.u.^2 .+ state.v.^2)./Uin
    pressure = state.p./(rho*Uin^2)
    for (field, title, palette, label) in
        ((speed, "Speed / Uinf", :viridis, "|u| / Uinf"),
         (pressure, "Pressure / (rho Uinf^2)", :balance, "p / (rho Uinf^2)"))
        values = permutedims(field[2:end-1, 2:end-1])
        values[permutedims(grid.solid)] .= NaN
        finite_values = filter(isfinite, values)
        color_limits = field === pressure ?
            (-max(maximum(abs, finite_values), eps()), max(maximum(abs, finite_values), eps())) :
            (0.0, max(maximum(finite_values), eps()))
        panel = heatmap(grid.x./grid.D, grid.y./grid.D, values;
                        xlabel="x / D", ylabel="y / D", title, c=palette,
                        colorbar_title=label, aspect_ratio=:equal,
                        xlims=(grid.xf[1], grid.xf[end])./grid.D,
                        ylims=(grid.yf[1], grid.yf[end])./grid.D,
                        clims=color_limits, legend=false, colorbar=true)
        plot!(panel, Shape([0, 1, 1, 0], [-0.5, -0.5, 0.5, 0.5]);
              color=:gray, linecolor=:white, label="")
        push!(panels, panel)
    end
    return plot(panels...; layout=(2, 1), size=(1000, 800), margin=5Plots.mm,
                plot_title=@sprintf("Projected flow | t = %.2f s | max div = %.2e 1/s", t, state.maxdiv))
end

"""
    run_visualization(; Re=100.0, Pr=0.71, Tinf=293.15, Tw=310.0, ...)

Advance explicit convection/diffusion, then solve a nonincremental pressure
projection at every step. Initialize face velocities by an auxiliary projection.
Both momentum and conservative temperature transport use the projected face
velocities from the previous time level. The time step is recomputed each step.
Pressure is zero at the outlet with homogeneous Neumann conditions elsewhere.
The inlet velocity is fixed; outer top/bottom and cylinder walls are no-slip.
The pressure solve uses cached sparse Cholesky by default; select
pressure_solver=:jacobi on a coarse grid to use the Jacobi teaching solver.
Initial fluid and inlet/far-field temperature: Tinf. All four cylinder walls:
Tw, enforced by diffusion across the half-cell distance. Outlet: dT/dx = 0.
Computations use physical units; plots show x/D, y/D, t* = t*Uin/D and
T* = (T-Tinf)/(Tw-Tinf). Ghost/solid cells are excluded from reported extrema.
nu = Uin*D/Re and alpha = nu/Pr. Re=100 is an adjustable demonstration choice.
The temperature is never clipped; bounds are recorded after every substep.
startup_seed sets the peak initial transverse velocity as a fraction of Uin:
v/Uin = startup_seed * exp(-4*((x/D-2)^2+(y/D)^2)), applied before projection.
The default zero preserves a symmetric start. cylinder_history.csv records
physical-step loads per unit span, their coefficients, and four-wall mean Nu.
shedding_statistics.txt and lift_history.png identify the averaging window
when the lift history contains five consecutive settled cycles.

Momentum and temperature independently select :weno5 (Jiang-Shu weights),
:linear5 (optimal fixed weights), or :upwind. The high-order schemes use an
upwind closure where a full fluid stencil is unavailable. The time integrator
is forward Euler and the diffusion and projection operators are second order.
"""
function run_visualization(;
    Re::Real=100.0,
    Pr::Real=0.71,
    Tinf::Real=293.15,
    Tw::Real=310.0,
    Uin::Real=0.1,
    rho::Real=1000.0,
    momentum_scheme::Symbol=:weno5,
    temperature_scheme::Symbol=:weno5,
    startup_seed::Real=0.0,
    pressure_solver::Symbol=:cholesky,
    divtol::Real=1e-8,
    maxiter::Int=200_000,
    tend::Real=1.5,
    nframes::Int=61,
    nD::Int=20,
    upstream::Int=5, downstream::Int=15, side::Int=5,
    fps::Int=15,
    output_dir=joinpath(@__DIR__, "finalproject_output", "$(momentum_scheme)_$(temperature_scheme)"),
    show_plot::Bool=isinteractive()
)
    isfinite(tend) && tend > 0 || throw(ArgumentError("tend must be finite and positive"))
    nframes >= 2 || throw(ArgumentError("nframes must be at least 2"))
    fps > 0 || throw(ArgumentError("fps must be positive"))
    isfinite(Re) && Re > 0 || throw(ArgumentError("Re must be finite and positive"))
    isfinite(Pr) && Pr > 0 || throw(ArgumentError("Pr must be finite and positive"))
    isfinite(Tinf) && isfinite(Tw) && Tw > Tinf ||
        throw(ArgumentError("Heated-cylinder temperatures must satisfy finite Tw > Tinf"))

    check_convection_scheme(momentum_scheme)
    check_convection_scheme(temperature_scheme)
    grid = generate_grid(; nD, upstream, downstream, side)
    fluid = fluid_indexing(grid)
    op = fluid_pressure_operator(grid, fluid; solver=pressure_solver)
    state = initialize_incompressible_flow(grid, fluid, op;
                                          Uin, rho, walls=:noslip, divtol, maxiter, scheme=momentum_scheme, startup_seed)
    pguess = nothing
    nu = Uin*grid.D/Re
    alpha = nu/Pr
    stable_dt(s) = min(
        momentum_dt(s.uf, s.vf, grid, fluid; nu, CFL=0.5),
        temperature_dt(s.uf, s.vf, grid, fluid;
                       alpha, CFL=0.5, form=:conservative, Tinf, Tw)
    )
    dt_limit = stable_dt(state)

    T = initialize_temperature(grid; T0=Tinf, Tinf, Tw)
    temperature_extrema(A) = extrema(
        (A[I + CartesianIndex(1, 1)] - Tinf)/(Tw-Tinf) for I in fluid.cells
    )
    history = [(t=0.0, tstar=0.0, Tmin=0.0, Tmax=0.0)]
    pressure_history = [(t=0.0, maxdiv=state.maxdiv,
                         iterations=state.iterations, residual=state.residual)]

    # Initialization pressure is auxiliary, so force samples start at the first physical step.
    load_sample(s, temp, time) = (; t=time, tstar=time*Uin/grid.D,
                                   cylinder_loads(s, temp, grid; rho, nu, Uin, Tw, Tinf)...)
    loads = typeof(load_sample(state,T,0.0))[]
    mkpath(output_dir)
    animation = Animation()
    snapshots = Plots.Plot[]
    snapshot_indices = unique(round.(Int, range(1, nframes; length=4)))
    times = range(0.0, Float64(tend); length=nframes)
    t, steps = 0.0, 0
    final_figure = nothing
    @printf("Heated square: Re = %.1f, Pr = %.2f, nu = %.6g, alpha = %.6g m^2/s\n", Re, Pr, nu, alpha)
    @printf("Tinf = %.2f K, Tw = %.2f K, dt <= %.6g s\n", Tinf, Tw, dt_limit)
    println("Convection: momentum=", momentum_scheme, ", temperature=", temperature_scheme)
    println("Pressure solver: ", pressure_solver, " | initial max divergence: ", state.maxdiv)

    for (k, target_time) in enumerate(times)
        # Recheck CFL as the flow evolves; use old projected faces in both PDEs.
        while t < target_time
            dt_limit = stable_dt(state)
            remaining = target_time-t
            # Distribute the remaining time to avoid a vanishing last step at a frame.
            dt = remaining/ceil(Int, remaining/dt_limit)
            T = temperature_predictor(T, state.uf, state.vf, grid, fluid;
                                      dt, alpha, form=:conservative, Tinf, Tw, scheme=temperature_scheme)
            state = direct_pressure_step(state.u, state.v, state.uf, state.vf,
                                         grid, fluid, op;
                                         dt, nu, rho, Uin, pout=0.0, walls=:noslip,
                                         p0=pguess, divtol, maxiter, scheme=momentum_scheme)
            pguess = state.pvec
            t = dt == remaining ? target_time : t+dt
            steps += 1
            push!(loads, load_sample(state,T,t))
            Tmin, Tmax = temperature_extrema(T)
            isfinite(Tmin) && isfinite(Tmax) || error("Nonfinite fluid temperature at t=$t")
            push!(history, (; t, tstar=t*Uin/grid.D, Tmin, Tmax))
            push!(pressure_history, (; t, maxdiv=state.maxdiv,
                                     iterations=state.iterations, residual=state.residual))
        end
        t = target_time
        all(isfinite, T) || error("Nonfinite temperature at t=$t")
        final_figure = temperature_view(T, grid, t; Re, Pr, Uin, Tinf, Tw)
        frame(animation, final_figure)
        if k in snapshot_indices
            push!(snapshots, temperature_map(T, grid, t; Tinf, Tw, Uin))
        end
        if k == 1 || k == nframes || k % 15 == 0
            Tmin, Tmax = temperature_extrema(T)
            @printf("Frame %d/%d | t* = %.2f | T* = %.8f to %.8f | max div = %.2e\n",
                    k, nframes, t*Uin/grid.D, Tmin, Tmax, state.maxdiv)
        end
    end

    final_path = joinpath(output_dir, "temperature_final.png")
    snapshots_path = joinpath(output_dir, "temperature_snapshots.png")
    animation_path = joinpath(output_dir, "temperature.gif")
    bounds_path = joinpath(output_dir, "temperature_bounds.csv")
    pressure_log_path = joinpath(output_dir, "pressure_history.csv")
    flow_path = joinpath(output_dir, "flow_final.png")
    open(pressure_log_path, "w") do io
        println(io, "time_s,max_divergence_per_s,solver_iterations,pressure_residual")
        for row in pressure_history
            println(io, join((row.t, row.maxdiv, row.iterations, row.residual), ','))
        end
    end
    open(bounds_path, "w") do io
        println(io, "time_s,time_star,Tstar_min_fluid,Tstar_max_fluid")
        for row in history
            println(io, join((row.t, row.tstar, row.Tmin, row.Tmax), ','))
        end
    end
    global_min = minimum(row.Tmin for row in history)
    global_max = maximum(row.Tmax for row in history)
    @printf("All-step fluid bounds (no clipping): %.12g <= T* <= %.12g\n", global_min, global_max)
    if global_min < -1e-10 || global_max > 1+1e-10
        @warn "T* exceeded [0, 1] beyond round-off; inspect temperature_bounds.csv" global_min global_max
    end
    stats = save_cylinder_diagnostics(loads, output_dir; Re, Pr, nD, blockage=grid.blockage, seed=startup_seed)
    savefig(final_figure, final_path)
    savefig(flow_view(state, grid, t; Uin, rho), flow_path)
    gallery = plot(snapshots...; layout=(2, 2), size=(1400, 850),
                   margin=5Plots.mm,
                   plot_title=@sprintf("Heated square | T* evolution | Re = %.0f | Pr = %.2f", Re, Pr))
    savefig(gallery, snapshots_path)
    gif(animation, animation_path; fps)
    show_plot && display(final_figure)
    println("Saved results to ", abspath(output_dir))
    faces = (; uf=state.uf, vf=state.vf)
    return (; grid, fluid, T, faces, state, loads, stats, startup_seed, t, steps, dt_limit, Re, Pr, nu, alpha, Tinf, Tw,
            rho, pressure_solver, momentum_scheme, temperature_scheme, history, pressure_history, global_min, global_max,
            final_path, snapshots_path, animation_path, bounds_path, flow_path, pressure_log_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_visualization()
end
