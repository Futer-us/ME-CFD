"""
Integrate fluid traction on the body per unit span. n points from the square
into the fluid. The pressure projection uses homogeneous wall Neumann data,
so p_wall is the adjacent fluid pressure. At a stationary straight no-slip
wall, tangential derivatives vanish and incompressibility gives ∂n un = 0.
The remaining viscous traction is μ ∂n ut, evaluated across half a cell.
Nu uses D, Tw-Tinf and the same half-cell heat flux as the temperature solver,
averaged with face length over the entire 4D perimeter.
"""
function cylinder_loads(state, T, grid; rho, nu, Uin, Tw, Tinf)
    west, east = first(grid.ic)-1, last(grid.ic)+1
    south, north = first(grid.jc)-1, last(grid.jc)+1
    fxp = fyp = fxv = fyv = heat = 0.0
    for j in grid.jc
        l, r = CartesianIndex(west+1,j+1), CartesianIndex(east+1,j+1)
        fxp += grid.dy * (state.p[l]-state.p[r])
        fyv += grid.dy * (2rho*nu/grid.dx) * (state.v[l]+state.v[r])
        heat += grid.dy * (2/grid.dx) * ((Tw-T[l])+(Tw-T[r]))
    end
    for i in grid.ic
        b, t = CartesianIndex(i+1,south+1), CartesianIndex(i+1,north+1)
        fyp += grid.dx * (state.p[b]-state.p[t])
        fxv += grid.dx * (2rho*nu/grid.dy) * (state.u[b]+state.u[t])
        heat += grid.dx * (2/grid.dy) * ((Tw-T[b])+(Tw-T[t]))
    end
    scale = 0.5*rho*Uin^2*grid.D
    Fx, Fy = fxp+fxv, fyp+fyv
    Nu = grid.D*heat / (4*grid.D*(Tw-Tinf))
    return (; Fx, Fy, Cd=Fx/scale, Cl=Fy/scale, Nu, Cd_pressure=fxp/scale,
            Cd_viscous=fxv/scale, Cl_pressure=fyp/scale, Cl_viscous=fyv/scale)
end

# Linearly interpolated positive-going lift crossings define whole cycles.
# Accept the last five only if both period and peak-to-peak lift vary by ≤2%.
function shedding_statistics(rows; cycles=5, tolerance=0.02)
    ts = getproperty.(rows, :tstar)
    cl = getproperty.(rows, :Cl)
    crossings = Int[i for i in 1:length(rows)-1 if cl[i] <= 0 < cl[i+1]]
    length(crossings) >= cycles+1 || return nothing
    inds = last(crossings, cycles+1)
    fractions = [-cl[i]/(cl[i+1]-cl[i]) for i in inds]
    zeros_t = [ts[i]+f*(ts[i+1]-ts[i]) for (i,f) in zip(inds,fractions)]
    periods = diff(zeros_t)
    amplitudes = [maximum(@view cl[a+1:b])-minimum(@view cl[a+1:b])
                  for (a,b) in zip(inds,inds[2:end])]
    minimum(amplitudes) > 1e-6 || return nothing
    spread(x) = (maximum(x)-minimum(x))/(sum(x)/length(x))
    maximum((spread(periods), spread(amplitudes))) <= tolerance || return nothing
    a, b = first(inds), last(inds)
    times = [first(zeros_t); ts[a+1:b]; last(zeros_t)]
    function window(key)
        v = getproperty.(rows, key)
        endpoint(i,f) = v[i]+f*(v[i+1]-v[i])
        [endpoint(a,first(fractions)); v[a+1:b]; endpoint(b,last(fractions))]
    end
    duration = times[end]-times[1]
    average(v) = sum(diff(times) .* (v[1:end-1]+v[2:end])) / (2duration)
    return (; start_tstar=times[1], end_tstar=times[end], cycles,
            St=cycles/duration, Cd_mean=average(window(:Cd)),
            Cl_rms=sqrt(average(window(:Cl).^2)), Nu_mean=average(window(:Nu)),
            period_relative_range=spread(periods), amplitude_relative_range=spread(amplitudes))
end

function save_cylinder_diagnostics(rows, output_dir; Re, Pr, nD, blockage, seed)
    path = joinpath(output_dir, "cylinder_history.csv")
    open(path, "w") do io
        println(io, "time_s,time_star,Fx_N_per_m,Fy_N_per_m,Cd,Cl,Nu,Cd_pressure,Cd_viscous,Cl_pressure,Cl_viscous")
        for row in rows
            println(io, join(values(row), ','))
        end
    end
    stats = shedding_statistics(rows)
    fig = plot(getproperty.(rows,:tstar), getproperty.(rows,:Cl);
               xlabel="t* = t U∞ / D", ylabel="Lift coefficient", label="Cl",
               title="Heated square, Re = $(Re), D/Δx = $(nD)", size=(1000,450))
    if !isnothing(stats)
        vspan!(fig, [stats.start_tstar, stats.end_tstar]; color=:orange, alpha=0.25,
               label="Statistics: $(stats.cycles) cycles")
    end
    savefig(fig, joinpath(output_dir, "lift_history.png"))
    open(joinpath(output_dir, "shedding_statistics.txt"), "w") do io
        println(io, "Re=$Re  Pr=$Pr  cells_per_D=$nD  blockage=$blockage")
        println(io, "Initial v/Uin = $seed exp(-4*((x/D-2)^2+(y/D)^2)), before projection.")
        println(io, "Nu uses all four walls, D, Tw-Tinf, and the half-cell normal gradient.")
        println(io, "Window: last five complete positive-going Cl zero-crossing cycles; relative ranges of periods and peak-to-peak amplitudes <= 2%.")
        if isnothing(stats)
            println(io, "No qualifying periodic window.")
        else
            foreach(k -> println(io, k, "=", stats[k]), keys(stats))
        end
    end
    return stats
end
