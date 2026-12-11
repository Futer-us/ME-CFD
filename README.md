# Incompressible flow and heat transfer around a square cylinder

A 2D Julia solver for flow past a heated square cylinder. It advances the incompressible Navier–Stokes equations and a passive temperature equation on a uniform Cartesian grid. The code uses a pressure projection, forward Euler time stepping, and WENO5 reconstruction for convection. Momentum and temperature can independently use nonlinear WENO5 weights or fixed optimal weights.

The project also includes two validation cases. The lid-driven cavity compares centerline velocities with the Ghia benchmark. The heated flat plate compares velocity, temperature, skin friction, and local Nusselt number with the Blasius and thermal similarity results.

## Setup

Run this command from the repository root to install the dependencies listed in `Project.toml`. `Plots.jl` is the only external Julia package required.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Tested with Julia 1.12.7 and Plots.jl 1.41.7.

## Run the heated square cylinder

This example uses `Re = 100`, `Pr = 0.71`, and 18 cells per cylinder side. The initial transverse velocity perturbation has a peak of 1% of the inlet speed and is applied before the first pressure projection. The run finishes at dimensionless time `t* = 200`.

```sh
julia --project=. -e '
    include("finalproject.jl")
    run_visualization(;
        Re=100, nD=18, startup_seed=0.01, tend=20.0, nframes=41,
        momentum_scheme=:weno5, temperature_scheme=:weno5,
        output_dir=joinpath("finalproject_output", "Re100_nD18_example"),
        show_plot=false,
    )
'
```

To repeat the comparison at `Re = 150`, change `Re` and the output directory. Use `nD=12`, `18`, or `27` for grid refinement. To compare reconstruction weights, change either `momentum_scheme` or `temperature_scheme` to `:linear5` and use a separate output directory for each run.

For the larger-domain comparison, use `nD=12`, `upstream=8`, `downstream=20`, and `side=8`. The baseline uses `upstream=5`, `downstream=15`, and `side=5`.

| Output | Contents |
| --- | --- |
| `shedding_statistics.txt` | Strouhal number, mean drag, RMS lift, and mean Nusselt number when a settled shedding window is available |
| `cylinder_history.csv`, `lift_history.png` | Force and heat-transfer history and the lift averaging window |
| `temperature_bounds.csv`, `pressure_history.csv` | Fluid temperature bounds and divergence after pressure correction |
| `flow_final.png`, `temperature_final.png`, `temperature.gif` | Final flow and temperature fields, and the temperature animation |

## Run the validation cases

```sh
julia --project=. solver_validation.jl cavity
julia --project=. solver_validation.jl plate
```

- **Lid-driven cavity.** `Re = 400` and `1000` on `32 × 32` and `64 × 64` grids. Outputs include residual histories, Ghia centerline comparisons, streamlines with corner-vortex views, and divergence after pressure correction.
- **Heated flat plate.** `Re_L = 10,000` and `Pr = 0.71` on `120 × 40`, `180 × 60`, and `240 × 80` grids. Outputs include velocity and temperature profiles at `x/L = 0.50` and `0.80`, skin friction, local Nusselt number, and two domain-size checks.

Both cases write CSV data and figures to `solver_validation_output/`. Use `julia --project=. solver_validation.jl all` to run both cases and write the text summary.

## Source files

| File | Purpose |
| --- | --- |
| [`finalproject.jl`](finalproject.jl) | Grid, boundary conditions, time stepping, and heated-cylinder driver |
| [`direct_pressure.jl`](direct_pressure.jl) | Pressure equation and face-velocity projection |
| [`weno_convection.jl`](weno_convection.jl) | Nonlinear WENO5 and fixed-weight convection fluxes |
| [`cylinder_diagnostics.jl`](cylinder_diagnostics.jl) | Drag, lift, heat transfer, and shedding statistics |
| [`solver_validation.jl`](solver_validation.jl) | Cavity and flat-plate simulations and comparison plots |
| [`pressure_demo.jl`](pressure_demo.jl) | Small standalone demonstration of the Jacobi pressure solve |

## Tests

Keep the following test files in `code/` so their relative source paths resolve.

```sh
julia --project=. code/test_weno_convection.jl
julia --project=. code/test_pressure.jl
julia --project=. code/test_finalproject.jl
julia --project=. code/test_cylinder_diagnostics.jl
```
