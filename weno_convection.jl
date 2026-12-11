# Finite-volume reconstruction on an oriented, uniform line of cell averages.
# Jiang & Shu (1996), doi:10.1006/jcph.1996.0130. Linear5 uses optimal weights.
function check_convection_scheme(scheme)
    scheme in (:upwind, :linear5, :weno5) ||
        throw(ArgumentError("convection scheme must be :upwind, :linear5 or :weno5"))
end

@inline function js_indicators((a,b,c,d,e))
    return ((13/12)*(a-2b+c)^2 + (a-4b+3c)^2/4,
            (13/12)*(b-2c+d)^2 + (b-d)^2/4,
            (13/12)*(c-2d+e)^2 + (3c-4d+e)^2/4)
end

@inline function reconstruct_weno(stencils, scheme)
    optimal = (0.1, 0.6, 0.3)
    weights = if scheme == :weno5
        # Sum component indicators so u and v use identical nonlinear weights.
        indicators = map(js_indicators, stencils)
        raw = ntuple(k -> optimal[k] / (1e-12 + sum(b -> b[k], indicators))^2, 3)
        raw ./ sum(raw)
    else
        optimal
    end
    return map(stencils) do (a,b,c,d,e)
        # Differences around c preserve constant data exactly.
        left = (2*(a-c) - 7*(b-c))/6
        middle = (-(b-c) + 2*(d-c))/6
        right = (5*(d-c) - (e-c))/6
        c + weights[1]*left + weights[2]*middle + weights[3]*right
    end
end

@inline fluid_cell(solid, I) = checkbounds(Bool, solid, I) && !solid[I]
@inline interior_face(solid, I, normal) =
    fluid_cell(solid, I-normal) && fluid_cell(solid, I)

@inline function transported_state(fields, solid, donor, step, scheme)
    offset = CartesianIndex(1, 1) # physical to ghost-padded storage
    if scheme != :upwind && all(k -> fluid_cell(solid, donor+k*step), -2:2)
        stencils = map(q -> ntuple(k -> q[donor+offset+(k-3)*step], 5), fields)
        return reconstruct_weno(stencils, scheme)
    end
    # A short or wall-intersecting stencil uses the adjacent upwind cell.
    return map(q -> q[donor+offset], fields)
end

# One conservative flux per face and transported component. The supplied
# normal speed is a face average from the pressure projection.
function transport_fluxes(fields, speeds, grid, axis, scheme; inlet=nothing, farfield=nothing)
    check_convection_scheme(scheme)
    normal = axis == 1 ? CartesianIndex(1,0) : CartesianIndex(0,1)
    tangent = axis == 1 ? CartesianIndex(0,1) : CartesianIndex(1,0)
    states = map(q -> zeros(eltype(q), size(speeds)), fields)
    solid = grid.solid
    for I in CartesianIndices(speeds)
        left, right = I-normal, I
        if (checkbounds(Bool, solid, left) && solid[left]) ||
           (checkbounds(Bool, solid, right) && solid[right])
            continue
        end
        a = speeds[I]
        values = if axis == 1 && I[1] == 1 && !isnothing(inlet)
            inlet
        elseif !isnothing(farfield) && ((I[axis] == 1 && a >= 0) ||
                (axis == 2 && I[2] == size(speeds, 2) && a < 0))
            farfield
        else
            donor, step = a >= 0 ? (left, normal) : (right, -normal)
            transported_state(fields, solid, donor, step, scheme)
        end
        for k in eachindex(fields)
            states[k][I] = values[k]
        end
    end
    fluxes = map(q -> speeds .* q, states)
    scheme == :upwind && return fluxes
    # <a q> = <a><q> + h_t²/12 (∂_t a)(∂_t q) + O(h_t⁴),
    # with centered tangential differences. Keep wall and boundary fluxes intact.
    for I in CartesianIndices(speeds)
        lower, upper = I-tangent, I+tangent
        if interior_face(solid, I, normal) && interior_face(solid, lower, normal) &&
           interior_face(solid, upper, normal)
            da = (speeds[upper]-speeds[lower])/48
            for k in eachindex(fields)
                fluxes[k][I] += da*(states[k][upper]-states[k][lower])
            end
        end
    end
    return fluxes
end
