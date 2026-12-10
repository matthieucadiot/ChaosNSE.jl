# Combine the certified finite cells and periodic tail into the half-line coercivity data.
function connection_energy_bounds(pieces, tail, count)

    margins = [piece.margin for piece in pieces]

    for piece in pieces
        intervals = piece.intervals
        check_connection_cover(intervals, -1, 1)
        if !all(t -> 0 < t[3] < Inf, intervals) || length(piece.contractions) != length(intervals)
            error("Each coercivity cell needs a positive finite margin and an observation weight.")
        end

        for Q in piece.contractions
            if !(size(Q.transform, 1) == size(Q.transform, 2) == count) ||
               !all(isguaranteed, Q.transform)
                error("Each cell needs a guaranteed square observation matrix with $count rows.")
            end
        end
    end

    # Take the smallest certified lower bound on the half-line.
    if !all(x -> isguaranteed(x) && iscommon(x), margins) ||
       !(isguaranteed(tail.c_infinity) && iscommon(tail.c_infinity))
        error("The cell and tail coercivity estimates must be finite, nonempty, guaranteed intervals.")
    end
    finite_margin = interval(minimum(inf, margins))
    global_margin = interval(min(inf(finite_margin), inf(tail.c_infinity)))
    if !(inf(global_margin) > 0)
        error("Half-line coercivity requires a positive lower bound. Found $global_margin.")
    end

    return Dict("pieces" => pieces, "margins" => margins,
        "finite_margin" => finite_margin, "global_margin" => global_margin,
        "tail_margin" => tail.c_infinity)
end


############ Excursion and fitted return through t_Q ############

# Certify one finite piece by a spatial Schur complement and Rump's positivity test.
function finite_connection_coercivity(candidate, adjoints, periodic, certificate, piece, parameters)

    orbit = connection_orbit_piece(periodic, certificate, candidate["edges"], candidate["theta"][2], piece)
    w = connection_candidate_piece(candidate, piece; bound_type = Float64)
    η = connection_candidate_piece(adjoints, piece; bound_type = Float64)
    fields = reshape(coefficients(η), adjoints["degree"] + 1,
        length(spatial_modes(adjoints["K"])), adjoints["number_fields"])

    # Coefficients of γ+w in the spatial energy matrix.
    C = reshape(interval.(Float64, coefficients(orbit.profile)), orbit.degree + 1, :)
    C += reshape(coefficients(w), orbit.degree + 1, :)
    remainder = interval(periodic["K"]^2) / I"2" * interval(Float64, orbit.transport_remainder)
    prepared = prepare_connection_energy(C, orbit.K, fields, adjoints["K"];
        N = parameters.matrix_order, K = parameters.spatial_order,
        target = sup(parameters.c), remainder)

    # Certify the polynomial on the full cell before subtracting the orbit error.
    cover = cover_connection_energy_rump(prepared; cap = 10.0,
        amplitude = parameters.amplitude, epsilon = parameters.ε)
    polynomial_margin = interval(minimum(item[3] for item in cover.intervals))
    orbit_loss = interval(Float64, certificate["bounds"].CB * certificate["bounds"].radius)
    margin = polynomial_margin - orbit_loss
    if !(isguaranteed(margin) && iscommon(margin) && inf(margin) > 0)
        error("Coercivity on piece $piece must stay positive after subtracting orbit error $orbit_loss. Found $margin.")
    end

    return (; margin, intervals = cover.intervals, contractions = cover.contractions)
end


# Certify one return piece by comparing its observations and profile with the periodic data.
function return_connection_coercivity(candidate, adjoints, common, piece; comparison_K = 48)

    K = adjoints["K"]
    modes = spatial_modes(K)
    weights = [sqrt(I"2" / interval(kx^2 + ky^2)) for (kx, ky) in modes]
    columns = findall(k -> max(abs(k[1]), abs(k[2])) <= comparison_K, modes)
    edges = candidate["edges"]
    eta = connection_candidate_piece(adjoints, piece)
    fields = reshape(interval.(Float64, coefficients(eta)), adjoints["degree"] + 1,
                     length(modes), adjoints["number_fields"])

    # The discarded adjoint columns contribute to the H⁻¹ comparison error.
    field_remainder = connection_comparison_tail(fields, weights, columns)
    fields = fields[:, columns, :]
    w = connection_candidate_piece(candidate, piece)
    C = reshape(interval.(Float64, coefficients(w)), candidate["degree"] + 1, :)
    w_H0 = rigorous_supremum_norm(C, candidate["K"], 0)
    center = interval(Float64, (edges[piece] + edges[piece + 1]) / I"2")
    half_width = interval(Float64, (edges[piece + 1] - edges[piece]) / I"2")
    data = merge(common, (; fields, field_remainder, w_H0, center, half_width,
        shift = interval(Float64, candidate["theta"][2])))
    println("Return piece ", piece, "; comparison order ", comparison_K,
            "; adjoint tail ", field_remainder,
            "; periodic tail ", common.reference_remainder)
    flush(stdout)
    coverage = cover_connection_return(data)
    exact_margin = interval(minimum(item[3] for item in coverage.intervals))
    if !(isguaranteed(exact_margin) && iscommon(exact_margin) && inf(exact_margin) >= sup(I"0.0025"))
        error("Fitted comparison on piece $piece gives $exact_margin. Required at least 0.0025.")
    end

    return (; margin = exact_margin, intervals = coverage.intervals,
        contractions = coverage.contractions)
end


# Prepare the periodic reference data shared by the return comparison.
function return_coercivity_data(tail, tail_certificate, periodic, reference; comparison_K = 48)

    reference_margin = reference.c_reference - periodic["bounds"].CB * periodic["bounds"].radius
    C_star = tail_certificate.Cstar
    reference_count = tail_certificate.number_reference
    K = maximum(tail["spatial_orders"])
    modes = spatial_modes(K)
    if !(1 <= comparison_K <= K)
        error("The comparison order $comparison_K is outside 1:$K.")
    end

    # Use the H⁻¹ weights on the retained spatial modes.
    columns = findall(k -> max(abs(k[1]), abs(k[2])) <= comparison_K, modes)
    outside = setdiff(eachindex(modes), columns)
    positions = Dict(k => j for (j, k) in enumerate(modes))
    weights = [sqrt(I"2" / interval(kx^2 + ky^2)) for (kx, ky) in modes]
    profiles = Matrix{Complex{Interval{Float64}}}[]
    fifth_squared = I"0"
    reference_remainder_squared = I"0"

    for j in 1:reference_count
        source_K = tail["spatial_orders"][j]
        M = tail["temporal_orders"][j]
        C = positive_coefficients(tail["observations"][j], M)
        profile = zeros(Complex{Interval{Float64}}, M + 1, length(modes))
        source_columns = [positions[k] for k in spatial_modes(source_K)]
        profile[:, source_columns] = interval.(Float64, C)

        # Separate the spatial tail and the fifth-order time remainder.
        reference_remainder_squared += sum(abs2, weights[outside] .* coefficient_envelope(profile[:, outside]))
        fifth_squared += sum(abs2, weights[columns] .* coefficient_envelope(profile[:, columns], 5))
        push!(profiles, profile[:, columns])
    end

    common = (; profiles, weights = weights[columns], reference_count, reference_margin, Cstar = C_star,
        reference_fifth = sqrt(fifth_squared), reference_weight = reference.weight,
        reference_remainder = sqrt(reference_remainder_squared),
        original_difference = sqrt(sum(abs2, reference.differences)),
        periodic_margin = periodic["bounds"].c - periodic["bounds"].CB * periodic["bounds"].radius,
        epsilon = I"1" / I"10", frequency = interval(Float64, periodic["frequency_enclosure"]))

    return common
end


############ Analytical Q = I on the integrated adjoints for t_Q < t ≤ t_* ############

# Certify Q = I in analytical coordinates before the adjoint join.
# The first 15 analytical rows suffice for coercivity. The inverse uses all 17.
function identity_connection_coercivity(reference, adjoints, common, piece, tail_output;
    comparison_K = 48, subdivisions = 8, target = I"0.0025")

    if !(subdivisions > 0 && adjoints["degree"] >= 4)
        error("The identity comparison uses at least one subdivision and fourth-order adjoint profiles.")
    end
    if !isequal_interval(tail_output.weight, I"2") ||
       !isequal_interval(common.reference_weight, I"2")
        error("The comparison requires both periodic observation weights to be 2.")
    end
    if !all(isequal_interval(tail_output.scales[first(g)], tail_output.scales[last(g)])
        for g in tail_blocks(tail_output.rates))
        error("The two real rows of each conjugate pair must have equal terminal scales.")
    end
    edges = reference["edges"]
    if !(sup(edges[piece + 1]) <= sup(tail_output.join_time))
        error("The final time of piece $piece exceeds the adjoint join $(tail_output.join_time).")
    end
    K = adjoints["K"]
    modes = spatial_modes(K)
    weights = [sqrt(I"2" / interval(kx^2 + ky^2)) for (kx, ky) in modes]
    columns = findall(k -> max(abs(k[1]), abs(k[2])) <= comparison_K, modes)
    if !all(isequal_interval.(weights[columns], common.weights))
        error("The retained adjoint and periodic H⁻¹ weights differ.")
    end

    # Split the integrated profiles at the same spatial order as the periodic ones.
    η = connection_candidate_piece(adjoints, piece; bound_type = Float64)
    fields = reshape(coefficients(η), adjoints["degree"] + 1, length(modes), adjoints["number_fields"])
    field_remainder = connection_comparison_tail(fields, weights, columns)
    w = connection_candidate_piece(reference, piece; bound_type = Float64)
    C = reshape(coefficients(w), reference["degree"] + 1, :)
    w_H0 = rigorous_supremum_norm(C, reference["K"], 0)
    center = interval(Float64, (edges[piece] + edges[piece + 1]) / I"2")
    half_width = interval(Float64, (edges[piece + 1] - edges[piece]) / I"2")
    data = merge(common, (; fields = fields[:, columns, :], field_remainder, w_H0,
        center, half_width, shift = interval(Float64, reference["theta"][2])))
    nodes = range(-1.0, 1.0; length = subdivisions + 1)
    intervals = Tuple{Float64, Float64, Float64}[]
    contractions = NamedTuple[]

    # Check the lower bound independently on every subinterval.
    for j in 1:subdivisions
        result = identity_connection_interval(data, tail_output, nodes[j], nodes[j + 1])
        if !(inf(result.margin) >= sup(target))
            error("Identity comparison on piece $piece, cell $j gives $(result.margin). Required at least $target.")
        end
        push!(intervals, (nodes[j], nodes[j + 1], inf(result.margin)))
        push!(contractions, (; result.transform, representation = :analytical_identity))
    end
    margin = interval(minimum(item[3] for item in intervals))
    if !isguaranteed(margin)
        error("The identity comparison on piece $piece has no guaranteed lower bound.")
    end

    return (; margin, intervals, contractions)
end


# Compare the analytical observations with the periodic profiles on one time cell.
# The stored profile columns are multiplied by Qᵀ/sqrt(2) before the comparison.
function identity_connection_interval(data, tail_output, left, right)

    if !(-1 <= left < right <= 1)
        error("Expected a Chebyshev cell in [-1,1]. Found [$left,$right].")
    end
    point = (interval(left) + interval(right)) / I"2"
    width = (interval(right) - interval(left)) / I"2"
    time = data.center + data.half_width * point
    time_box = interval(inf(time - data.half_width * width), sup(time + data.half_width * width))
    join_time = interval(Float64, tail_output.join_time)
    scale = sqrt(tail_output.weight)

    # Q converts stored pairings to analytical ones. For profile columns the action is Qᵀ.
    # Divide by √2 to compare with the unnormalized periodic polynomial.
    Q = analytical_observation_weight(tail_output, time - join_time)
    Q_box = analytical_observation_weight(tail_output, time_box - join_time)
    column_change = Matrix(transpose(Q)) / scale
    column_box = Matrix(transpose(Q_box)) / scale
    rates = tail_output.rates
    # Only the 15 periodic observations enter the spatial comparison.
    retained = 1:data.reference_count
    coefficients = Matrix{Interval{Float64}}[column_change]

    # Equal scales within each real rate block give F' = F*Aᵀ - Aᵀ*F.
    # The recurrence includes the physical half-width and the factorial.
    for r in 1:4
        previous = last(coefficients)
        derivative = previous * transpose(rates) - transpose(rates) * previous
        push!(coefficients, data.half_width * derivative / interval(r))
    end
    fifth = column_box
    for r in 1:5
        fifth = data.half_width * (fifth * transpose(rates) - transpose(rates) * fifth) / interval(r)
    end

    # Use the fifth coefficient on the full interval to bound the Taylor remainder.
    fifth_norm = sqrt(sum(abs2, fifth[:, retained]))
    column_norm = spectral_norm_bound(column_box[:, retained])
    dimension, count = size(data.fields, 2), size(data.fields, 3)

    # Expand the integrated and periodic profiles at the same physical time.
    degree = size(data.fields, 1) - 1
    η = chebyshev_taylor(reshape(data.fields, degree + 1, :), point, degree)
    η = reshape(η, dimension, count, degree + 1)
    χ = periodic_reference_taylor(data, time)

    # η and the inverse mixing each have degree four here. Compare their degree-eight
    # product with the periodic Taylor polynomial before summing the H⁻¹ errors.
    transform = stack(view(a, :, retained) for a in coefficients)
    observation_error = observation_product_error(η, transform, χ, data.weights, width)

    # Add powers of degree five and higher and the omitted spatial modes.
    norms = [sqrt(sum(abs2, data.weights .* η[:, :, r + 1])) for r in 0:degree]
    η_norm = Sequence(Taylor(degree), norms)(width)
    if degree >= 5
        observation_error += width^5 * Sequence(Taylor(degree - 5), norms[6:end])(width) * column_norm
    end
    observation_error += η_norm * pown(width, 5) * fifth_norm
    observation_error += pown(width * data.frequency * data.half_width, 5) * data.reference_fifth
    observation_error += data.field_remainder * column_norm + data.reference_remainder

    # Young's inequality compares the recovered profiles with the original periodic rows.
    # original_difference measures the change of periodic profiles. observation_error measures the return to them.
    loss = I"2" * (data.original_difference + observation_error)^2
    margin = data.periodic_margin - loss - data.Cstar * data.w_H0
    if !all(x -> isguaranteed(x) && iscommon(x), (observation_error, margin)) ||
       !all(isguaranteed, Q_box)
        error("The recovered observation matrix or its coercivity estimate has no guaranteed enclosure on [$left,$right].")
    end

    # Save the action on all stored rows for the Green bounds, including the two extra rows.
    return (; margin, transform = Matrix(transpose(Q_box)))
end


############ Periodic observations for t ≥ t_* ############

# Reuse the periodic coercivity estimate after changing the tail observation coordinates.
function connection_tail_coercivity(data, certificate, change, norms, derivatives, number_reference)

    number_fields = length(data["amplitudes"])
    rates = data["rates"]
    correction = data["correction"]

    if !(size(rates) == size(correction) == (number_fields, number_fields))
        error("The Floquet rates and mixing matrix need one row and column per terminal amplitude.")
    end
    # The numerical rates and mixing coefficients specify exact point intervals.
    if !(all(isguaranteed, rates) && all(isthin, rates)) ||
       !(all(isguaranteed, correction) && all(isthin, correction))
        error("The Floquet rates and mixing coefficients must be guaranteed point intervals.")
    end
    if !(all(d -> isguaranteed(d) && isthin(d) && inf(d) > 0, data["amplitudes"]))
        error("The terminal amplitudes must be positive point intervals.")
    end
    if !all(j -> inf(rates[j, j]) >= sup(rates[j + 1, j + 1]), 1:number_fields-1)
        error("Order the Floquet rows by decreasing real part.")
    end
    reference_weight = change.weight
    reference_margin = change.c_reference
    I_obs = complex.(Matrix(interval(I), number_fields, number_fields))
    unitary = copy(I_obs)
    root_two = sqrt(I"2")

    # Change each real 2×2 block to its two complex Floquet coordinates.
    for block in tail_blocks(rates)
        length(block) == 1 && continue
        j, k = block
        if !isequal_interval(data["amplitudes"][j], data["amplitudes"][k])
            error("The conjugate rows $j and $k must have equal amplitudes.")
        end
        unitary[block, block] = [complex(I"1") complex(I"1");
                                 complex(I"0", I"1") complex(I"0", I"-1")] / root_two
    end

    # C may only mix rows whose real exponents are strictly ordered.
    for i in 1:number_fields, j in 1:number_fields
        if inf(rates[i, i]) <= sup(rates[j, j])
            if !iszero(correction[i, j])
                error("The mixing coefficient ($i,$j) must vanish for these real rates.")
            end
        end
    end

    C = adjoint(unitary) * complex.(correction) * unitary

    # The blockwise unitary change preserves the zeros imposed by the real rates.
    for i in 1:number_fields, j in 1:number_fields
        if inf(rates[i, i]) <= sup(rates[j, j])
            C[i, j] = complex(I"0")
        end
    end

    # In complex coordinates C is strictly upper triangular by the ordering of the real rates.
    inverse = I_obs + inverse_tail_correction(C)
    # The leading block contains the periodic observations used for coercivity.
    comparison = abs.(inverse[1:number_reference, 1:number_reference]) ./ data["amplitudes"][1:number_reference]

    # The row and column sums bound the norm of the inverse change of coordinates.
    inverse_bound = spectral_norm_bound(comparison)
    required_scale = sqrt(reference_weight) * inverse_bound
    # With this scale the inverse change has norm ≤ 1 on the periodic rows used for coercivity.
    common_scale = interval(max(1, ceil(Int, sup(required_scale))))
    if !(inf(common_scale) >= sup(required_scale))
        error("Terminal scale $common_scale is below the required $required_scale.")
    end

    # Subtract the orbit error and the contribution of w on the tail.
    C_B = certificate["bounds"].CB
    radius = certificate["bounds"].radius
    c_zero = reference_margin - C_B * radius
    if !isequal_interval(norms.join_time, data["join_time"])
        error("The reference profile norm starts at a different adjoint join.")
    end
    C_star = C_B / derivatives.Ct
    tail_loss = C_star * norms.H0_sup
    c_infinity = c_zero - tail_loss
    if !(isguaranteed(c_infinity) && iscommon(c_infinity) && inf(c_infinity) > 0)
        error("Tail coercivity requires c∞ > 0. Found c∞ = $c_infinity after subtracting $tail_loss.")
    end

    return (; c_infinity, c_zero, tail_loss, Cstar = C_star, common_scale, inverse_bound,
        reference_weight, reference_margin, number_reference,
        complex_correction = C, complex_inverse = inverse)
end


# Bound the adjoint defects, parameter forcing, and matching contributions on the infinite tail.
function connection_tail_estimates(tail, coercivity, norms, derivatives, observations)

    if !isequal_interval(norms.join_time, tail["join_time"])
        error("The adjoint tail and the weighted norms must start at the same time.")
    end
    bounds = corrected_tail_bounds(observations.H1, observations.defects, coercivity.complex_correction,
        tail["amplitudes"], coercivity.common_scale, norms.H0_sup, coercivity.Cstar)
    α = norms.alpha
    nonstable = findall(j -> inf(tail["rates"][j, j]) >= 0, eachindex(tail["observations"]))
    if !(nonstable == [1, 2])
        error("The two nonstable matching rows must be [1,2]. Found $nonstable.")
    end

    # Integrate the two nonstable exponentials from the adjoint join to infinity.
    factors = [weighted_halfline_integral(tail["rates"][j, j], α, tail["join_time"]) for j in nonstable]
    weighted_H1_squared = factors .* abs2.(bounds.H1[nonstable])
    weighted_residual_squared = factors .* abs2.(bounds.residual[nonstable])

    # Pair the adjoints with b using their H¹ norms.
    b_L2 = (I"1" + sqrt(I"2")) * coercivity.Cstar * derivatives.gamma1 * norms.H1
    pairing_L2 = bounds.H1 * b_L2
    matching_integral = sqrt.(weighted_H1_squared) * b_L2
    # Green estimates need an entrywise bound on the analytical identity in stored coordinates.
    envelope = tail_observation_envelope(coercivity.complex_inverse, tail["amplitudes"],
        coercivity.common_scale, coercivity.reference_weight)

    return (; bounds, nonstable, weighted_H1_squared, weighted_residual_squared,
        b_L2, pairing_L2, matching_integral, alpha = α, join_time = tail["join_time"], envelope)
end
