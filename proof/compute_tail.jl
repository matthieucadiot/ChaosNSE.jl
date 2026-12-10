# The connecting trajectory uses exponential Fourier profiles from τ onward.
# t_* is the later join of the adjoints to their periodic profiles.

# Prepare the slow-mode exponential tail and its common endpoint correction.
# This physical tail is distinct from the periodic continuation of the adjoint rows.
function connection_physical_tail(data, prefix, certificate; α = I"3/2000")

    profiles = data["profiles"]
    orders = data["spatial_orders"]
    coordinates = data["coordinates"]
    rates = data["rates"]
    if !(length(profiles) == length(orders) == length(coordinates) == 7 && size(rates) == (7, 7))
        throw(DimensionMismatch("The physical tail needs seven profiles, amplitudes and rates."))
    end
    if !(all(isguaranteed, rates) && all(isthin, rates) &&
         all(isguaranteed, coordinates) && isthin(coordinates[1]) && isthin(coordinates[7]))
        error("The rate blocks and the two amplitudes in the quadratic cancellation require guaranteed point values.")
    end
    if !(isguaranteed(α) && iscommon(α) && inf(α) > 0)
        error("The physical tail requires a positive, finite exponential weight.")
    end
    # The first profile and its quadratic correction must decay as scalar exponentials.
    # Every other rate block must also generate a scalar decay times a rotation.
    blocks = tail_blocks(rates)
    if !(first(blocks) == [1] && last(blocks) == [7])
        error("The leading physical tail and its seventh-profile correction must have scalar rates.")
    end
    # Appendix A.2 combines B(p₁,p₁) with the seventh linear residual.
    # Their amplitudes and exponential rates must agree exactly.
    if !isequal_interval(coordinates[7], coordinates[1]^2)
        error("The quadratic profile needs a₇ = a₁². Found a₇ = $(coordinates[7]) and a₁² = $(coordinates[1]^2).")
    end
    if !isequal_interval(rates[7, 7], I"2" * rates[1, 1])
        error("The quadratic profile needs λ₇ = 2λ₁. Found λ₇ = $(rates[7,7]) and 2λ₁ = $(I"2"*rates[1,1]).")
    end
    # Recover the positive modes after checking the spatial cutoff, reality and character of each profile.
    fields = real_profile_coefficients.(profiles, orders)
    join_index = data["join_index"]
    norms = stack(tail_profile_norms, fields, orders)
    frequency = certificate["frequency_enclosure"]
    # The three rows bound each block in H⁻¹, H⁰ and H¹, respectively.
    envelopes = zeros(Interval{Float64}, 3, length(blocks))

    # Rotation preserves the Euclidean norm of the two real amplitudes of a conjugate pair.
    for (j, block) in enumerate(blocks), r in 1:3
        envelopes[r, j] = sqrt(sum(abs2, interval.(Float64, coordinates[block]))) * sqrt(sum(abs2, norms[r, block]))
    end
    if !all(j -> sup(rates[j, j]) < -sup(α), 1:7)
        error("Every tail profile must decay faster than e^(−αt). Found rates $(diag(rates)) for α = $α.")
    end

    edges = prefix["edges"]
    join_time = edges[join_index]
    θ = prefix["theta"]
    K = prefix["K"]
    degree = prefix["degree"]
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(K)))
    endpoint = zeros(Interval{BigFloat}, length(positions))
    angle = interval(BigFloat, frequency) * (join_time + θ[2])

    # Evaluate the exponential sum at its join, where the exponentials equal one.
    for (C, order, amplitude) in zip(fields, orders, coordinates)
        values = rigorous_fourier_value(C, angle)
        add_spatial_field!(endpoint, values, order, positions, amplitude)
    end

    # Add shape(s)δ to the last piece. Its left node stays fixed and its right node equals w̄(τ).
    original_endpoint = prefix["nodes/$(join_index)"]
    delta = endpoint - original_endpoint
    shape = endpoint_projection_shape(degree)
    correction = shape * transpose(delta)
    correction_coefficients = interval.(Float64, correction)
    correction_H0 = rigorous_supremum_norm(correction_coefficients, K, 0)
    half_width = interval(Float64, (edges[join_index] - edges[join_index - 1]) / interval(big(2)))
    correction_profile = Sequence(Chebyshev(degree)^length(positions), vec(correction_coefficients))
    correction_H1 = sqrt(half_width * chebyshev_spatial_integral(correction_profile, K, 1, chebyshev_gram(degree)))

    # Integrate the remaining exponentials with time weight e^{αt}.
    tail_H1 = sum(envelopes[3, j] / sqrt(-I"2" * (rates[first(block), first(block)] + α))
        for (j, block) in enumerate(blocks)) * exp(α * interval(Float64, join_time))
    if !all(isguaranteed, (correction_H0, correction_H1, tail_H1)) ||
       !(all(isguaranteed, correction) && all(isguaranteed, endpoint))
        error("The exponential tail or its endpoint correction lacks a guaranteed enclosure.")
    end

    return Dict("profiles" => profiles, "spatial_orders" => orders, "coordinates" => coordinates,
        "rates" => rates, "blocks" => blocks, "norms" => norms, "envelopes" => envelopes,
        "frequency" => frequency, "alpha" => α, "join_time" => join_time, "join_index" => join_index,
        "theta" => θ, "K" => K, "degree" => degree, "endpoint" => endpoint,
        "delta" => delta, "shape" => shape, "correction_H0" => correction_H0,
        "correction_H1" => correction_H1, "tail_H1" => tail_H1)
end


# Transfer coercivity to the physical exponential tail and bound the nonlinear increase.
function connection_tail_energy(candidate, reference, old_energy, derivatives)

    join_index = candidate["join_index"]
    energy = deepcopy(old_energy)
    C_star = interval(Float64, energy["Cstar"])
    α = energy["alpha"]
    phase_delta = interval(Float64, derivatives.gamma1) * energy["phase"]
    original_H1_squared = I"0"

    # Include the endpoint correction on the piece immediately preceding the join.
    change = zeros(Interval{Float64}, length(energy["delta_z"]))
    change[join_index - 1] = candidate["correction_H0"]
    energy["delta_z"][join_index - 1] += candidate["correction_H0"]

    edges = reference["edges"]
    if !isequal_interval(edges[join_index], candidate["join_time"]) ||
       !(reference["tail"] == "zero" && all(iszero, reference["nodes/$(length(edges))"]))
        error("The reference must share the physical join and vanish at its last node and beyond.")
    end

    # Compare the original finite return with the new exponential tail on each piece.
    for piece in join_index:length(edges) - 1
        profile = connection_candidate_piece(reference, piece; bound_type = Float64)
        C = reshape(coefficients(profile), reference["degree"] + 1, :)
        H0 = rigorous_supremum_norm(C, reference["K"], 0)
        H1 = rigorous_supremum_norm(C, reference["K"], 1)
        duration = interval(Float64, edges[piece + 1] - edges[piece])
        original_H1_squared += duration * exp(I"2" * α * interval(Float64, edges[piece + 1])) * H1^2
        # With negative rates, the left endpoint bounds the H⁰ envelope on the whole piece.
        elapsed = interval(Float64, edges[piece] - candidate["join_time"])
        if !(inf(elapsed) >= 0)
            error("The exponential tail requires nonnegative elapsed time. Found $elapsed.")
        end
        tail_H0 = I"0"
        for (j, block) in enumerate(candidate["blocks"])
            rate = candidate["rates"][first(block), first(block)]
            tail_H0 += candidate["envelopes"][2, j] * exp(rate * elapsed)
        end
        energy["delta_z"][piece] = H0 + tail_H0 + phase_delta
        # The old coercivity estimate already pays for old_energy["delta_z"]. Charge only the increase.
        change[piece] = interval(max(0.0, sup(energy["delta_z"][piece] - old_energy["delta_z"][piece])))
    end

    # The H¹ change also includes the correction on the last finite piece.
    endpoint_weight = exp(α * interval(Float64, edges[join_index]))
    H1_increase = candidate["tail_H1"] + sqrt(original_H1_squared) +
        endpoint_weight * candidate["correction_H1"]
    energy["difference_H1"] += H1_increase

    # Subtract C_* times the change in H⁰ from each coercivity bound.
    finite_count = length(energy["margins"])
    energy["margins"] -= C_star * change[1:finite_count]
    energy["tail_margin"] -= C_star * interval(maximum(sup, change[finite_count + 1:end]))
    energy["finite_margin"] = interval(minimum(inf, energy["margins"]))
    energy["global_margin"] = interval(min(inf(energy["finite_margin"]), inf(energy["tail_margin"])))
    if !all(x -> isguaranteed(x) && iscommon(x), energy["margins"]) ||
       !(isguaranteed(energy["tail_margin"]) && iscommon(energy["tail_margin"])) ||
       !(all(isguaranteed, energy["delta_z"]) && isguaranteed(energy["difference_H1"])) ||
       !(inf(energy["global_margin"]) > sup(α / I"2"))
        error("The physical tail requires c_conn > α/2 and guaranteed profile norms. Found c_conn = $(energy["global_margin"]) and α/2 = $(α / I"2").")
    end

    nonlinear_increase = (I"1" + sqrt(I"2")) * C_star * derivatives.gamma2 * H1_increase

    return energy, nonlinear_increase
end


############ Fourier profiles and endpoint correction ############

# Polynomial shape used to correct the final endpoint while fixing the preceding node.
function endpoint_projection_shape(degree)

    one = interval(big(1))
    two = interval(big(2))
    μ = interval(big(6)) / interval(big(5))
    # The endpoint row at 1 has entries 1, 2, …, 2 in the stored Chebyshev basis.
    endpoint = project(Evaluation(one), Chebyshev(degree), ScalarSpace(), typeof(one))
    factors = vec(coefficients(endpoint))

    # Use the inverse squared weights μ⁻²ⁿ in the endpoint projection.
    inverse_weights = [factors[n + 1] / pown(μ, 2n) for n in 0:degree]
    result = fill(interval(big(0)), degree + 1)

    # With even and odd contributions both equal to ½, shape(−1)=0 and shape(1)=1.
    for parity in 0:1
        indices = parity + 1:2:degree + 1
        denominator = sum(factors[indices] .* inverse_weights[indices])
        result[indices] = inverse_weights[indices] / (two * denominator)
    end

    return result
end


# Uniform H⁻¹, H⁰, and H¹ bounds for each periodic profile in the exponential tail.
function tail_profile_norms(C, K)

    if !(size(C, 2) == length(spatial_modes(K)) && all(isguaranteed, C))
        error("Expected guaranteed Fourier coefficients on the spatial grid of order $K.")
    end
    weights = [interval(kx^2 + ky^2) for (kx, ky) in spatial_modes(K)]
    norms = Interval{Float64}[]

    # Sum temporal coefficient norms for a uniform-in-time Hˢ bound.
    for exponent in (-1, 0, 1)
        rows = sqrt.(vec(sum(abs2.(C) .* transpose(I"2" * pown.(weights, exponent)); dims = 2)))
        push!(norms, rows[1] + I"2" * sum(rows[2:end]))
    end
    if !all(isguaranteed, norms)
        error("One of the H⁻¹, H⁰ and H¹ profile norms lacks a guaranteed enclosure.")
    end

    return norms
end
