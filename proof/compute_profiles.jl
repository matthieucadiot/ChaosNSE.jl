############ The periodic orbit and its time derivatives ############

# Enclose the periodic orbit or its derivative on one physical connection interval.
function connection_orbit_piece(periodic, certificate, edges, shift, piece;
    derivative = 0, K = 84, M = 160, degree = 32)

    Ω = certificate["frequency_enclosure"]
    Γ = positive_coefficients(periodic["Gamma"], periodic["M"])
    core = truncate_coefficients(Γ, periodic["K"], K, M)
    discarded = I"0"

    # Bound the discarded Fourier coefficients of the physical time derivative.
    weights = abs.(fourier_derivative_factors(periodic["M"], derivative, interval(Float64, Ω)))
    for (j, (kx, ky)) in enumerate(spatial_modes(periodic["K"])), n in 0:periodic["M"]
        if max(abs(kx), abs(ky)) > K || n > M
            value = interval(Float64, Γ[n + 1, j])
            discarded += interval(n == 0 ? 1 : 2) * weights[n + 1] * abs(value)
        end
    end

    # Map the physical interval to the Chebyshev interval [-1,1].
    left = edges[piece]
    right = edges[piece + 1]
    center = (left + right) / I"2"
    half_width = (right - left) / I"2"
    prepared = prepare_fourier_chebyshev(M, degree, Ω, half_width)
    profile, remainder = fourier_chebyshev_profile(core, center, shift, prepared; derivative)
    transport_remainder = sum(remainder) + discarded
    if !isguaranteed(transport_remainder)
        error("The Fourier-to-Chebyshev remainder on piece $piece has no guaranteed enclosure.")
    end

    return (; profile, transport_remainder, K, degree, derivative, left, right, center, half_width)
end


# Bounds for the exact orbit's time derivatives and the errors inherited from its certificate.
function orbit_derivative_bounds(input, certificate)

    residual = certificate["residual"]
    M = input["M"]
    K = input["K"]
    Γ = interval.(Float64, positive_coefficients(input["Gamma"], M))
    psi0 = positive_coefficients(input["observations"][1])
    f = interval.(Float64, positive_coefficients(residual["residual"]))
    outside = interval(Float64, residual["norm_outside"])
    f_derivatives = Interval{Float64}[]

    # The complete quadratic residual has temporal order at most 2M.
    for order in 1:2
        retained = rigorous_time_space_norm(time_derivative(f, order), residual["retained_K"], -1)
        omitted = pown(interval(2M), order) * outside
        push!(f_derivatives, hypot(retained, omitted))
    end

    # G₁,G₂,G₃ are derivatives in periodic phase. Powers of Ω enter only for physical time.
    G1 = time_derivative(Γ)
    G2 = time_derivative(Γ, 2)
    G3 = time_derivative(Γ, 3)
    ξ = input["xi"]
    G1_X = graph_norm(G1, K, ξ)
    G2_X = graph_norm(G2, K, ξ)
    G2_Y = rigorous_time_space_norm(G2, K, -1)
    G3_Y = rigorous_time_space_norm(G3, K, -1)
    psi1_Y = rigorous_time_space_norm(time_derivative(psi0), 32, -1)
    psi2_Y = rigorous_time_space_norm(time_derivative(psi0, 2), 32, -1)
    radius = certificate["bounds"].radius
    C_B = certificate["bounds"].CB
    phase = certificate["bounds"].phase
    inverse = certificate["exact_inverse_bound"]

    # For h = Γ̃ − Γ̄, aₘ bounds the multiple of ∂τΓ̄ removed from ∂τᵐh to satisfy the phase condition.
    # Apply the bordered inverse to the projected equation to bound ‖∂τh‖_X and ‖∂τ²h‖_X.
    a1 = psi1_Y * radius / abs(phase)
    a2 = psi2_Y * radius / abs(phase)
    C1 = f_derivatives[1] + radius * interval(max(sup(G2_Y), sup(I"2" * C_B * G1_X)))
    e1 = (I"1" + a1) * inverse * C1 + a1 * G1_X
    C2 = f_derivatives[2] + radius * interval(max(sup(G3_Y), sup(I"2" * C_B * G2_X)))
    C2 += I"2" * C_B * e1 * (I"2" * G1_X + e1)
    e2 = inverse * (C2 + a2 * C1) + a2 * G1_X

    # The time trace bound and Ω convert the phase derivatives into physical ones.
    C_t = time_trace_constant(ξ)
    Ω = interval(Float64, certificate["frequency_enclosure"])
    gamma1 = Ω * (rigorous_supremum_norm(G1, K, 0) + C_t * e1)
    gamma2 = Ω^2 * (rigorous_supremum_norm(G2, K, 0) + C_t * e2)
    if !all(isguaranteed, (a1, a2, C1, C2, e1, e2, gamma1, gamma2))
        error("The first or second time derivative of the periodic orbit has no guaranteed bound.")
    end

    return (; e1, e2, gamma1, gamma2, Ct = C_t)
end


############ Norms of the connecting trajectory ############

# Weighted L² norm of the finite connection in H¹, used in the parameter forcing.
function connection_H1_norm(file, α)

    H1_squared = I"0"

    if !(file["tail"] == "zero")
        error("The finite reference profile requires a zero tail.")
    end
    edges = interval.(Float64, file["edges"])
    K = file["K"]
    gram = chebyshev_gram(file["degree"])
    if !all(iszero, file["nodes/$(length(edges))"])
        error("The last node of the finite reference must vanish.")
    end

    # Integrate each H¹ Gram polynomial with its physical half-width and weight.
    for j in 1:length(edges) - 1
        piece = connection_candidate_piece(file, j)
        profile = interval(Float64, piece)
        duration = edges[j + 1] - edges[j]
        if !(inf(duration) > 0)
            error("The physical duration of reference piece $j must be positive. Found $duration.")
        end
        weight = exp(I"2" * α * interval(inf(edges[j]), sup(edges[j + 1])))
        H1_squared += weight * duration / I"2" * chebyshev_spatial_integral(profile, K, 1, gram)
    end

    H1 = sqrt(H1_squared)
    if !isguaranteed(H1)
        error("The weighted H¹ norm of the reference profile has no guaranteed enclosure.")
    end

    return H1
end


# Uniform H⁰ and weighted L²(H¹) bounds from the adjoint join to infinity.
function connection_tail_norms(file, α, start)

    H0_sup = I"0"
    H1_squared = I"0"

    if !(file["tail"] == "zero")
        error("The finite reference profile requires a zero tail.")
    end
    edges = file["edges"]
    if !(1 <= start <= length(edges))
        error("The adjoint join index $start is outside the reference grid.")
    end
    K = file["K"]
    weights = [interval(2 * (kx^2 + ky^2)) for (kx, ky) in spatial_modes(K)]
    if !all(iszero, file["nodes/$(length(edges))"])
        error("The final reference node must vanish on the zero tail.")
    end

    # Sum the Chebyshev coefficients to bound the profile uniformly on each cell.
    for j in start:length(edges) - 1
        piece = connection_candidate_piece(file, j)
        C = reshape(interval.(Float64, coefficients(piece)), file["degree"] + 1, :)
        envelope = coefficient_envelope(C)
        H0 = sqrt(I"2" * sum(abs2, envelope))
        H0_sup = interval(max(sup(H0_sup), sup(H0)))
        duration = interval(Float64, edges[j + 1] - edges[j])
        weight = exp(I"2" * α * interval(Float64, edges[j + 1]))
        H1_squared += duration * weight * sum(weights .* abs2.(envelope))
    end

    H1 = sqrt(H1_squared)
    if !(isguaranteed(H0_sup) && isguaranteed(H1))
        error("The reference tail norms lack guaranteed enclosures.")
    end

    return (; join_time = edges[start], alpha = α, H0_sup, H1)
end


############ Periodic adjoints at the phase of the candidate ############

# Bound the change between the periodic observations and the chosen adjoint-tail coordinates.
function observation_change(periodic, tail, certificate)

    differences = fill(I"0", length(periodic["observations"]))
    rows = tail["order"]
    n = length(differences)
    if !(length(rows) == length(tail["observations"]) >= n && isperm(view(rows, 1:n)))
        error("The first $n tail rows must contain each of the $n periodic observations exactly once.")
    end

    # Use the saved row order to compare both profiles in the same Fourier basis.
    for j in 1:n
        index = rows[j]
        K = tail["spatial_orders"][j]
        M = tail["temporal_orders"][j]
        positions = Dict(k => i for (i, k) in enumerate(spatial_modes(K)))
        columns = [positions[k] for k in spatial_modes(periodic["observation_K"])]
        difference = positive_coefficients(tail["observations"][j], M)
        reference = positive_coefficients(periodic["observations"][index], periodic["observation_M"])
        difference[1:size(reference, 1), columns] -= reference
        differences[index] = rigorous_supremum_norm(difference, K, -1)
    end

    # Young's inequality gives twice the sum of the squared H⁻¹ differences.
    weight = I"2"
    loss = I"2" * sum(abs2, differences)
    c_reference = certificate["bounds"].c - loss
    if !(isguaranteed(c_reference) && inf(c_reference) > 0)
        error("The periodic observation change gives c = $c_reference after subtracting $loss. Required c > 0.")
    end

    return (; differences, weight, c_reference)
end


# At the candidate phase the tail coefficients are √2 ψₙ exp(inΩδ), with δ = θ_ref − θ_candidate.
# This translation preserves the physical adjoints used in the Green bounds.
function connection_adjoint_phase(tail, candidate, certificate, derivatives, change)

    # A shift δ in physical time gives the Fourier phase Ωδ.
    shift = tail["theta"][2] - candidate["theta"][2]
    angle = interval(BigFloat, certificate["frequency_enclosure"]) * shift
    C_star = interval(Float64, certificate["bounds"].CB / derivatives.Ct)
    # The change in the orbit is at most |δ| sup‖γ̇‖₀. Multiplication by C_* gives its cost in energy.
    phase_loss = C_star * interval(Float64, derivatives.gamma1) * abs(interval(Float64, shift))
    periodic_margin = change.c_reference - certificate["bounds"].CB * certificate["bounds"].radius - phase_loss
    if !all(isguaranteed, (shift, angle, phase_loss, periodic_margin))
        error("The orbit phase shift or its coercivity loss lacks a guaranteed enclosure.")
    end

    return (; reference_shift = tail["theta"][2], candidate_shift = candidate["theta"][2],
        shift, angle, weight = change.weight, phase_loss, periodic_margin)
end


# Profile and defect bounds needed to compare the adjoint tail with the periodic observations.
function tail_observation_bounds(periodic, tail, certificate)

    count = length(tail["observations"])
    H1 = zeros(Interval{Float64}, count)
    defects = zeros(Interval{Float64}, count)
    groups = tail_blocks(tail["rates"])

    # Take the real diagonal and off-diagonal rates for each Floquet block.
    if !all(isthin, tail["rates"])
        error("The numerical Floquet rates must be point intervals.")
    end

    for group in groups
        j = first(group)
        K = tail["spatial_orders"][j]
        M = tail["temporal_orders"][j]
        C = positive_coefficients(tail["observations"][j], M)
        a = mid(tail["rates"][j, j])
        b = length(group) == 1 ? 0.0 : -mid(tail["rates"][j, last(group)])
        data = Dict("K" => K, "M" => M, "profiles" => tail["observations"][group],
            "a" => a, "b" => b,
            "character" => coefficient_character(C, K))
        bounds = periodic_observation_bounds(periodic, data, certificate)
        H1[group] = bounds.H1
        defects[group] = bounds.rho
    end

    return (; H1 = conjugate_pair_norms(H1, tail["rates"]),
        defects = conjugate_pair_norms(defects, tail["rates"]))
end


# Uniform bounds for the periodic adjoints and their required derivatives.
function periodic_observation_bounds(periodic, data, certificate; core_K = 64, core_M = 128)

    core, remainder, Ω, frequency_error = let file = periodic
        K = file["K"]
        M = file["M"]
        profile = file["Gamma"]
        full = reshape(coefficients(profile), 2 * M + 1, :)
        Γ = view(full, M + 1:2 * M + 1, :)
        core = ComplexF64.(mid.(truncate_coefficients(Γ, K, core_K, core_M)))
        positions = Dict(k => j for (j, k) in enumerate(spatial_modes(core_K)))

        # Subtract the retained midpoint coefficients from the full orbit enclosure.
        remainder = I"0"

        for (j, k) in enumerate(spatial_modes(K)), n in 0:M
            value = interval(Float64, Γ[n + 1, j])

            if haskey(positions, k) && n <= core_M
                value -= interval(core[n + 1, positions[k]])
            end

            remainder += interval(n == 0 ? 1 : 2) * abs(value)
        end

        Ω = Float64(mid(file["Omega"]))
        frequency_error = abs(interval(Float64, file["Omega"]) - interval(Ω))

        core, remainder, Ω, frequency_error
    end
    GC.gc()

    K = data["K"]
    M = data["M"]
    # Only real profiles with guaranteed point coefficients can be replaced by these midpoints.
    fields = [mid.(real_profile_coefficients(field, K, M, data["character"])) for field in data["profiles"]]
    prepared = prepare_adjoint_products(core, core_K, K, M)
    ρ = Interval{Float64}[]
    H1 = Interval{Float64}[]
    mixed_constant = (I"1" + sqrt(I"2")) * certificate["bounds"].CB
    orbit_error = certificate["bounds"].radius

    # Compute the polynomial defect and the errors inherited from the orbit.
    for j in eachindex(fields)
        field = fields[j]
        other = length(fields) == 1 ? field : fields[3 - j]
        b = j == 1 ? data["b"] : -data["b"]
        residual, residual_K = adjoint_polynomial_residual(field, other, data["a"], b,
                                                           K, Ω, data["character"], prepared)
        if !all(isguaranteed, residual)
            error("The Fourier residual coefficients of periodic observation $j lack guaranteed enclosures.")
        end
        field_interval = interval.(field)
        field_H1 = rigorous_supremum_norm(field_interval, K, 1)
        derivative = rigorous_supremum_norm(time_derivative(field_interval), K, -1)
        # One orbit radius bounds the sum of the frequency and profile errors, so take the larger multiplier.
        inherited = orbit_error * interval(max(sup(derivative), sup(mixed_constant * field_H1)))
        polynomial_bound = sampled_uniform_norm(residual, residual_K)
        discarded_bound = remainder * field_H1
        frequency_bound = frequency_error * derivative
        bound = polynomial_bound + discarded_bound + frequency_bound + inherited
        if !isguaranteed(bound)
            error("The complete defect bound for periodic observation $j has no guaranteed enclosure.")
        end
        push!(ρ, bound)
        push!(H1, field_H1)
    end

    return (; rho = ρ, H1)
end


# Define the final adjoint node by the periodic tail at the same enclosed exact frequency.
# This common definition is used to enforce continuity at the tail join.
function terminal_connection_observations(data, K, frequency, amplitude)

    number_fields = length(data["observations"])
    spatial_orders = data["spatial_orders"]
    temporal_orders = data["temporal_orders"]
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(K)))
    values = zeros(Interval{BigFloat}, length(positions), number_fields)
    angle = interval(BigFloat, frequency) * (data["join_time"] + data["theta"][2])

    # Evaluate each terminal profile at the validated frequency and the adjoint join.
    for j in 1:number_fields
        if !(spatial_orders[j] <= K)
            error("Terminal row $j needs spatial order $(spatial_orders[j]), exceeding K = $K.")
        end
        M = temporal_orders[j]
        C = positive_coefficients(data["observations"][j], M)
        field = rigorous_fourier_value(C, angle)
        columns = [positions[k] for k in spatial_modes(spatial_orders[j])]
        values[columns, j] = field
    end

    # values stores one periodic profile per column. Mixing by I+C and scaling gives the stored terminal rows.
    correction = interval.(BigFloat, data["correction"])
    change = one(correction) + correction
    scales = interval.(BigFloat, data["amplitudes"]) * interval(BigFloat, amplitude)
    result = (values * change) .* transpose(scales)
    if !all(isguaranteed, result)
        error("The periodic terminal observations have no guaranteed enclosure.")
    end

    return result
end
