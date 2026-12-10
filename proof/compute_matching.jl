# Assemble the 2×2 matrix M from finite and tail matching integrals and certify M⁻¹.
# Keep separate bounds for each parameter row and for initial versus forcing data.
function connection_matching_bounds(records, initial, tail, edges, rates)

    if !(length(records) == length(edges) - 1) ||
       !isequal_interval(last(edges), tail.join_time)
        Base.error("The matching pieces must cover the finite grid through the adjoint join.")
    end
    if !all(isequal_interval.(initial["rates"], rates))
        Base.error("The initial matching data use different Floquet rates.")
    end
    count = size(rates, 1)
    integrals = zeros(Interval{BigFloat}, 2)
    forcing_gram = zeros(Interval{BigFloat}, 2, 2)
    b_squared = I"0"
    pairing_squared = zeros(Interval{Float64}, count)
    eta_H1 = zeros(Interval{Float64}, count)

    for (j, record) in enumerate(records)
        if !(isequal_interval(record.left, edges[j]) && isequal_interval(record.right, edges[j + 1])) ||
           !isequal_interval(record.alpha, tail.alpha) ||
           !all(isequal_interval.(record.rates, rates))
            Base.error("Matching piece $j must have the prescribed endpoints, weight and Floquet rates.")
        end

        # Each matching row contributes ∫e^(−λⱼt)⟨ηⱼ,b⟩. Its sign is needed in det M.
        # The Gram entries separately bound the action on arbitrary forcing f.
        integrals += record.matching_integrals
        forcing_gram += record.weighted_H1_gram
        b_squared += abs2(record.parameter_bounds.weighted_L2)
        pairing_squared += abs2.(record.pairing_L2)
        eta_H1 = upper_bound.(max.(eta_H1, record.H1_uniform))
    end

    # Mⱼ₂ = ⟨ηⱼ(0),γ̇⟩ + ∫e^(−λⱼt)⟨ηⱼ,b⟩. The infinite tail has only an absolute bound.
    matrix = copy(initial["matching_boundary"])

    for j in 1:2
        error = tail.matching_integral[j]
        # Enclose the unknown sign of the tail integral in a symmetric interval.
        matrix[j, 2] += interval(BigFloat, integrals[j], error; format = :midpoint)
    end

    inverse, determinant = connection_matching_inverse(matrix)
    parameter_rows = connection_parameter_row_bounds(inverse, initial["initial_gram"],
        forcing_gram, tail.weighted_H1_squared)

    # Combine the finite and infinite time estimates in the weighted L² norm.
    b_L2 = sqrt(b_squared + abs2(tail.b_L2))
    finite_pairing = conjugate_pair_norms(sqrt.(pairing_squared), rates)
    pairing_L2 = hypot.(finite_pairing, tail.pairing_L2)
    eta_H1 = conjugate_pair_norms(eta_H1, rates)
    eta_H1 = upper_bound.(max.(eta_H1, tail.bounds.H1))
    eta_initial = conjugate_pair_norms(initial["H0"], rates)
    if !(all(isguaranteed, inverse) && isguaranteed(determinant))
        Base.error("The determinant or inverse of the matching matrix has no guaranteed enclosure.")
    end

    return Dict("matrix" => matrix, "inverse" => inverse, "determinant" => determinant,
        "theta_rows" => parameter_rows.rows, "parameter_rows" => parameter_rows,
        "finite_integrals" => integrals, "forcing_gram" => forcing_gram, "b_L2" => b_L2,
        "pairing_L2" => pairing_L2, "eta_H1" => eta_H1, "eta_initial" => eta_initial,
        "rates" => rates, "alpha" => tail.alpha, "edges" => edges,
        "matching_invertibility_proved" => true)
end


############ Boundary pairings at t = 0 ############

# Enclose the departure chart, orbit trace, and initial matching residual.
# Return boundary norms, adjoint pairings, and the inherited initial error separately.
function connection_initial_data(candidate, adjoints, periodic, bundle, chart,
    periodic_certificate, chart_certificate, derivatives, w_H1; rates, radius_limit)

    K = maximum((candidate["K"], periodic["K"], bundle["K"], maximum(chart["spatial_orders"])))
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(K)))
    θ = candidate["theta"]
    Ω = periodic_certificate["frequency_enclosure"]
    μ = interval(big(1)) / interval(big(20000))
    if !issubset_interval(μ, chart_certificate["bounds"].mu)
        error("The scale μ = $μ lies outside the validated chart scale $(chart_certificate["bounds"].mu).")
    end

    # Initial defect w(0)+γ(θ₂)−P(θ₁,0), in common spatial coordinates.
    Γ = positive_coefficients(periodic["Gamma"], periodic["M"])
    value = zeros(Interval{BigFloat}, length(positions))
    gamma_t = zero(value)
    node_columns = [positions[k] for k in spatial_modes(candidate["K"])]
    value[node_columns] = interval.(BigFloat, candidate["nodes/1"])
    shifted = rigorous_fourier_value(Γ, Ω * θ[2])
    origin = rigorous_fourier_value(Γ, interval(big(0)))
    derivative = rigorous_fourier_value(Γ, Ω * θ[2]; derivative = 1, frequency = Ω)
    # P(0,0) = γ(0), so the constant Taylor term enters as γ(θ₂) − γ(0).
    add_spatial_field!(value, shifted - origin, periodic["K"], positions, interval(big(1)))
    add_spatial_field!(gamma_t, derivative, periodic["K"], positions, interval(big(1)))

    # Coefficients of P(s,0) − γ(0) in s = μθ₁. The first profile is V.
    profiles = (bundle["V"], chart["profiles"]...)
    spatial_orders = [bundle["K"]; chart["spatial_orders"]]
    temporal_orders = [bundle["M"]; chart["temporal_orders"]]
    degree = length(profiles)
    traces = zeros(Interval{BigFloat}, degree + 1, length(positions))
    for (k, profile) in enumerate(profiles)
        columns = [positions[mode] for mode in spatial_modes(spatial_orders[k])]
        Pₖ = positive_coefficients(profile, temporal_orders[k])
        traces[k + 1, columns] = rigorous_fourier_value(Pₖ, interval(big(0)))
    end
    P = Sequence(Taylor(degree)^length(positions), vec(traces))
    s = μ * θ[1]
    value -= P(s)
    tangent = μ * differentiate(P)(s)

    # Keep the polynomial initial residual separate from inherited errors.
    C_t = interval(BigFloat, derivatives.Ct)
    ρ = abs(θ[1])
    bounds = chart_certificate["bounds"]
    # Both γ(θ₂) and P₀(0) use the validated orbit. The prefix errors already contain μᵏ.
    e₀ = interval(big(2)) * periodic_certificate["refined"].radius
    errors_X = Sequence(Taylor(bounds.N), [e₀; bounds.prefix.errors_X[1:bounds.N]])
    inherited_error = errors_X(ρ)
    departure_error = differentiate(errors_X)(ρ)

    # Use the validated chart tail for the remaining coefficients and their derivative.
    inherited_error += pown(ρ, bounds.N + 1) * bounds.radius
    inherited_error *= C_t
    departure_error += chart_derivative_tail_weight(bounds.N, ρ, 1) * bounds.radius
    departure_error *= C_t
    gamma_error = abs(Ω) * C_t * derivatives.e1
    departure_norm = sqrt(interval(big(2)) * sum(abs2, tangent)) + departure_error
    gamma_norm = sqrt(interval(big(2)) * sum(abs2, gamma_t)) + gamma_error
    nonlinear_bound, curvature = connection_nonlinear_bound(bounds, θ[1], radius_limit,
        derivatives, periodic_certificate["bounds"], w_H1)

    # At t = 0, pair the two boundary columns and the initial defect with each ηⱼ.
    fields = reshape(interval.(BigFloat, adjoints["nodes/1"]),
        length(spatial_modes(adjoints["K"])), adjoints["number_fields"])
    columns = [positions[k] for k in spatial_modes(adjoints["K"])]
    centers = transpose(fields) * hcat(tangent[columns], gamma_t[columns], value[columns])
    # Both spatial representatives ±k contribute to a real Fourier pairing.
    centers *= interval(big(2))
    H0 = sqrt.(interval(big(2)) * vec(sum(abs2, fields; dims = 1)))
    errors = H0 * transpose([departure_error, gamma_error, inherited_error])
    pairings = interval.(BigFloat, centers, errors; format = :midpoint)

    # Moving the boundary columns in w(0) = v₀ + ∂₁P θ₁ − γ̇ θ₂ to the left
    # gives −⟨ηⱼ(0),∂₁P⟩ and +⟨ηⱼ(0),γ̇⟩ in M.
    initial_gram = transpose(fields[:, 1:2]) * fields[:, 1:2]
    initial_gram *= interval(big(2))
    matching_boundary = hcat(-pairings[1:2, 1], pairings[1:2, 2])
    departure_profile = polynomial_sequence(reshape(complex.(tangent), 1, :), K)
    gamma_profile = polynomial_sequence(reshape(complex.(gamma_t), 1, :), K)
    v0_center = polynomial_sequence(reshape(complex.(value), 1, :), K)
    center_norm = sqrt(interval(big(2)) * sum(abs2, value))
    if !(all(isguaranteed, centers) && all(isguaranteed, pairings)) ||
       !all(isguaranteed, (inherited_error, departure_norm, gamma_norm, nonlinear_bound))
        error("The departure data or their adjoint pairings lack guaranteed enclosures.")
    end
    boundary = Dict("departure_profile" => departure_profile, "departure_K" => K,
        "departure_error" => departure_error, "departure_norm" => departure_norm,
        "gamma_profile" => gamma_profile, "gamma_K" => K, "gamma_error" => gamma_error,
        "gamma_norm" => gamma_norm, "radius_limit" => radius_limit,
        "nonlinear_bound" => nonlinear_bound, "curvature" => curvature, "theta" => θ)
    residual = Dict("v0_center" => v0_center, "K" => K, "center_norm" => center_norm,
        "inherited_error" => inherited_error, "theta" => θ)
    initial = Dict("centers" => centers, "errors" => errors, "pairings" => pairings,
        "H0" => H0, "initial_gram" => initial_gram, "matching_boundary" => matching_boundary,
        "rates" => rates, "nonstable" => [1, 2])

    return (; boundary, residual, initial)
end


############ Matching integrals on a finite piece ############

# Compute the signed matching integrals and the forcing Gram matrix on one time piece.
function connection_matching_piece(adjoints, parameter, piece_index; rates)

    K = adjoints["K"]
    degree = adjoints["degree"]
    edges = adjoints["edges"]
    if !isequal_interval(edges[piece_index], parameter["left"]) ||
       !isequal_interval(edges[piece_index + 1], parameter["right"])
        Base.error("Adjoint and parameter forcing endpoints differ on piece $piece_index.")
    end
    η = connection_candidate_piece(adjoints, piece_index; bound_type = BigFloat)
    fields = reshape(coefficients(η), degree + 1, length(spatial_modes(K)), adjoints["number_fields"])
    count = size(fields, 3)
    if !all(isguaranteed, rates) ||
       !(findall(j -> inf(rates[j, j]) >= 0, 1:count) == [1, 2])
        Base.error("The matching rates must define guaranteed intervals with nonstable rows 1 and 2.")
    end
    C = reshape(coefficients(parameter["profile"]), parameter["degree"] + 1, :)
    α = parameter["alpha"]
    time_interval = interval(Float64, inf(parameter["left"]), sup(parameter["right"]))
    half_width = interval(Float64, parameter["half_width"])
    gram_field = chebyshev_gram(degree)
    pairing_L2 = zeros(Interval{Float64}, count)
    H1_uniform = zeros(Interval{Float64}, count)
    matching_integrals = zeros(Interval{BigFloat}, 2)
    weighted_H1_gram = zeros(Interval{BigFloat}, 2, 2)
    pairings = Sequence[]

    # Pair b with each row before integrating its squared modulus.
    for j in 1:count
        field = interval.(Float64, fields[:, :, j])
        H1_uniform[j] = rigorous_supremum_norm(field, K, 1)
        pairing = chebyshev_spatial_pairing(field, K, C, parameter["K"])
        push!(pairings, pairing)
        polynomial_L2 = scalar_chebyshev_L2(pairing, half_width)
        pairing_L2[j] = exp(α * time_interval) * (polynomial_L2 + H1_uniform[j] * parameter["error_L2"])

        if j <= 2
            # The two nonstable rows also determine the signed matching integrals.
            value = integrate_exponential_chebyshev(pairing, -rates[j, j], parameter["center"], parameter["half_width"])
            profile = Sequence(Chebyshev(degree)^size(field, 2), vec(field))
            H1_L2 = sqrt(half_width * chebyshev_spatial_integral(profile, K, 1, gram_field))
            error = exp(-rates[j, j] * time_interval) * H1_L2 * parameter["error_L2"]
            matching_integrals[j] = interval(BigFloat, value, error; format = :midpoint)
        end
    end

    # The forcing kernels are e^(−(α+λⱼ)t)ηⱼ in H¹. Their inner products retain
    # the cross term between the two rows when M⁻¹ is applied.
    for i in 1:2, j in i:2
        pairing = chebyshev_spatial_pairing(fields[:, :, i], K, fields[:, :, j], K; exponent = 1)
        rate = -I"2" * α - rates[i, i] - rates[j, j]
        value = integrate_exponential_chebyshev(pairing, rate, parameter["center"], parameter["half_width"])
        weighted_H1_gram[i, j] = value
        weighted_H1_gram[j, i] = value
    end

    if !(all(isguaranteed, pairing_L2) && all(isguaranteed, matching_integrals)) ||
       !all(isguaranteed, weighted_H1_gram)
        Base.error("The matching integrals, weighted pairings or Gram matrix lack guaranteed enclosures.")
    end
    parameter_bounds = (; weighted_L2 = parameter["weighted_L2"], error_L2 = parameter["error_L2"])
    return (; matching_integrals, weighted_H1_gram, pairing_L2,
        pairings, H1_uniform, alpha = α, rates, parameter_bounds,
        left = parameter["left"], right = parameter["right"])
end


# Compute b = B(γ̇,w) + B(w,γ̇) on one piece with its inherited errors.
function connection_parameter_piece(candidate, orbit, certificate, derivatives, piece_index;
    core_K = 48, core_degree = 20, α = I"3/2000")

    if !(orbit.derivative == 1)
        error("The phase forcing b requires the first time derivative of γ.")
    end
    K = orbit.K
    degree = orbit.degree
    if !(candidate["K"] == K && candidate["degree"] == degree) ||
       !isequal_interval(candidate["edges"][piece_index], orbit.left) ||
       !isequal_interval(candidate["edges"][piece_index + 1], orbit.right)
        error("The profile and γ̇ must share a grid and polynomial orders on piece $piece_index.")
    end
    profile = connection_candidate_piece(candidate, piece_index; bound_type = BigFloat)
    w = reshape(coefficients(profile), degree + 1, :)
    gamma_t = reshape(coefficients(orbit.profile), degree + 1, :)

    # b multiplies the phase correction θ₂. Compute both orders of B on the retained modes.
    retained_K = min(core_K, K)
    retained_degree = min(core_degree, degree)
    w_core, w_tail = split_connection_polynomial(w, K, retained_K, retained_degree)
    gamma_core, gamma_tail = split_connection_polynomial(gamma_t, K, retained_K, retained_degree)
    parameter_profile, parameter_K = connection_parameter_polynomial(w_core, gamma_core, retained_K)
    parameter_degree = 2retained_degree

    # Integrate the squared H⁻¹ norm of the polynomial on the physical piece.
    half_width = interval(Float64, orbit.half_width)
    polynomial_L2 = sqrt(half_width * chebyshev_spatial_integral(parameter_profile, parameter_K, -1,
                                                               chebyshev_gram(parameter_degree)))
    w_float = interval(Float64, profile)
    w_H1 = rigorous_supremum_norm(reshape(coefficients(w_float), degree + 1, :), K, 1)
    w_L2_H1 = sqrt(half_width * chebyshev_spatial_integral(w_float, K, 1, chebyshev_gram(degree)))

    # Enclose the change due to the orbit, its Fourier conversion and the discarded modes.
    C_star = certificate["bounds"].CB / derivatives.Ct
    conversion_H0 = sqrt(I"2") * interval(Float64, orbit.transport_remainder)
    orbit_H0 = abs(certificate["frequency_enclosure"]) * derivatives.Ct * derivatives.e1
    error_operator = (I"1" + sqrt(I"2")) * C_star * (conversion_H0 + orbit_H0)
    truncation_uniform = connection_parameter_remainder(gamma_core, gamma_tail, w_tail, K,
        retained_K, w_H1, C_star)
    # The discarded-mode bound is uniform in t, hence its L² contribution gains √(right−left).
    error_L2 = error_operator * w_L2_H1 + sqrt(I"2" * half_width) * truncation_uniform
    complete_L2 = polynomial_L2 + error_L2
    time_interval = interval(Float64, inf(orbit.left), sup(orbit.right))
    weighted_L2 = exp(α * time_interval) * complete_L2
    if !all(isguaranteed, (error_L2, complete_L2, weighted_L2))
        error("The weighted norm of b on piece $piece_index has no guaranteed enclosure.")
    end

    return Dict("profile" => parameter_profile, "K" => parameter_K, "degree" => parameter_degree,
        "error_L2" => error_L2,
        "weighted_L2" => weighted_L2, "alpha" => α,
        "left" => orbit.left, "right" => orbit.right,
        "center" => orbit.center, "half_width" => orbit.half_width)
end
