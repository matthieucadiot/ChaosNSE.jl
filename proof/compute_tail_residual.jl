# Combine linear, nonlinear, and endpoint contributions into the weighted physical-tail residual.
function connection_tail_residual(data, leading, other, nonlinear, endpoint)

    residuals = zeros(Interval{Float64}, length(data["profiles"]))

    if sort([mode.order for mode in other]) != collect(2:length(residuals))
        error("The physical-tail residual needs one linear residual for every profile after the first.")
    end
    for mode in other
        residuals[mode.order] = mode.complete_L2
    end
    α = data["alpha"]
    period = I"2" * interval(Float64, π) / interval(Float64, data["frequency"])
    weight = exp(α * interval(Float64, data["join_time"]))
    # The slowest mode already includes its amplitude and the integral from τ to infinity.
    contributions = Interval{Float64}[leading.weighted_L2]

    for block in data["blocks"][2:end]
        rate = data["rates"][first(block), first(block)]

        # A conjugate pair gives one residual norm at its common decay rate.
        if !(sup(rate + α) < 0)
            error("The weighted tail integral needs λ+α < 0. Found $(rate + α).")
        end
        if length(block) == 2
            i, j = block
            if !isequal_interval(data["rates"][i, i], data["rates"][j, j]) ||
               !isequal_interval(data["rates"][i, j], -data["rates"][j, i])
                error("Rows $i and $j must form a conjugate pair in the real rate matrix.")
            end
        end
        amplitude = sqrt(sum(abs2, interval.(Float64, data["coordinates"][block])))

        # Sum its squared residual over all periods by a geometric series.
        residual = sqrt(sum(abs2, residuals[block]))
        factor = sqrt(period / (-expm1(I"2" * (rate + α) * period)))
        push!(contributions, weight * amplitude * factor * residual)
    end
    # The profiles overlap in time. Sum the individual L² bounds by the triangle inequality.
    tail_weighted_L2 = sum(contributions) + nonlinear.weighted_L2
    endpoint_weighted_L2 = endpoint.weighted_L2
    total_weighted_L2 = tail_weighted_L2 + endpoint_weighted_L2
    if !all(isguaranteed, contributions) ||
       !all(isguaranteed, (tail_weighted_L2, endpoint_weighted_L2, total_weighted_L2))
        error("The combined tail and endpoint residuals have no guaranteed enclosure.")
    end

    return (; contributions, residuals, tail_weighted_L2, endpoint_weighted_L2,
        total_weighted_L2)
end


############ Residuals of the exponential profiles and the join ############

# Compute the linear residual of the leading slow-mode profile on one period.
function connection_leading_tail(candidate, periodic, certificate, derivatives; core_K = 96, core_M = 160)

    K = candidate["spatial_orders"][1]
    V = positive_coefficients(candidate["profiles"][1])
    M = size(V, 1) - 1
    Γ = positive_coefficients(periodic["Gamma"], periodic["M"])
    gamma_K = periodic["K"]
    core = truncate_coefficients(Γ, gamma_K, core_K, core_M)
    # The discarded coefficients are bounded before taking midpoints.
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(gamma_K)))
    columns = [positions[k] for k in spatial_modes(core_K)]
    Γ[1:core_M + 1, columns] .= complex(interval(big(0)))
    discarded_H0 = tail_profile_norms(interval.(Float64, Γ), gamma_K)[2]
    Γ = nothing
    GC.gc()
    check_character(core, core_K, 0)
    check_character(V, K, 0)
    if !(all(isreal, view(core, 1, :)) && all(isreal, view(V, 1, :)))
        error("The constant temporal coefficients of Γ and V must be real.")
    end

    # The residual has degree ≤ core_M+M. Symmetry makes its squared H⁻¹ norm π-periodic,
    # so these core_M+M+1 samples give its exact mean up to interval rounding.
    count = core_M + M + 1
    values = Interval{Float64}[]
    gamma_values = certified_half_period_samples(core, count)
    v_values = certified_half_period_samples(V, count)
    v_derivatives = certified_half_period_samples(V, count; derivative = 1, frequency = candidate["frequency"])
    grid = nextprod((2, 3, 5), K + core_K + 1)
    shape = (grid, grid, 1)
    # Only the two spatial indices shift when odd modes are multiplied.
    phase = product_phase_grid(shape)

    for node in 1:count
        v = interval.(BigFloat, view(v_values, node, :))
        derivative = interval.(BigFloat, view(v_derivatives, node, :))
        gamma = interval.(BigFloat, view(gamma_values, node, :))
        push!(values, linear_tail_point_squared(v, derivative, gamma, K, core_K,
            candidate["rates"][1, 1], shape, phase))
    end

    # Take the L² norm over one period and bound the discarded orbit coefficients.
    polynomial_L2 = sqrt(sum(values) / interval(count))
    C_star = interval(Float64, certificate["bounds"].CB) / interval(Float64, derivatives.Ct)
    discarded = (I"1" + sqrt(I"2")) * C_star * discarded_H0 * candidate["norms"][3, 1]
    period = I"2" * interval(Float64, π) / interval(Float64, candidate["frequency"])
    α = candidate["alpha"]
    decay = candidate["rates"][1, 1] + α

    # Sum the exponentially weighted contributions from successive periods.
    periodic_factor = sqrt(period / (-expm1(I"2" * decay * period)))
    # The orbit error is uniform in phase. Its squared exponential integrates to 1/(−2 decay).
    inherited = (I"1" + sqrt(I"2")) * C_star * interval(Float64, certificate["uniform_error"]) *
        candidate["norms"][3, 1] / sqrt(-I"2" * decay)
    weighted_L2 = exp(α * interval(Float64, candidate["join_time"])) *
        abs(interval(Float64, candidate["coordinates"][1])) * (periodic_factor * (polynomial_L2 + discarded) + inherited)
    if !all(isguaranteed, (polynomial_L2, discarded, weighted_L2))
        error("The weighted leading tail residual has no guaranteed enclosure.")
    end

    return (; polynomial_L2, discarded, inherited, weighted_L2)
end


# Bound the residual contributions of the remaining exponential tail profiles.
function connection_other_tail(candidate, periodic, certificate, derivatives; core_K = 64, core_M = 128)

    Γ = positive_coefficients(periodic["Gamma"], periodic["M"])
    gamma_K = periodic["K"]
    core = truncate_coefficients(Γ, gamma_K, core_K, core_M)
    core = interval.(Float64, core)
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(gamma_K)))
    columns = [positions[k] for k in spatial_modes(core_K)]
    Γ[1:core_M + 1, columns] .= complex(interval(big(0)))
    discarded_H0 = tail_profile_norms(interval.(Float64, Γ), gamma_K)[2]
    Γ = nothing
    GC.gc()
    C_star = interval(Float64, certificate["bounds"].CB) / interval(Float64, derivatives.Ct)
    frequency = interval(Float64, candidate["frequency"])
    results = NamedTuple[]

    # Each profile contributes its time derivative, diffusion and linearized transport.
    for order in 2:7
        K = candidate["spatial_orders"][order]
        C = positive_coefficients(candidate["profiles"][order])
        character = coefficient_character(C, K)
        product = floating_fourier_transport(core, core_K, C, K; character_B = character)
        residual = product.coefficients
        output_positions = Dict(k => j for (j, k) in enumerate(spatial_modes(product.K)))
        derivative = fourier_derivative_factors(size(C, 1) - 1, 1, frequency)
        laplacian = real.(spatial_fourier_diagonal(Laplacian(), K))

        for (j, k) in enumerate(spatial_modes(K))
            diffusion = -I"19/500" * interval(laplacian[j])
            @views residual[axes(C, 1), output_positions[k]] .+= (diffusion .+ derivative) .* C[:, j]
        end

        # The real rate matrix couples the two members of each conjugate pair.
        for row in 1:7
            rate = candidate["rates"][row, order]
            iszero(rate) && continue
            field_K = candidate["spatial_orders"][row]
            field = positive_coefficients(candidate["profiles"][row])
            for (j, k) in enumerate(spatial_modes(field_K)), n in 0:size(field, 1) - 1
                residual[n + 1, output_positions[k]] += rate * field[n + 1, j]
            end
        end
        rounding_error = product.error_L2
        quadratic_error = I"0"

        # The seventh exponential shares the rate and amplitude of B(V₁,V₁).
        if order == 7
            V_K = candidate["spatial_orders"][1]
            V = positive_coefficients(candidate["profiles"][1])
            retained, remainder = split_connection_polynomial(V, V_K, K, size(C, 1) - 1)
            omitted = tail_profile_norms(remainder, V_K)
            retained_norms = tail_profile_norms(retained, K)
            quadratic_error = C_star * omitted[2] *
                ((I"1" + sqrt(I"2")) * retained_norms[3] + omitted[3])
            # B(V₁,V₁) occurs once. Add its coefficients to the seventh equation before taking the norm.
            quadratic = floating_fourier_transport(retained, K, retained, K; symmetric = false)
            if !(quadratic.K == product.K && quadratic.M == product.M)
                error("The seventh profile and B(V₁,V₁) require identical spatial and temporal orders.")
            end
            residual += quadratic.coefficients
            rounding_error += quadratic.error_L2
        end

        polynomial_L2 = rigorous_time_space_norm(residual, product.K, -1)

        # Add the discarded modes and the validated error in the periodic orbit.
        discarded = (I"1" + sqrt(I"2")) * C_star * discarded_H0 * candidate["norms"][3, order]
        inherited = (I"1" + sqrt(I"2")) * C_star * interval(Float64, certificate["uniform_error"]) * candidate["norms"][3, order]
        complete_L2 = polynomial_L2 + rounding_error + discarded + quadratic_error + inherited
        if !all(isguaranteed, (polynomial_L2, rounding_error, discarded, quadratic_error, complete_L2))
            error("The complete residual of tail profile $order has no guaranteed enclosure.")
        end
        push!(results, (; order, polynomial_L2, rounding_error, discarded,
            quadratic_error, inherited, complete_L2))
        GC.gc()
    end

    return results
end


# Bound the quadratic tail terms not included in the leading cancellation.
function connection_tail_nonlinear(data, C_star)

    α = data["alpha"]
    blocks = data["blocks"]
    envelopes = data["envelopes"]
    rates = [data["rates"][first(block), first(block)] for block in blocks]
    terms = [(i, j) for i in eachindex(blocks) for j in i:length(blocks) if (i, j) != (1, 1)]

    # Use both orders of the bilinear estimate for distinct blocks.
    bounds = Interval{Float64}[]

    for (i, j) in terms
        first_product = envelopes[2, i] * envelopes[3, j]
        second_product = envelopes[2, j] * envelopes[3, i]
        if i == j
            constant = C_star * first_product
        else
            symmetric = (I"1" + sqrt(I"2")) * interval(min(sup(first_product), sup(second_product)))
            constant = C_star * interval(min(sup(first_product + second_product), sup(symmetric)))
        end

        # Integrate each product with rate λᵢ+λⱼ and time weight e^{αt}.
        decay = rates[i] + rates[j] + α
        if !(sup(decay) < 0)
            error("The tail integral for blocks $i and $j needs λᵢ+λⱼ+α < 0. Found $decay.")
        end
        push!(bounds, exp(α * interval(Float64, data["join_time"])) * constant / sqrt(-I"2" * decay))
    end
    weighted_L2 = sum(bounds)
    if !(all(isguaranteed, bounds) && isguaranteed(weighted_L2))
        error("The weighted quadratic tail residual has no guaranteed enclosure.")
    end

    return (; terms, bounds, weighted_L2)
end


# Bound the residual added by joining the last polynomial piece to the physical tail.
# The old finite-piece residual is retained and paid separately.
function connection_endpoint_residual(candidate, prefix, periodic, certificate, derivatives)

    K = candidate["K"]
    degree = candidate["degree"]
    join_index = candidate["join_index"]
    original = refined_piece(prefix, join_index - 1)
    left, right = prefix["edges"][join_index - 1:join_index]
    half_width = (right - left) / interval(big(2))
    center = (right + left) / interval(big(2))
    if !(periodic["K"] == K)
        error("The orbit and endpoint correction require the same spatial order. Found $(periodic["K"]) and $K.")
    end
    M = periodic["M"]
    Γ = positive_coefficients(periodic["Gamma"], M)
    prepared = prepare_fourier_chebyshev(M, degree, candidate["frequency"], half_width)
    orbit, remainder = fourier_chebyshev_profile(Γ, center, candidate["theta"][2], prepared)
    enclosed_gamma = reshape(coefficients(orbit), degree + 1, :)
    gamma = interval.(BigFloat, mid.(enclosed_gamma))
    coefficient_error = rigorous_supremum_norm(interval.(Float64, enclosed_gamma - gamma), K, 0)

    # The correction polynomial has trace zero on the left and δ on the right.
    correction = candidate["shape"] * transpose(candidate["delta"])
    gamma += reshape(coefficients(original), degree + 1, :)
    Γ = nothing
    orbit = nothing
    enclosed_gamma = nothing
    original = nothing
    GC.gc()
    # F(w+d)-F(w) = d_t + nu*(-Delta)d + B(gamma+w,d)
    #                + B(d,gamma+w) + B(d,d).
    computed = certified_polynomial_residual(correction, gamma, K, half_width)
    polynomial_L2 = sqrt(interval(Float64, half_width) *
        chebyshev_spatial_integral(computed.residual, computed.K, -1, chebyshev_gram(computed.degree)))

    # Bound the change from the orbit enclosure in L²(H⁻¹).
    C_star = interval(Float64, certificate["bounds"].CB) / interval(Float64, derivatives.Ct)
    orbit_error = interval(Float64, certificate["uniform_error"])
    conversion_error = sqrt(I"2") * interval(Float64, sum(remainder)) + coefficient_error
    inherited_L2 = (I"1" + sqrt(I"2")) * C_star * (conversion_error + orbit_error) * candidate["correction_H1"]
    α = candidate["alpha"]
    weighted_L2 = exp(α * interval(Float64, right)) * (polynomial_L2 + inherited_L2)
    if !all(isguaranteed, (polynomial_L2, inherited_L2, weighted_L2))
        error("The weighted residual of the endpoint correction has no guaranteed enclosure.")
    end

    return (; polynomial_L2, inherited_L2, weighted_L2)
end


############ Fourier evaluation of the periodic factors ############

# Enclose half-period sample values using the stored Fourier symmetries.
function certified_half_period_samples(C, count; derivative = 0, frequency = interval(big(1)))

    if !(derivative in (0, 1))
        error("The half-period evaluation supports derivative orders 0 and 1. Found $derivative.")
    end
    count > 0 || error("The half-period grid requires at least one sample.")
    if !(all(isguaranteed, C) && isguaranteed(frequency))
        error("The sampled Fourier coefficients and frequency must be guaranteed intervals.")
    end
    M = size(C, 1) - 1
    factors = AcbRefMatrix(count, M + 1; prec = 128)
    differentiation = fourier_derivative_factors(M, derivative, interval(BigFloat, frequency))
    differentiation[2:end] .*= I"2"

    # At phase πj/count the nth Fourier mode uses root nj modulo 2count.
    h = interval(BigFloat, π) / interval(big(count))
    roots = fourier_evaluation_row(2count - 1, h)[0:2count - 1]
    if !(all(isguaranteed, roots) && all(isguaranteed, differentiation))
        error("The half-period Fourier evaluation rows have no interval guarantee.")
    end
    for j in 0:count - 1
        factors[j + 1, :] = roots[mod.(j .* (0:M), 2count) .+ 1] .* differentiation
    end
    values = factors * AcbRefMatrix(C; prec = 128)
    result = ArbRefMatrix(size(values)...; prec = 128)

    Arblib.get_real!(result, values)

    return result
end


# Evaluate the squared spatial dual norm of the linear tail residual at one phase.
function linear_tail_point_squared(V, V_t, Γ, K, gamma_K, rate, shape, phase)

    first = AcbRefVector[]
    second = AcbRefVector[]

    # Separate the even and odd spatial modes of the derivatives of V and Γ.
    for (values, order) in ((V, K), (Γ, gamma_K))
        C = reshape(values, 1, :)
        for parity in 0:1, coordinate in 1:2
            push!(first, chebyshev_packed_derivative(C, order, shape, parity, coordinate, true))
            push!(second, chebyshev_packed_derivative(C, order, shape, parity, coordinate, false))
        end
    end
    even = AcbRefVector(prod(shape); prec = 128)
    odd = AcbRefVector(prod(shape); prec = 128)
    value = Acb(0)
    other = Acb(0)

    # Form B(V,Γ)+B(Γ,V) on the grid.
    for contribution in 1:2, coordinate in 1:2
        left_offset = contribution == 1 ? 0 : 4
        right_offset = contribution == 1 ? 4 : 0
        left_even = first[left_offset + coordinate]
        left_odd = first[left_offset + 2 + coordinate]
        right_even = second[right_offset + 3 - coordinate]
        right_odd = second[right_offset + 5 - coordinate]

        for j in eachindex(even)
            Arblib.mul!(value, left_odd[j], right_odd[j])
            Arblib.mul!(value, value, phase[j])
            Arblib.addmul!(value, left_even[j], right_even[j])
            Arblib.mul!(other, left_even[j], right_odd[j])
            Arblib.addmul!(other, left_odd[j], right_even[j])
            if coordinate == 1
                Arblib.add!(even[j], even[j], value)
                Arblib.add!(odd[j], odd[j], other)
            else
                Arblib.sub!(even[j], even[j], value)
                Arblib.sub!(odd[j], odd[j], other)
            end
        end
    end
    inverse_transform!(even, shape)
    inverse_transform!(odd, shape)
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(K)))
    ν = Arb(19) / 500
    total = Arb(0)
    residual = Arb(0)
    square = Arb(0)
    laplacian = real.(spatial_fourier_diagonal(Laplacian(), K + gamma_K))

    # Add Vₜ+(λ+ν|k|²)V before squaring each H⁻¹ coefficient.
    for (j, (kx, ky)) in enumerate(spatial_modes(K + gamma_K))
        parity, index = chebyshev_packed_index(kx, ky, 0, shape)
        Arblib.set!(residual, Arblib.realref(parity == 1 ? even[index] : odd[index]))
        column = get(positions, (kx, ky), 0)
        if column != 0
            Arblib.addmul!(residual, -ν * laplacian[j] + Arb(rate), Arb(V[column]))
            Arblib.add!(residual, residual, Arb(V_t[column]))
        end
        Arblib.sqr!(square, residual)
        Arblib.mul!(square, square, 2)
        Arblib.div!(square, square, -laplacian[j])
        Arblib.add!(total, total, square)
    end
    bound = interval(Float64, total)
    if !(isguaranteed(bound) && sup(bound) >= 0)
        error("The squared H⁻¹ norm must enclose a nonnegative value. Found $bound.")
    end

    return max(I"0", bound)
end


