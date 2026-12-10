# rⱼ = ∂ₜηⱼ − J(z̄)⁎ηⱼ − λ̄ⱼηⱼ on one piece, with conjugate rows stored as real pairs.
# The polynomial part uses z̄_c. The error in z̄_c enters through the Jacobian.
function connection_adjoint_piece(candidate, adjoints, orbit, certificate, derivatives, piece_index;
    rates, core_K = 64, core_degree = 32, α = I"3/2000")

    K = adjoints["K"]
    degree = adjoints["degree"]
    if !isequal_interval(adjoints["edges"][piece_index], orbit.left) ||
       !isequal_interval(adjoints["edges"][piece_index + 1], orbit.right)
        error("The orbit and adjoint grids differ on piece $piece_index.")
    end
    η = connection_candidate_piece(adjoints, piece_index; bound_type = Float64)
    # fields[n+1,k,j] is the nth Chebyshev coefficient of spatial column k of ηⱼ.
    fields = reshape(coefficients(η), degree + 1, length(spatial_modes(K)), adjoints["number_fields"])

    # Rows 1 and 2 correspond to the unstable and neutral exponents.
    rates = interval.(Float64, rates)
    count = size(fields, 3)
    complete_uniform = zeros(Interval{Float64}, count)
    weighted_residual_squared = zeros(Interval{Float64}, 2)
    nonstable = findall(j -> inf(rates[j, j]) >= 0, 1:count)
    if !(nonstable == [1, 2])
        error("Expected the unstable and neutral rows [1,2]. Found $nonstable.")
    end
    # Split γ+w and η into the coefficients used in the product and their tails.
    if !(candidate["K"] == orbit.K) ||
       !isequal_interval(candidate["edges"][piece_index], orbit.left) ||
       !isequal_interval(candidate["edges"][piece_index + 1], orbit.right)
        error("The connection and periodic orbit must have the same spatial order and time interval on piece $piece_index.")
    end
    w = connection_candidate_piece(candidate, piece_index; bound_type = Float64)
    gamma = interval(Float64, orbit.profile)
    C = reshape(coefficients(gamma + w), orbit.degree + 1, :)
    source_K = min(core_K, orbit.K)
    field_K = min(core_K, K)
    source_order = min(core_degree, orbit.degree)
    field_order = min(core_degree, degree)
    source_core, source_tail = split_connection_polynomial(C, orbit.K, source_K, source_order)
    source_remainder = rigorous_supremum_norm(source_tail, orbit.K, 0)

    # Sum the Chebyshev coefficients to bound the transport operator on the whole piece.
    source_envelope = coefficient_envelope(C)
    source_J = I"19" / I"500" + sum(source_envelope)
    prepared = prepare_connection_adjoint_dft(source_core, source_K, field_K, field_order)

    # Errors from replacing γ by its Chebyshev polynomial and by the validated orbit.
    C_B = interval(Float64, certificate["bounds"].CB)
    C_star = C_B / interval(Float64, derivatives.Ct)
    conversion_H0 = sqrt(I"2") * interval(Float64, orbit.transport_remainder)
    conversion_operator = (I"1" + sqrt(I"2")) * C_star * conversion_H0
    orbit_operator = (I"1" + sqrt(I"2")) * C_B * interval(Float64, certificate["bounds"].radius)
    half_width = interval(Float64, orbit.half_width)
    time_interval = interval(Float64, inf(orbit.left), sup(orbit.right))
    gram_field = chebyshev_gram(degree)
    gram_residual = chebyshev_gram(source_order + field_order)

    # Norms of the basis (1, 2T₁, …, 2Tₙ) for the Fourier–Chebyshev roundoff.
    uniform_factor = sqrt(I"1" + I"4" * interval(source_order + field_order))
    # The largest absolute Gram row sum converts an ℓ² coefficient error into an L² time error.
    L2_factor = sqrt(half_width * interval(sup(opnorm(gram_residual, Inf))))

    for j in 1:count
        field = fields[:, :, j]
        other = field
        b = I"0"

        # A conjugate pair contributes one off-diagonal term to this real equation.
        for k in 1:count
            if k != j && !iszero(rates[j, k])
                if !iszero(b)
                    error("The real Floquet block containing row $j has more than one coupled row.")
                end
                b = -rates[j, k]
                other = fields[:, :, k]
            end
        end

        # Compute the polynomial part of the defect on the retained modes.
        field_core, field_tail = split_connection_polynomial(field, K, field_K, field_order)
        other_core, other_tail = split_connection_polynomial(other, K, field_K, field_order)
        residual, residual_K, dft_error = connection_adjoint_dft_residual(field_core, other_core,
            rates[j, j], b, field_K, half_width, prepared)
        R = reshape(coefficients(residual), source_order + field_order + 1, :)

        # Add the discarded modes and the DFT error in H⁻¹.
        H1 = rigorous_supremum_norm(field, K, 1)
        truncation = connection_adjoint_remainder(field_core, field_tail, other_tail, K, field_K,
            rates[j, j], b, half_width, source_remainder, source_J, C_star)
        polynomial = rigorous_supremum_norm(R, residual_K, -1) + truncation + uniform_factor * dft_error
        complete_uniform[j] = polynomial + (conversion_operator + orbit_operator) * H1
        if !isguaranteed(complete_uniform[j])
            error("The uniform defect of adjoint $j on piece $piece_index has no guaranteed enclosure.")
        end

        # M⁻¹ uses only the unstable and neutral rows. Cauchy–Schwarz against e^{αt}w
        # leaves the squared weight e^(−2(α+λⱼ)t) on their defects.
        if j in nonstable
            profile = Sequence(Chebyshev(degree)^size(field, 2), vec(field))
            H1_L2 = sqrt(half_width * chebyshev_spatial_integral(profile, K, 1, gram_field))
            polynomial_L2 = sqrt(half_width * chebyshev_spatial_integral(residual, residual_K, -1, gram_residual))
            polynomial_L2 += sqrt(I"2" * half_width) * truncation + L2_factor * dft_error
            complete_L2 = polynomial_L2 + (conversion_operator + orbit_operator) * H1_L2
            weight = exp(-I"2" * (α + rates[j, j]) * time_interval)
            weighted_residual_squared[j] = weight * abs2(complete_L2)
            if !isguaranteed(weighted_residual_squared[j])
                error("The weighted defect of adjoint $j on piece $piece_index has no guaranteed enclosure.")
            end
        end

        GC.gc()
    end

    return (; complete_uniform, weighted_residual_squared)
end


# Assemble the finite and tail adjoint defects in the norms needed by the Green estimates.
function connection_adjoint_bounds(pieces, tail, rates)

    uniform = stack(piece -> piece.complete_uniform, pieces; dims = 1)
    # The finite cells and tail are disjoint. These are squared norms until M⁻¹ is applied.
    weighted = sum(piece.weighted_residual_squared for piece in pieces)
    residual_integrals = weighted + tail.weighted_residual_squared

    # Take the maximum over the pieces and the periodic tail for each observation.
    finite = [interval(maximum(sup, uniform[:, j])) for j in axes(uniform, 2)]
    finite = conjugate_pair_norms(finite, rates)
    residual_uniform = interval.(max.(sup.(finite), sup.(tail.bounds.residual)))
    if !(all(isguaranteed, residual_integrals) && all(isguaranteed, residual_uniform))
        error("The integrated or uniform adjoint defect has no guaranteed enclosure.")
    end

    return Dict("uniform" => uniform, "residual_integrals" => residual_integrals,
        "residual_uniform" => residual_uniform)
end
