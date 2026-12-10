# Certify a refined polynomial residual and its pairings with the fixed adjoint rows.
# Keep the small polynomial residual separate from the inherited orbit error.
function connection_residual_piece(candidate, adjoints, periodic, certificate, derivatives, piece;
    rates, degree = 64, conversions = Dict())

    K = periodic["K"]
    M = periodic["M"]
    frequency = certificate["frequency_enclosure"]
    Γ = positive_coefficients(periodic["Gamma"], M)
    left, right = candidate["edges"][piece:piece + 1]
    shift = candidate["theta"][2]
    if !(candidate["K"] <= K && candidate["degree"] <= degree)
        error("Use at least the spatial and time orders of the saved connection polynomial.")
    end
    profile = refined_piece(candidate, piece)
    profile = extend_connection_polynomial(profile, candidate["K"], K, degree)
    w = reshape(coefficients(profile), degree + 1, :)
    half_width = (right - left) / interval(big(2))
    center = (right + left) / interval(big(2))

    # The conversion depends on both truncation orders, Ω and the physical half-width.
    if !(isguaranteed(frequency) && isguaranteed(half_width))
        error("The Fourier-to-Chebyshev conversion needs guaranteed frequency and width enclosures.")
    end
    key = (M, degree, bounds(frequency), bounds(half_width))
    prepared = get!(conversions, key) do
        prepare_fourier_chebyshev(M, degree, frequency, half_width)
    end
    orbit, remainder = fourier_chebyshev_profile(Γ, center, shift, prepared)

    # Use the orbit midpoint in the residual and bound the discarded interval width.
    enclosed_gamma = reshape(coefficients(orbit), degree + 1, :)
    gamma = interval.(BigFloat, mid.(enclosed_gamma))
    coefficient_error = rigorous_supremum_norm(interval.(Float64, enclosed_gamma - gamma), K, 0)
    transport_remainder = sum(remainder)
    orbit = nothing
    enclosed_gamma = nothing
    GC.gc()
    computed = certified_polynomial_residual(w, gamma, K, half_width)
    residual = computed.residual
    R = reshape(coefficients(residual), computed.degree + 1, :)
    half = interval(Float64, half_width)

    # Integrate the polynomial in H⁻¹ and the orbit error against ‖w‖₁.
    polynomial_L2 = sqrt(half * chebyshev_spatial_integral(residual, computed.K, -1, chebyshev_gram(computed.degree)))
    profile = Sequence(Chebyshev(degree)^size(w, 2), vec(interval.(Float64, w)))
    w_L2_H1 = sqrt(half * chebyshev_spatial_integral(profile, K, 1, chebyshev_gram(degree)))
    C_B = interval(Float64, certificate["bounds"].CB)
    C_star = C_B / interval(Float64, derivatives.Ct)
    conversion_operator = (I"1" + sqrt(I"2")) * C_star *
        (sqrt(I"2") * interval(Float64, transport_remainder) + coefficient_error)
    orbit_operator = (I"1" + sqrt(I"2")) * C_star * interval(Float64, certificate["uniform_error"])
    error_L2 = (conversion_operator + orbit_operator) * w_L2_H1
    pairings = Sequence[]
    if !(piece < length(adjoints["edges"])) ||
       !isequal_interval(adjoints["edges"][piece], left) ||
       !isequal_interval(adjoints["edges"][piece + 1], right)
        error("The adjoints must cover the same interval as the residual on piece $piece.")
    end
    field = connection_candidate_piece(adjoints, piece; bound_type = Float64)
    fields = reshape(coefficients(field), adjoints["degree"] + 1,
        length(spatial_modes(adjoints["K"])), adjoints["number_fields"])

    # Compute the signed adjoint pairings from the residual coefficients.
    for j in 1:adjoints["number_fields"]
        push!(pairings, chebyshev_spatial_pairing(fields[:, :, j], adjoints["K"], R, computed.K))
    end

    integrals = [integrate_exponential_chebyshev(pairings[j], -rates[j, j], center, half_width) for j in 1:2]
    if !(all(isguaranteed, integrals) && isguaranteed(polynomial_L2))
        error("The residual norm or its signed adjoint integrals lack guaranteed enclosures on piece $piece.")
    end
    # These pairings use the enclosed polynomial residual alone. The inherited orbit error
    # enters Y separately through error_L2, so it contributes zero here.
    pairing = Dict("pairings" => pairings, "error_L2" => zeros(Interval{Float64}, length(pairings)),
        "rates" => rates, "left" => left, "right" => right, "complete_integrals" => integrals)

    return (; polynomial_L2, error_L2, right, pairing)
end


# Read a refined connection piece with its fixed common endpoint values.
function refined_piece(file, piece)

    high = file["interior/$(piece)"]
    low = file["interior_low/$(piece)"]

    # Combine the two stored parts before imposing the endpoint values.
    space(high) == space(low) || error("The two parts of connection piece $piece must use the same modes.")
    interior = interval(BigFloat, high) + interval(BigFloat, low)
    left = interval.(BigFloat, file["nodes/$(piece)"])
    right = interval.(BigFloat, file["nodes/$(piece + 1)"])

    return connection_chebyshev_piece(interior, left, right)
end


############ Residual at the Chebyshev nodes and its coefficients ############

# Compute the full Fourier-Chebyshev residual of a refined piece.
# The sampling degree includes the generated quadratic modes.
function certified_polynomial_residual(w, gamma, K, half_width)

    BLAS.set_num_threads(1)
    IntervalArithmetic.configure(nthreads = 1)
    if !(all(isguaranteed, w) && all(isguaranteed, gamma)) ||
       !(size(w, 2) == size(gamma, 2) == length(spatial_modes(K)))
        error("The Fourier tables for w and γ must have guaranteed coefficients on the same spatial grid.")
    end
    if !(inf(half_width) > 0)
        error("The physical half-width must be positive. Found $half_width.")
    end
    degree = max(size(w, 1), size(gamma, 1)) - 1
    degree >= 1 || error("The Chebyshev residual requires at least two sampling nodes.")

    # For degree d and spatial order K the product has degree ≤2d and order ≤2K.
    # Dividing the Chebyshev derivative by half_width gives the physical time derivative.
    sample_degree = 2degree
    derivative = differentiate(Sequence(Chebyshev(size(w, 1) - 1)^size(w, 2), vec(w))) / half_width
    D = reshape(coefficients(derivative), :, size(w, 2))

    # Evaluate w, wₜ and γ at the same Chebyshev nodes.
    w_values = certified_sampling_matrix(size(w, 1) - 1, sample_degree) * ArbRefMatrix(w; prec = 128)
    derivative_values = certified_sampling_matrix(size(D, 1) - 1, sample_degree) * ArbRefMatrix(D; prec = 128)
    gamma_values = certified_sampling_matrix(size(gamma, 1) - 1, sample_degree) * ArbRefMatrix(gamma; prec = 128)
    output_K = 2K
    grid = nextprod((2, 3, 5), output_K + 1)
    shape = (grid, grid, 1)
    # Only the two spatial indices shift when odd modes are multiplied.
    phase = product_phase_grid(shape)
    values = Matrix{Interval{Float64}}(undef, sample_degree + 1, length(spatial_modes(output_K)))

    # Keep the cancellation at each node in 128-bit arithmetic.
    for j in 1:sample_degree + 1
        a = interval.(BigFloat, view(w_values, j, :))
        b = interval.(BigFloat, view(derivative_values, j, :))
        c = interval.(BigFloat, view(gamma_values, j, :))
        values[j, :] = refinement_point_residual(a, b, c, K, output_K, shape, phase)
    end

    # The nodes run from 1 to −1. Interpolate each real spatial component on this Lobatto grid.
    S = Chebyshev(sample_degree)
    C = similar(values)
    for k in axes(C, 2)
        C[:, k] = real.(coefficients(to_coef(view(values, :, k), S)))
    end
    all(isguaranteed, C) || error("The Chebyshev interpolation lost its interval guarantee.")
    # The coefficient intervals include the transform error. Enclose their total radius about mid(C).
    transform_error = frobenius_bound(IntervalArithmetic.radius.(C))
    residual = Sequence(S^size(C, 2), vec(C))

    return (; residual, K = output_K, degree = sample_degree, transform_error)
end


# Enclose the sampling matrix used to recover the Chebyshev residual coefficients.
function certified_sampling_matrix(degree, sample_degree)

    sample_degree > 0 || error("The Lobatto grid requires a positive degree.")
    S = Chebyshev(degree)
    matrix = ArbRefMatrix(sample_degree + 1, dimension(S); prec = 128)

    # Evaluate the basis 1, 2T₁, … at each node; reuse these rows for all spatial modes.
    for j in 0:sample_degree
        node = cospi(interval(BigFloat, j // sample_degree))
        evaluation = project(Evaluation(node), S, ScalarSpace(), Interval{BigFloat})
        all(isguaranteed, coefficients(evaluation)) || error("The Chebyshev evaluation row has no interval guarantee.")
        matrix[j + 1, :] = vec(coefficients(evaluation))
    end

    return matrix
end


# Evaluate the complete polynomial residual at a sample point in extended precision.
function refinement_point_residual(w, w_t, gamma, K, output_K, shape, phase)

    first = AcbRefVector[]
    second = AcbRefVector[]

    # first stores the multipliers kᵢ/|k|² and second stores kᵢ, for w and γ.
    for values in (w, gamma)
        C = reshape(values, 1, :)

        for parity in 0:1, coordinate in 1:2
            push!(first, chebyshev_packed_derivative(C, K, shape, parity, coordinate, true))
            push!(second, chebyshev_packed_derivative(C, K, shape, parity, coordinate, false))
        end
    end

    even = AcbRefVector(prod(shape); prec = 128)
    odd = AcbRefVector(prod(shape); prec = 128)
    value = Acb(0)
    right_even = Acb(0)
    right_odd = Acb(0)
    temporary = Acb(0)

    # Compute B(w,w+γ) and B(γ,w), preserving the two spatial parities.
    for contribution in 1:2, coordinate in 1:2
        offset = contribution == 1 ? 0 : 4
        left_even = first[offset + coordinate]
        left_odd = first[offset + 2 + coordinate]
        right_coordinate = 3 - coordinate

        for j in eachindex(even)
            Arblib.set!(right_even, second[right_coordinate][j])
            Arblib.set!(right_odd, second[2 + right_coordinate][j])

            if contribution == 1
                Arblib.add!(right_even, right_even, second[4 + right_coordinate][j])
                Arblib.add!(right_odd, right_odd, second[6 + right_coordinate][j])
            end

            # Adding two odd indices produces a shift of one on each packed spatial axis.
            Arblib.mul!(value, left_odd[j], right_odd)
            Arblib.mul!(value, value, phase[j])
            Arblib.addmul!(value, left_even[j], right_even)
            Arblib.mul!(temporary, left_even[j], right_odd)
            Arblib.addmul!(temporary, left_odd[j], right_even)

            if coordinate == 1
                Arblib.add!(even[j], even[j], value)
                Arblib.add!(odd[j], odd[j], temporary)
            else
                Arblib.sub!(even[j], even[j], value)
                Arblib.sub!(odd[j], odd[j], temporary)
            end
        end
    end

    # Return to Fourier coefficients to add wₜ and the viscous term.
    inverse_transform!(even, shape)
    inverse_transform!(odd, shape)
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(K)))
    result = zeros(Interval{Float64}, length(spatial_modes(output_K)))
    ν = Arb(19) / 500
    linear = Arb(0)
    laplacian = real.(spatial_fourier_diagonal(Laplacian(), K))

    for (j, (kx, ky)) in enumerate(spatial_modes(output_K))
        parity, index = chebyshev_packed_index(kx, ky, 0, shape)
        Arblib.set!(linear, Arblib.realref(parity == 1 ? even[index] : odd[index]))
        column = get(positions, (kx, ky), 0)

        if column != 0
            Arblib.addmul!(linear, -ν * laplacian[column], Arb(w[column]))
            Arblib.add!(linear, linear, Arb(w_t[column]))
        end
        result[j] = interval(Float64, linear)
    end

    return result
end


