############ Remainders of the finite Fourier–Chebyshev projections ############

# Split a space-time polynomial into a retained core and the exact discarded coefficients.
function split_connection_polynomial(C, K, retained_K, retained_degree)

    if !(0 <= retained_degree < size(C, 1) && 1 <= retained_K <= K)
        error("The retained degrees must lie within the supplied polynomial.")
    end
    if !(size(C, 2) == length(spatial_modes(K)))
        error("The coefficient columns must correspond to spatial_modes(K).")
    end
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(K)))
    columns = [positions[k] for k in spatial_modes(retained_K)]
    core = C[1:retained_degree + 1, columns]

    # Zero the retained rectangle to obtain the exact complement.
    remainder = copy(C)
    remainder[1:retained_degree + 1, columns] .= zero(eltype(C))

    return core, remainder
end


# Bound the adjoint transport terms omitted from the retained polynomial computation.
function connection_adjoint_remainder(field, remainder, other_remainder, K, retained_K,
                                      a, b, half_width, source_remainder, source_J, C_star)

    # Apply the full adjoint operator to the discarded coefficients.
    degree = size(remainder, 1) - 1
    profile = Sequence(Chebyshev(degree)^size(remainder, 2), vec(remainder))
    derivative = differentiate(profile) / half_width
    derivative_C = reshape(coefficients(derivative), :, size(remainder, 2))
    bound = rigorous_supremum_norm(derivative_C, K, -1)
    bound += source_J * rigorous_supremum_norm(remainder, K, 1)
    bound += abs(a) * rigorous_supremum_norm(remainder, K, -1)
    bound += abs(b) * rigorous_supremum_norm(other_remainder, K, -1)
    # The preceding terms already include the full source acting on the discarded adjoint.
    # The remaining product pairs the discarded source with the retained adjoint.
    bound += (I"1" + sqrt(I"2")) * C_star * source_remainder *
             rigorous_supremum_norm(field, retained_K, 1)
    isguaranteed(bound) || error("The discarded adjoint terms have no guaranteed bound.")

    return bound
end


# Bound omitted terms in b, the forcing produced by the orbit-shift parameter.
function connection_parameter_remainder(gamma_core, gamma_tail, w_tail, K, retained_K, w_H1, C_star)

    # In b = B(γ̇,w)+B(w,γ̇), pair the tail of γ̇ with all of w and its retained part with the tail of w.
    gamma_error = rigorous_supremum_norm(gamma_tail, K, 0)
    w_error = rigorous_supremum_norm(w_tail, K, 0)
    gamma_H1 = rigorous_supremum_norm(gamma_core, retained_K, 1)
    bound = (I"1" + sqrt(I"2")) * C_star *
            (gamma_error * w_H1 + gamma_H1 * w_error)
    isguaranteed(bound) || error("The discarded orbit-shift forcing has no guaranteed bound.")

    return bound
end


############ Fourier–Chebyshev products for the orbit-shift forcing ############

# Index spatial Fourier modes and the even extension of Chebyshev modes in a transform array.
function chebyshev_packed_index(kx, ky, n, shape)

    # k₁ and k₂ have the same parity p, so (k₁,k₂) = 2(a,b) + (p,p).
    parity = mod(kx, 2)
    a = (kx - parity) ÷ 2
    b = (ky - parity) ÷ 2
    index = 1 + mod(a, shape[1]) + shape[1] * (mod(b, shape[2]) + shape[2] * mod(n, shape[3]))

    return parity + 1, index
end


# Prepare a differentiated spatial array with the Chebyshev symmetry extension.
function chebyshev_packed_derivative(C, K, shape, parity, coordinate, inverse_laplacian)

    if !(size(C, 2) == length(spatial_modes(K)) &&
         eltype(C) <: Real && all(isguaranteed, C))
        error("Expected real interval coefficients on spatial_modes(K).")
    end
    values = AcbRefVector(prod(shape); prec = 128)
    temporary = Acb(prec = 128)
    factors = spatial_transport_factors(K, coordinate, inverse_laplacian)

    for (j, (kx, ky)) in enumerate(spatial_modes(K))
        mod(kx, 2) == parity || continue
        factor = factors[j]

        # The negative time index has the same Chebyshev coefficient.
        for n in 0:size(C, 1) - 1, sign_space in (-1, 1), sign_time in (-1, 1)
            n == 0 && sign_time == -1 && continue
            _, index = chebyshev_packed_index(sign_space * kx, sign_space * ky, sign_time * n, shape)
            Arblib.set!(temporary, C[n + 1, j])
            Arblib.mul!(temporary, temporary, sign_space * numerator(factor))

            if inverse_laplacian
                Arblib.div!(temporary, temporary, denominator(factor))
            end

            Arblib.set!(values[index], temporary)
        end
    end

    Arblib.dft_prod!(values, values, reverse(collect(shape)), 3)

    return values
end


# Compute a full transport product with enough space-time modes to avoid aliasing.
function complete_chebyshev_transport(A, K_A, B, K_B)

    degree = size(A, 1) + size(B, 1) - 2
    K = K_A + K_B
    L = nextprod((2, 3, 5), K + 1)
    # The time extension contains both positive and negative degrees.
    Lt = nextprod((2, 3, 5), 2degree + 1)
    shape = (L, L, Lt)
    # Only the two spatial indices shift when odd modes are multiplied.
    phase = product_phase_grid((shape[1], shape[2], 1))
    even = AcbRefVector(prod(shape); prec = 128)
    odd = AcbRefVector(prod(shape); prec = 128)

    # For input modes h and k, B(A,B) has multiplier (h₁k₂−h₂k₁)/|h|².
    for (coordinate_A, coordinate_B, sign) in ((1, 2, 1), (2, 1, -1))
        u_even = chebyshev_packed_derivative(A, K_A, shape, 0, coordinate_A, true)
        u_odd = chebyshev_packed_derivative(A, K_A, shape, 1, coordinate_A, true)
        for parity in 0:1
            v = chebyshev_packed_derivative(B, K_B, shape, parity, coordinate_B, false)
            add_transport_products!(even, odd, u_even, u_odd, v, parity, phase, sign)
            v = nothing
            GC.gc()
        end
        u_even = u_odd = nothing
        GC.gc()
    end

    inverse_transform!(even, shape)
    inverse_transform!(odd, shape)

    return (; even, odd, shape, K, degree)
end


# Add a transport coefficient table into a common Fourier-Chebyshev residual.
function add_chebyshev_product!(C, product)

    if !(size(C) == (product.degree + 1, length(spatial_modes(product.K))))
        error("The product and the output polynomial have different truncations.")
    end

    for (j, (kx, ky)) in enumerate(spatial_modes(product.K)), n in 0:product.degree
        parity, index = chebyshev_packed_index(kx, ky, n, product.shape)
        value = parity == 1 ? product.even[index] : product.odd[index]
        Arblib.add!(C[n + 1, j], C[n + 1, j], Arblib.realref(value))
    end

    return nothing
end


# Polynomial part of b = B(γ̇,w) + B(w,γ̇), the orbit-shift forcing.
function connection_parameter_polynomial(w, gamma_t, K)

    if !(size(w, 2) == size(gamma_t, 2) == length(spatial_modes(K)))
        error("The connection profile and orbit derivative must use the same spatial modes.")
    end
    degree = size(w, 1) + size(gamma_t, 1) - 2
    output_K = 2K
    # Add both orders of the bilinear transport before enclosing the result.
    result = ArbRefMatrix(degree + 1, length(spatial_modes(output_K)); prec = 128)

    for (left, right) in ((gamma_t, w), (w, gamma_t))
        product = complete_chebyshev_transport(left, K, right, K)
        add_chebyshev_product!(result, product)
        product = nothing
        GC.gc()
    end

    C = interval.(Float64, result)
    all(isguaranteed, C) || error("The coefficients of the orbit-shift forcing are not guaranteed.")
    profile = Sequence(Chebyshev(degree)^size(C, 2), vec(C))

    return profile, output_K
end


############ Temporal Fourier series on a physical time interval ############

# Prepare the enclosed conversion from temporal Fourier modes to one Chebyshev interval.
function prepare_fourier_chebyshev(M, degree, frequency, half_width)

    omega = interval(BigFloat, frequency)
    width = interval(BigFloat, half_width)
    if !(isguaranteed(omega) && isguaranteed(width) &&
         inf(width) > 0)
        error("Fourier conversion requires a guaranteed frequency and a positive interval half-width.")
    end
    table = ArbRefMatrix(degree + 1, M + 1; prec = 128)
    tail = zeros(Interval{BigFloat}, M + 1)
    denominator = interval(BigFloat, factorial(big(degree + 1)))

    for n in 0:M
        argument = interval(BigFloat, n) * omega * width

        # In the basis 1, 2T₁, 2T₂, …, the kth coefficient of exp(i nΩ width*s) is iᵏ Jₖ(nΩ width).
        for k in 0:degree
            Arblib.hypgeom_bessel_j!(table[k + 1, n + 1], Arb(k), Arb(argument))
        end

        majorant = abs(argument) / I"2"
        # For k ≥ degree+1 the majorants (|argument|/2)^k/k! decrease with ratio at most ratio.
        ratio = majorant / interval(BigFloat, degree + 2)
        if !(sup(ratio) < 1)
            error("The Bessel tail ratio for mode $n must be below one. Increase the Chebyshev degree.")
        end
        # First omitted majorant, (|argument|/2)^(degree+1)/(degree+1)!.
        term = pown(majorant, degree + 1) / denominator

        # The factor four includes the conjugate Fourier mode and the
        # factor two in the Chebyshev expansion for positive degrees.
        tail[n + 1] = I"4" * term / (I"1" - ratio)
    end

    all(isguaranteed, tail) || error("The Bessel tail has no guaranteed enclosure.")

    return (; table, tail, frequency = omega, half_width = width, degree, M)
end


# Convert a Fourier profile on a physical time cell and bound the omitted conversion tail.
function fourier_chebyshev_profile(C, center, shift, prepared; derivative = 0)

    if !(size(C, 1) == prepared.M + 1 && derivative >= 0 &&
         all(isguaranteed, C))
        error("The Fourier coefficients must be guaranteed and match the prepared order and derivative.")
    end
    source = AcbRefMatrix(C; prec = 128)
    factors = AcbRefMatrix(prepared.degree + 1, prepared.M + 1; prec = 128)
    modes = copy(prepared.tail)
    time = interval(BigFloat, center) + interval(BigFloat, shift)
    evaluation = fourier_evaluation_factors(prepared.M, prepared.frequency * time, 0)
    differentiation = fourier_derivative_factors(prepared.M, derivative, prepared.frequency)
    if !(all(isguaranteed, evaluation) && all(isguaranteed, differentiation))
        error("The translated Fourier basis and derivative must have guaranteed enclosures.")
    end

    # Translation and time differentiation act on each Fourier mode.
    for n in 0:prepared.M
        # The evaluation row includes both signs of every positive Fourier mode.
        phase = Acb(evaluation[n + 1, 1]) * Acb(differentiation[n + 1])
        modes[n + 1] *= abs(differentiation[n + 1])

        for k in 0:prepared.degree
            Arblib.mul!(factors[k + 1, n + 1], phase, prepared.table[k + 1, n + 1])
            Arblib.mul_onei!(phase, phase)
        end
    end

    product = factors * source
    values = interval.(BigFloat, Arblib.realref.(product))

    # Sum the omitted Chebyshev tails over Fourier modes n, separately for each spatial mode.
    remainder = coefficients(LinearOperator(transpose(abs.(C))) * Sequence(modes))
    if !(all(isguaranteed, values) && all(isguaranteed, remainder))
        error("The Chebyshev coefficients or their tail lost their interval guarantee.")
    end
    profile = Sequence(Chebyshev(prepared.degree)^size(C, 2), vec(values))

    return profile, remainder
end


############ The adjoint residual in the spatial Fourier modes ############

# Apply a spatial Fourier multiplier to each time coefficient and transform the resulting parity block.
function floating_chebyshev_derivative(C, K, shape, matrices, parity, coordinate, inverse_laplacian)

    if !(eltype(C) == Interval{Float64} &&
         size(C, 2) == length(spatial_modes(K)) && all(isguaranteed, C))
        error("The midpoint DFT requires guaranteed Float64 interval coefficients on spatial_modes(K).")
    end
    values = zeros(ComplexF64, shape)
    errors = zeros(Float64, shape)
    factors = spatial_transport_factors(K, coordinate, inverse_laplacian)

    for (j, (kx, ky)) in enumerate(spatial_modes(K))
        mod(kx, 2) == parity || continue
        multiplier = interval(factors[j])

        for n in 0:size(C, 1) - 1, sign_space in (-1, 1), sign_time in (-1, 1)
            n == 0 && sign_time == -1 && continue
            _, index = chebyshev_packed_index(sign_space * kx, sign_space * ky, sign_time * n, shape)
            value = interval(sign_space) * multiplier * C[n + 1, j]
            # Keep the midpoint and its error for the tensor DFT.
            values[index], errors[index] = midradius(value)
        end
    end

    data = (; value = values, error = frobenius_bound(errors))

    return floating_dft(data, matrices)
end


# Prepare the Float64 tensor-DFT matrices shared by the adjoint residuals on a piece.
function prepare_connection_adjoint_dft(C, K, observation_K, observation_degree)

    degree = size(C, 1) - 1
    L = K + observation_K + 1
    Lt = 2 * (degree + observation_degree) + 1
    shape = (L, L, Lt)
    matrix = floating_dft_matrix(L)
    matrices = [matrix, matrix, Lt == L ? matrix : floating_dft_matrix(Lt)]
    # Reuse the source derivatives for every adjoint on this piece.
    transforms = NamedTuple[]

    for parity in 0:1
        for (coordinate, inverse_laplacian) in ((1, true), (2, true), (1, false), (2, false))
            values = floating_chebyshev_derivative(C, K, shape, matrices, parity, coordinate, inverse_laplacian)
            push!(transforms, values)
        end
    end

    # Adding two odd spatial indices shifts each packed coordinate by one; roots[a]*roots[b] gives this shift.
    phase = floating_fourier_phase((L, L, 1))
    phase = (; value = repeat(phase.value, 1, 1, Lt),
               error = interval(sup(sqrt(interval(Lt)) * phase.error)))

    return (; transforms, phase, matrices, shape, K, degree, observation_K, observation_degree)
end


# Compute the adjoint transport products using midpoint DFTs and propagated errors.
function floating_adjoint_products(derivatives, gamma, phase)

    ax, ay, bx, by, cx, cy, dx, dy = gamma
    ex, ey, fx, fy = derivatives
    # (a,c) are the even/odd derivatives of (−Δ)⁻¹z; (b,d) are those of z. (e,f) come from ηⱼ.
    even = floating_cross_product(ax, ay, ex, ey)
    shifted = floating_pointwise_product(phase, floating_cross_product(cx, cy, fx, fy))
    even = floating_complex_sum(even, shifted)
    odd = floating_complex_sum(floating_cross_product(ax, ay, fx, fy),
                               floating_cross_product(cx, cy, ex, ey))
    # In the second transport term (−Δ)⁻¹ acts on the output mode after convolution.
    even_unweighted = floating_cross_product(bx, by, ex, ey)
    shifted = floating_pointwise_product(phase, floating_cross_product(dx, dy, fx, fy))
    even_unweighted = floating_complex_sum(even_unweighted, shifted)
    odd_unweighted = floating_complex_sum(floating_cross_product(bx, by, fx, fy),
                                          floating_cross_product(dx, dy, ex, ey))


    return [even, odd, even_unweighted, odd_unweighted]
end


# Form the retained adjoint residual polynomial before taking its norm.
function connection_adjoint_dft_residual(field, other, a, b, K, half_width, prepared)

    degree = size(field, 1) - 1
    if !(K == prepared.observation_K && degree == prepared.observation_degree &&
         size(other) == size(field) && inf(half_width) > 0)
        error("The two adjoint profiles must match the DFT cutoffs and the time cell must have positive width.")
    end
    if !(eltype(field) == eltype(other) == Interval{Float64} &&
         a isa Interval{Float64} && b isa Interval{Float64} && half_width isa Interval{Float64})
        error("The adjoint DFT requires Float64 interval profiles, rates and half-width.")
    end
    transforms = NamedTuple[]

    # Transform the two derivatives of the adjoint in each spatial parity.
    for parity in 0:1, coordinate in 1:2
        values = floating_chebyshev_derivative(field, K, prepared.shape, prepared.matrices,
                                               parity, coordinate, false)
        push!(transforms, values)
    end

    transforms = floating_adjoint_products(transforms, prepared.transforms, prepared.phase)

    for j in eachindex(transforms)
        transforms[j] = floating_dft(transforms[j], prepared.matrices; inverse = true)
    end

    profile = Sequence(Chebyshev(degree)^size(field, 2), vec(field))
    differentiated = differentiate(profile) / half_width
    derivative = reshape(coefficients(differentiated), :, size(field, 2))
    # The transform is unitary: a convolution coefficient needs the factor √(number of grid points).
    output_K = prepared.K + K
    output_degree = prepared.degree + degree
    R = zeros(Interval{Float64}, output_degree + 1, length(spatial_modes(output_K)))
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(K)))
    scale = sqrt(interval(prod(prepared.shape)))
    ν = I"19" / I"500"
    laplacian = real.(spatial_fourier_diagonal(Laplacian(), output_K))

    for (j, (kx, ky)) in enumerate(spatial_modes(output_K))
        kk = interval(-laplacian[j])
        column = get(positions, (kx, ky), 0)

        for n in 0:output_degree
            parity, index = chebyshev_packed_index(kx, ky, n, prepared.shape)
            value = interval(real(transforms[parity].value[index]))
            value -= interval(real(transforms[parity + 2].value[index])) / kk
            value *= scale

            if column != 0 && n <= degree
                # Add ∂ₜηⱼ − (ν|k|² + a)ηⱼ and the contribution bη of the companion row.
                value += (-ν * kk - a) * field[n + 1, column]
                value += b * other[n + 1, column]

                if n < size(derivative, 1)
                    value += derivative[n + 1, column]
                end
            end

            R[n + 1, j] = value
        end
    end

    # The two parity blocks are disjoint. For every retained spatial mode,
    # kx^2 + ky^2 >= 2. Restricting to the stored coefficients decreases l2.
    δ = hypot(transforms[1].error, transforms[2].error)
    δ += hypot(transforms[3].error, transforms[4].error) / I"2"
    δ *= scale
    if !(all(isguaranteed, R) && isguaranteed(δ))
        error("The adjoint residual or its DFT error lost its interval guarantee.")
    end
    residual = Sequence(Chebyshev(output_degree)^size(R, 2), vec(R))

    return residual, output_K, interval(sup(δ))
end
