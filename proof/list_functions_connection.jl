# On each time piece, t = center + half_width*s with -1 ≤ s ≤ 1.
# Chebyshev coefficients represent c₀ + 2Σ_{n≥1} cₙ Tₙ(s).
# Thus the coefficients of positive degree are half those in equation (4.5).
# Spatial components use spatial_modes(K); half-line norms carry the weight exp(α*t).

const chebyshev_gram_matrices = Dict{Int, Matrix{Interval{Float64}}}()

############ Adjoint profiles on the infinite tail ############

# Combine the two real rows belonging to each complex Floquet pair.
function conjugate_pair_norms(values, rates)

    size(rates, 1) == length(values) || error("Each Floquet row needs a norm.")
    result = copy(values)

    # At fixed t, ‖(u ± iv)/√2‖² = (‖u‖² + ‖v‖²)/2. Use the uniform bounds for the two real rows.
    for block in tail_blocks(rates)
        if length(block) == 2
            j, k = block
            result[block] .= sqrt((abs2(values[j]) + abs2(values[k])) / I"2")
        end
    end

    return result
end


# Bound the corrected periodic adjoint tail, including its defects and profile norms.
function corrected_tail_bounds(periodic_H1, periodic_defects, correction,
                               amplitudes, common_scale, w_H0, C_star)

    count = length(periodic_H1)
    if !(length(periodic_defects) == length(amplitudes) == count &&
         size(correction) == (count, count))
        error("The correction matrix, periodic defects and amplitudes must use the same adjoint rows.")
    end
    if !(all(x -> inf(x) > 0, amplitudes) && inf(common_scale) > 0)
        error("All amplitudes and their common scale must be strictly positive.")
    end

    # For t ≥ t_* the exponentials multiplying the mixing coefficients have modulus ≤ 1.
    # Column j gives the coefficients of the stored adjoint in row j.
    comparison = abs.(correction) + interval(I)
    scales = common_scale * amplitudes
    mixing = LinearOperator(transpose(comparison))
    H1 = scales .* coefficients(mixing * Sequence(periodic_H1))
    periodic_part = scales .* coefficients(mixing * Sequence(periodic_defects))
    # Charge the difference between the connection and the periodic orbit in the defect.
    candidate_part = (I"1" + sqrt(I"2")) * C_star * w_H0 * H1
    residual = periodic_part + candidate_part
    if !(all(isguaranteed, H1) && all(isguaranteed, residual))
        error("The corrected adjoint norms or defects have no guaranteed enclosure.")
    end

    return (; H1, residual, periodic_part, candidate_part)
end


# Compute ∫_start^∞ exp(-2*(rate + α)*t) dt for a nonstable matching row.
function weighted_halfline_integral(rate, α, start)

    β = rate + α
    if !(inf(β) > 0 && inf(start) >= 0)
        error("The half-line integral requires rate + α > 0 and a nonnegative initial time.")
    end
    result = exp(-I"2" * β * start) / (I"2" * β)
    isguaranteed(result) || error("The weighted half-line integral lost its interval guarantee.")

    return result
end


# Bound all observation rows on the adjoint tail in complex coordinates.
function tail_observation_envelope(inverse, amplitudes, common_scale, reference_weight)

    count = length(amplitudes)
    if !(size(inverse) == (count, count))
        error("The inverse observation matrix must have one row and column per amplitude.")
    end
    if !(all(a -> inf(a) > 0, amplitudes) &&
         inf(common_scale) > 0 && inf(reference_weight) > 0)
        error("The profile amplitudes, common scale and reference weight must be strictly positive.")
    end
    # Undo each amplitude before taking the row sums in the Green bounds. The transpose acts on pairings.
    envelope = sqrt(reference_weight) / common_scale * transpose(abs.(inverse) ./ amplitudes)
    all(isguaranteed, envelope) || error("The tail observation weights lost their interval guarantee.")

    return Matrix(envelope)
end


############ Estimates for the departure chart ############

# Uniform Taylor-tail weight for the requested chart derivative and coordinate range.
function chart_derivative_tail_weight(N, ρ, derivative)

    if !(N >= 2 && inf(ρ) >= 0 && sup(ρ) < 1 &&
         derivative in (1, 2))
        error("The chart estimate requires N ≥ 2, 0 ≤ ρ < 1 and derivative order 1 or 2.")
    end
    denominator = I"1" - ρ

    # Differentiate ρ^(N+1)/(1−ρ) once or twice to sum the weights for k > N.
    if derivative == 1
        result = interval(N + 1) * pown(ρ, N) / denominator
        result += pown(ρ, N + 1) / denominator^2
    else
        result = interval(N * (N + 1)) * pown(ρ, N - 1) / denominator
        result += interval(2 * (N + 1)) * pown(ρ, N) / denominator^2
        result += I"2" * pown(ρ, N + 1) / denominator^3
    end

    isguaranteed(result) || error("The differentiated Taylor tail has no guaranteed bound.")

    return result
end


# Assemble the second-derivative constant C_F for the connection map on the chosen ball.
# Lemma 4.9 uses the maximum of the four nonzero blocks of D²F.
function connection_nonlinear_bound(chart, θ, radius, derivatives, periodic, w_H1)

    ρ = abs(θ) + radius
    if !(inf(radius) > 0 && sup(ρ) < 1)
        error("The departure ball must have positive radius and lie in |θ₁| < 1.")
    end
    # Bound ∂₁²P on |θ₁| ≤ ρ. The coefficient norms already contain μᵏ.
    norms = Sequence(Taylor(chart.N), [zero(ρ); chart.prefix.coefficient_norms[1:chart.N]])
    curvature = differentiate(norms, 2)(ρ)
    curvature += chart_derivative_tail_weight(chart.N, ρ, 2) * chart.radius
    curvature = derivatives.Ct * curvature  # Trace at t = 0 in H⁰.

    # In order: D²_ww F, D²_{wθ₂} F, D²_{θ₂θ₂} F, and the curvature of the departure chart.
    C_star = periodic.CB / derivatives.Ct
    mixed = (I"1" + sqrt(I"2")) * C_star
    candidates = [I"2" * C_star, mixed * derivatives.gamma1,
                  derivatives.gamma2 * (I"1" + mixed * (w_H1 + radius)), curvature]
    if !all(x -> isguaranteed(x) && iscommon(x), candidates)
        error("Each of the four blocks of D²F needs a finite guaranteed bound.")
    end

    return interval(maximum(sup, candidates)), curvature
end


############ The two parameter rows of the inverse ############

# Enclose the inverse and determinant of the two-parameter matching matrix.
function connection_matching_inverse(matrix)

    if !(size(matrix) == (2, 2) && all(x -> isguaranteed(x) && iscommon(x), matrix))
        error("The two matching equations require a guaranteed 2 × 2 interval matrix.")
    end
    determinant = matrix[1, 1] * matrix[2, 2] - matrix[1, 2] * matrix[2, 1]
    if !(inf(determinant) > 0 || sup(determinant) < 0)
        error("The enclosure of the matching determinant contains zero: $determinant.")
    end
    inverse = [matrix[2, 2] -matrix[1, 2]; -matrix[2, 1] matrix[1, 1]] / determinant
    all(x -> isguaranteed(x) && iscommon(x), inverse) || error("The matching inverse has no finite guaranteed enclosure.")

    return inverse, determinant
end


# Bound the two rows of Θ separately from the initial and forcing Gram matrices.
function connection_parameter_row_bounds(inverse, initial_gram, forcing_gram, tail_squared)

    if !(size(inverse) == size(initial_gram) == size(forcing_gram) == (2, 2) &&
         length(tail_squared) == 2)
        error("The two parameter rows require 2 × 2 Gram matrices and two tail bounds.")
    end
    initial = zeros(Interval{BigFloat}, 2)
    forcing = zeros(Interval{BigFloat}, 2)
    G₀ = LinearOperator(initial_gram)
    G_f = LinearOperator(forcing_gram)

    for j in 1:2
        row = inverse[j, :]
        # For row a of M⁻¹, aᵀGa is the squared norm of its combined pairing, including cross terms.
        a = Sequence(row)
        initial[j] = sqrt(interval(BigFloat, dot(row, coefficients(G₀ * a))))
        forcing[j] = sqrt(interval(BigFloat, dot(row, coefficients(G_f * a))))
        forcing[j] += sum(abs.(row) .* sqrt.(tail_squared))
        if !all(x -> isguaranteed(x) && iscommon(x), (initial[j], forcing[j]))
            error("Parameter row $j needs finite guaranteed norms for the initial data and forcing.")
        end
    end

    # E₂ uses ‖v₀‖₀ + ‖f‖. Its dual takes the larger of the initial-data and forcing bounds.
    rows = interval.(BigFloat, max.(sup.(initial), sup.(forcing)))

    return (; rows, initial, forcing)
end


############ Chebyshev representation and spatial norms ############

# Define a Chebyshev piece by its shared endpoint values and coefficients of degree ≥ 2.
# Reconstruct the two low coefficients so adjacent pieces have exactly the same trace.
function connection_chebyshev_piece(interior, left, right)

    T = promote_type(eltype(interior), eltype(left), eltype(right))
    two = one(T) + one(T)
    # Stored sequences use c₀ + 2Σ cₙTₙ. Raw tables use c₀ + Σ cₙTₙ.
    if interior isa Sequence
        C = T.(reshape(coefficients(interior), :, length(left)))
    else
        C = T.(interior) / two
    end
    S = Chebyshev(size(C, 1) - 1)
    at_left = project(Evaluation(-one(real(T))), S, ScalarSpace(), real(T))
    at_right = project(Evaluation(one(real(T))), S, ScalarSpace(), real(T))

    # The sum of the endpoint rows keeps only even modes, their difference only odd modes.
    # This cancels the opposite parity before the interval coefficients enter the product.
    weights = vcat(coefficients(at_right + at_left) / two, coefficients(at_right - at_left) / (two + two))
    C[1:2, :] .= zero(T)
    nodes = vcat(transpose((right + left) / two), transpose((right - left) / (two + two)))
    C[1:2, :] = nodes - coefficients(LinearOperator(weights) * LinearOperator(C))

    return Sequence(S^size(C, 2), vec(C))
end


# Read one saved piece and impose its common endpoint values before evaluation.
function connection_candidate_piece(file, j; bound_type = nothing)

    interior = file["interior/$(j)"]
    left = file["nodes/$(j)"]
    right = file["nodes/$(j + 1)"]

    if !isnothing(bound_type)
        interior = interval(bound_type, interior)
        left = interval.(bound_type, left)
        right = interval.(bound_type, right)
    end

    return connection_chebyshev_piece(interior, left, right)
end


# Embed a vector-valued Chebyshev polynomial in a larger spatial or temporal space.
function extend_connection_polynomial(profile, source_K, K, degree)

    K >= source_K || error("The destination spatial cutoff must contain the source modes.")
    modes = spatial_modes(source_K)
    source = space(profile)
    if !(source isa CartesianPower && space(source) isa Chebyshev && nspaces(source) == length(modes))
        error("The source needs one Chebyshev polynomial for each mode in spatial_modes(source_K).")
    end
    degree >= order(space(source)) || error("The destination Chebyshev degree must contain the source polynomial.")

    # A spatial mode k can have a different component index at the larger cutoff.
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(K)))
    result = zeros(eltype(profile), Chebyshev(degree)^length(positions))
    for (j, k) in enumerate(modes)
        project!(component(result, positions[k]), component(profile, j))
    end

    return result
end


# Gram matrix of the basis 1, 2T₁, 2T₂, … in L²([-1,1]).
# Reuse this matrix; the physical interval contributes only its half-width.
function chebyshev_gram(degree)

    return get!(chebyshev_gram_matrices, degree) do
        basis = map(0:degree) do n
            φ = zeros(Rational{Int}, Chebyshev(n))
            φ[n] = 1
            return φ
        end
        # integrate starts at −1. Evaluate at 1, then enclose the exact rational integral.
        return [interval(Float64, integrate(φ * ψ)(1)) for φ in basis, ψ in basis]
    end
end


# Squared L²([-1,1];H^s) integral from the Chebyshev Gram matrix and spatial weights.
function chebyshev_spatial_integral(profile, K, exponent, gram)

    modes = spatial_modes(K)
    # Column k gives cₖᵀG cₖ on [-1,1]. The factor 2 below counts the modes k and −k.
    C = reshape(coefficients(profile), :, length(modes))
    weights = [pown(interval(kx^2 + ky^2), exponent) for (kx, ky) in modes]
    S = space(space(profile))
    G = LinearOperator(S, S, gram)
    fields = LinearOperator(ScalarSpace()^length(modes), S, C)
    integrals = vec(sum(C .* coefficients(G * fields); dims = 1))
    value = I"2" * sum(weights .* integrals)
    if !(isguaranteed(value) && iscommon(value) && sup(value) >= 0)
        error("The squared spatial integral must enclose a nonnegative value.")
    end

    return max(zero(value), value)
end


# Enclose a spatial field by evaluating its temporal Fourier polynomial at the given phase.
function rigorous_fourier_value(C, angle; derivative = 0, frequency = interval(big(1)))

    derivative >= 0 || error("The time derivative order must be nonnegative.")
    if !(all(isguaranteed, C) && isguaranteed(angle) && isguaranteed(frequency))
        error("The Fourier coefficients, phase and frequency must be guaranteed intervals.")
    end
    # Compose the phase evaluation with the physical derivative before applying it to all columns.
    M = size(C, 1) - 1
    weights = fourier_evaluation_factors(M, interval(BigFloat, angle), 0)
    dt = fourier_derivative_factors(M, derivative, interval(BigFloat, frequency))
    row = transpose(vec(weights) .* dt)
    all(isguaranteed, row) || error("The Fourier evaluation row has no guaranteed enclosure.")
    product = AcbRefMatrix(row; prec = 128) * AcbRefMatrix(C; prec = 128)
    values = interval.(BigFloat, Arblib.realref.(view(product, 1, :)))
    all(isguaranteed, values) || error("Fourier evaluation lost its interval guarantee.")

    return values
end


# Add a spatial field into a coefficient vector with a possibly larger spatial cutoff.
function add_spatial_field!(values, source, source_K, positions, scale)

    modes = spatial_modes(source_K)
    length(source) == length(modes) || throw(DimensionMismatch("Expected one source value per spatial mode at cutoff $source_K."))
    for (j, k) in enumerate(modes)
        values[positions[k]] += scale * source[j]
    end

    return values
end


############ Newton observations at the adjoint join ############

# Bound the omitted contribution to the Newton observations on the infinite tail.
function connection_newton_observation_tail(forcing_join, p_join, q_join, θ, join_time, data)

    if !(length(forcing_join) == length(p_join) == length(q_join) == length(data.beta) &&
         length(θ) == 2 && inf(join_time) >= 0)
        error("The joined Green profiles must use the same rows, two parameters and a nonnegative join time.")
    end
    # All three Green profiles have homogeneous stable tails. Combine them at the join.
    value = forcing_join + p_join * θ[1] - q_join * θ[2]
    if !(all(isguaranteed, value) && all(iszero, value[1:2]))
        error("The first two Newton observations must vanish exactly at the join.")
    end
    squared = [sum(abs2, value[block]) for block in data.blocks]
    bound = exp(data.alpha * join_time) * connection_tail_output_bound(squared, data)
    isguaranteed(bound) || error("The Newton observation tail has no guaranteed bound.")

    return bound
end
