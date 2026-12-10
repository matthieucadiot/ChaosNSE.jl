############ Graph norm and shifted periodic Green operator ############

# Differentiate the positive temporal Fourier coefficients with respect to phase.
function time_derivative(C, order = 1)

    # Each spatial column has the same diagonal Fourier derivative on modes n ≥ 0.
    ω = one(real(zero(eltype(C))))
    diagonal = fourier_derivative_factors(size(C, 1) - 1, order, ω)
    return diagonal .* C
end


# The graph norm is ‖u‖_X = (‖u‖²_{L²H¹} + ξ²‖∂ₜu‖²_{L²H⁻¹})^(1/2).
function graph_norm(C, K, ξ)

    spatial_norm = rigorous_time_space_norm(C, K, 1)
    derivative_norm = rigorous_time_space_norm(time_derivative(C), K, -1)

    return hypot(spatial_norm, ξ * derivative_norm)
end


# The real representation has five scalar rows followed by five pairs.
function check_green_rates(Ω, rates, blocks, shift, resonant)

    if !iszero(resonant) && !(resonant in 1:5 && isequal_interval(shift, rates[resonant]))
        error("The resonant row must be a scalar observation with rate equal to the shift $shift. Row = $resonant.")
    end
    length(rates) == 5 && size(blocks) == (5, 2) || throw(DimensionMismatch("Expected five real rates and five conjugate pairs."))
    if !(isguaranteed(Ω) && iscommon(Ω) && inf(Ω) > 0 && isguaranteed(shift) &&
         iscommon(shift) && all(isguaranteed, rates) && all(isguaranteed, blocks))
        error("The Green operator requires guaranteed rates and shift and a positive frequency.")
    end
end


# Apply the periodic Green operator after adding the scalar homological shift.
# Remove the indicated resonant mean, if any.
function shifted_green(values, Ω, rates, blocks, shift; resonant = 0)

    check_green_rates(Ω, rates, blocks, shift, resonant)
    if !(isodd(size(values, 1)) && size(values, 2) == 15)
        throw(DimensionMismatch("Expected signed temporal modes −M:M and 15 observation columns."))
    end
    M = (size(values, 1) - 1) ÷ 2
    result = similar(values)
    G = LinearOperator(zeros(eltype(values), 15, 15))
    frequencies = fourier_derivative_factors(M, 1, Ω)

    # On frequency n the scalar observation equation has divisor inΩ + shift − λ̄ⱼ.
    for n in -M:M
        index = M + 1 + n
        frequency = n < 0 ? conj(frequencies[1 - n]) : frequencies[n + 1]

        for j in 1:5
            if j == resonant
                # The normalization fixes the resonant mean to zero. Every n ≠ 0 has divisor inΩ.
                coefficients(G)[j, j] = n == 0 ? zero(eltype(values)) : inv(frequency)
            else
                coefficients(G)[j, j] = inv(frequency + shift - rates[j])
            end
        end

        # Invert [a b; −b a] on the two real components of each conjugate pair.
        for block in 1:5
            j = 6 + 2(block - 1)
            a = frequency + shift - blocks[block, 1]
            b = blocks[block, 2]
            denominator = a^2 + b^2
            coefficients(G)[j:j + 1, j:j + 1] = [a -b; b a] ./ denominator
        end
        result[index, :] = coefficients(G * Sequence(view(values, index, :)))
    end

    if !(all(iscommon, result) && all(isguaranteed, result))
        error("The shifted Green multipliers require finite, guaranteed Fourier coefficients.")
    end

    return result
end


# Bound the shifted Green-observation operator, including the real conjugate-pair blocks.
function shifted_observation_bound(L2_norms, uniform_norms, Ω, rates, blocks, shift; resonant = 0)

    check_green_rates(Ω, rates, blocks, shift, resonant)
    if !(length(L2_norms) == length(uniform_norms) == 15)
        throw(DimensionMismatch("Each of the 15 observations requires an L² and a uniform norm bound."))
    end
    π_interval = interval(Float64, π)
    total = I"0"

    # d² bounds the largest squared multiplier and h² bounds their sum over frequencies.
    for j in 1:5
        if j == resonant
            # Omitting n = 0 leaves Σ_{n≠0} 1/(nΩ)² = π²/(3Ω²).
            d_squared = inv(Ω^2)
            h_squared = π_interval^2 / (I"3" * Ω^2)
        else
            a = abs(shift - rates[j])
            if !(inf(a) > 0)
                error("The scalar Green bound has a zero rate gap at row $j. Gap = $a.")
            end
            d_squared = inv(a^2)
            # The coth term sums 1/(a² + n²Ω²) over all n ∈ ℤ.
            h_squared = π_interval / (Ω * a) * coth(π_interval * a / Ω)
        end

        # Either the pointwise profile norm or the L² profile norm may give the smaller bound on this row.
        uniform_bound = d_squared * uniform_norms[j]^2
        L2_bound = h_squared * L2_norms[j]^2
        total += upper_bound(min(uniform_bound, L2_bound))
    end

    for block in 1:5
        j = 6 + 2(block - 1)
        a = abs(shift - blocks[block, 1])
        if !(inf(a) > 0)
            error("The Green bound for conjugate pair $block has a zero real-part gap. Gap = $a.")
        end
        d_squared = inv(a^2)
        h_squared = π_interval / (Ω * a) * coth(π_interval * a / Ω)
        # Both real rows of the pair have the same bound from the gap in real parts.
        uniform_bound = d_squared * (uniform_norms[j]^2 + uniform_norms[j + 1]^2)
        L2_bound = h_squared * (L2_norms[j]^2 + L2_norms[j + 1]^2)
        total += upper_bound(min(uniform_bound, L2_bound))
    end

    return sqrt(total)
end


############ Validation of the unstable Floquet pair ############

# Bound the inverse of DḠ₋₁ at the numerical orbit, then transfer it to DG₋₁ at the exact orbit.
function bundle_inverse_bounds(periodic, bundle, certificate)

    if !certificate["existence_proved"]
        error("The bordered Floquet inverse requires a validated periodic orbit.")
    end
    bounds = certificate["bounds"]
    adjoints = certificate["adjoints"]
    Ω = interval(Float64, periodic["Omega"])
    c = bounds.c
    # Keep diffusion in the Fourier multiplier. Only C_J − ν is needed for the transport term.
    CJ_transport = bounds.CJ - interval(Float64, periodic["nu"])
    M_ψ = periodic["observation_M"]
    fields = [positive_coefficients(field, M_ψ) for field in periodic["observations"]]
    λ̄ = unstable_rate(bundle["lambda"])
    if !isequal_interval(periodic["rates"][2], λ̄)
        error("The periodic pairings use $(periodic["rates"][2]). The Floquet candidate uses λ̄₋₁ = $λ̄.")
    end
    rates = interval.(Float64, periodic["rates"])
    blocks = periodic["blocks"]
    # The unstable adjoint row fixes the Floquet normalization, just as the neutral row fixed the orbit phase.
    λ = rates[2]
    M = bundle["M"]
    bundle["character"] == 1 || error("The unstable Floquet profile must have temporal character 1.")
    V = interval.(Float64, real_profile_coefficients(bundle["V"], bundle["K"], M, 1))
    V_Y = rigorous_time_space_norm(V, bundle["K"], -1)
    pairings = temporal_pairings(fields, V, bundle["K"])
    middle = (size(pairings, 1) + 1) ÷ 2
    normalization = real(pairings[middle, 2])
    if !(in_interval(0, imag(pairings[middle, 2])) && inf(abs(normalization)) > 0)
        error("The real unstable normalization must exclude zero. Pairing = $(pairings[middle, 2]).")
    end
    # H is the Green operator applied to ΨV̄. It enters when the mean equation is solved for θ.
    H = shifted_green(pairings, Ω, rates, blocks, λ; resonant = 2)
    H_norm = sqrt(sum(abs2, H))
    S_basic = shifted_observation_bound(adjoints["field_L2"], adjoints["field_sup"],
                                        Ω, rates, blocks, λ; resonant = 2)
    R_basic = shifted_observation_bound(adjoints["residual_L2"], adjoints["residual_sup"],
                                        Ω, rates, blocks, λ; resonant = 2)
    psi_norm = adjoints["field_L2"][2]
    residual_norm = adjoints["residual_L2"][2]
    # Averaging the resonant row gives θ = (ℓ₋₁(f) + mean⟨r₋₁,w⟩)/ℓ₋₁(V̄).
    S = S_basic + H_norm / abs(normalization) * psi_norm
    R = R_basic + H_norm / abs(normalization) * residual_norm
    # With ‖f‖_𝒴 = 1 and x = ‖w‖_{L²H¹}, coercivity gives (c−q₂)x² ≤ q₁x + q₀.
    q_0 = S^2
    q_1 = psi_norm * V_Y / abs(normalization) + I"2" * R * S
    q_2 = R^2 + residual_norm * V_Y / abs(normalization)
    if !(iscommon(q_2) && iscommon(c) && sup(q_2) < inf(c))
        error("The Floquet inverse requires q₂ < c. q₂ = $q_2, c = $c.")
    end
    K_bar_L2 = (q_1 + sqrt(q_1^2 + I"4" * (c - q_2) * q_0)) / (I"2" * (c - q_2))
    # The mean equation bounds |θ| from x. The time derivative of w completes the X norm.
    K_bar_λ = (psi_norm + residual_norm * K_bar_L2) / abs(normalization)
    ξ = periodic["xi"]
    K_bar_X = sqrt(K_bar_L2^2 + ξ^2 / Ω^2 * (I"1" + CJ_transport * K_bar_L2 + V_Y * K_bar_λ)^2)
    K_bar_V = K_bar_λ + K_bar_X

    # δ_Γ bounds the change of the operator X → 𝒴. The same Neumann factor applies to every component.
    δ_Γ = bounds.radius * upper_bound(max(inv(ξ), I"2" * bounds.CB))
    defect = δ_Γ * K_bar_V
    denominator = I"1" - defect
    if !(isguaranteed(defect) && inf(denominator) > 0)
        error("The bordered inverse requires δΓ K̄_V < 1. The product is $defect.")
    end
    transfer_factor = inv(denominator)
    K_L2 = K_bar_L2 / denominator
    K_λ = K_bar_λ / denominator
    K_X = K_bar_X / denominator
    K_V = K_bar_V / denominator
    # The orbit uncertainty contributes to the Floquet residual through ∂τV̄ and B(Γ−Γ̄,V̄).
    V_X = graph_norm(V, bundle["K"], ξ)
    V_derivative_Y = rigorous_time_space_norm(time_derivative(V), bundle["K"], -1)
    V_transport = sum(coefficient_envelope(V))
    profile_bound = upper_bound(min(V_transport, I"2" * bounds.CB * V_X))
    orbit_error = certificate["refined"].radius * upper_bound(max(V_derivative_Y, profile_bound))

    return (; Omega = Ω, CJ_transport, fields, residual_norm,
            V, V_Y, V_X, V_derivative_Y, V_transport, normalization, pairings, H_norm,
            S_basic, R_basic, S, R, q0 = q_0, q1 = q_1, q2 = q_2, KL2 = K_L2, Klambda = K_λ, KX = K_X, KV = K_V,
            KL2_bar = K_bar_L2, Klambda_bar = K_bar_λ, KX_bar = K_bar_X, KV_bar = K_bar_V,
            delta_Gamma = δ_Γ, neumann_defect = defect, transfer_factor,
            orbit_error, orbit_correction = K_V * orbit_error, c)
end


# Compute the Floquet Newton correction and validate the profile and exponent together.
function close_bundle_bounds(periodic, bundle, inverse, residual)

    Ω = inverse.Omega
    CJ_transport = inverse.CJ_transport
    fields = inverse.fields
    normalization = inverse.normalization
    V = inverse.V
    V_Y = inverse.V_Y
    q_2 = inverse.q2
    R = inverse.R
    c = inverse.c
    K_V = inverse.KV
    retained_K = residual["retained_K"]
    retained_M = residual["retained_M"]
    # The omitted residual has zero pairing with the normalizing adjoint.
    if !(retained_K >= max(bundle["K"], periodic["observation_K"]) &&
         retained_M >= max(bundle["M"], periodic["observation_M"]))
        error("The retained Floquet residual must contain both V̄ and its normalizing observation.")
    end
    f = positive_coefficients(residual["residual"], retained_M)
    outside = interval(Float64, residual["norm_outside"])
    raw_forcing = temporal_pairings(fields, f, retained_K)
    center_forcing = (size(raw_forcing, 1) + 1) ÷ 2
    ell_f = real(raw_forcing[center_forcing, 2])
    if !in_interval(0, imag(raw_forcing[center_forcing, 2]))
        error("The mean of the unstable forcing pairing must be real. Pairing = $(raw_forcing[center_forcing, 2]).")
    end
    # Subtract ℓ₋₁(f̄)V̄/ℓ₋₁(V̄) in Fourier coefficients so the forcing has zero resonant mean.
    quotient = ell_f / normalization
    corrected_pairings = copy(raw_forcing)
    center_column = (size(inverse.pairings, 1) + 1) ÷ 2
    offset = center_forcing - center_column
    corrected_pairings[1 + offset:size(inverse.pairings, 1) + offset, :] -= quotient * inverse.pairings
    rates = interval.(Float64, periodic["rates"])
    observed = shifted_green(corrected_pairings, Ω, rates, periodic["blocks"], rates[2]; resonant = 2)
    Sf = sqrt(sum(abs2, observed)) + inverse.S_basic * outside

    # The entire profile V̄ lies in the retained rectangle. Its subtraction leaves the omitted norm unchanged.
    corrected_forcing = copy(f)
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(retained_K)))

    for (j, k) in enumerate(spatial_modes(bundle["K"]))
        corrected_forcing[1:bundle["M"] + 1, positions[k]] -= quotient .* V[:, j]
    end

    corrected_norm = hypot(rigorous_time_space_norm(corrected_forcing, retained_K, -1), outside)
    # For this particular forcing, Sf bounds ‖𝒮₋₁ f̄‖ and x_f bounds the L²H¹ profile correction.
    q0_f = Sf^2
    q1_f = corrected_norm + I"2" * R * Sf
    x_f = (q1_f + sqrt(q1_f^2 + I"4" * (c - q_2) * q0_f)) / (I"2" * (c - q_2))
    resonant_residual = inverse.residual_norm
    lambda_correction = (abs(ell_f) + resonant_residual * x_f) / abs(normalization)
    X_correction = sqrt(x_f^2 + periodic["xi"]^2 / Ω^2 *
        (corrected_norm + (CJ_transport + resonant_residual * V_Y / abs(normalization)) * x_f)^2)
    Y_candidate = lambda_correction + X_correction

    # Y_candidate is Ȳ for the numerical orbit. The additional forcing at the exact orbit is bounded by ε₋₁.
    Y = inverse.transfer_factor * (Y_candidate + inverse.KV_bar * inverse.orbit_error)
    # The only quadratic term is θw. Since ‖w‖_𝒴 ≤ ‖w‖_X/2, its derivative gives Z₂ = K_V/2.
    Z_2 = K_V / I"2"
    radius = upper_bound(I"1.1" * Y)
    polynomial = Y + Z_2 * radius^2 / I"2" - radius
    contraction = Z_2 * radius

    println("Candidate Newton correction: ", Y_candidate)
    println("Contribution from the periodic enclosure: ", inverse.orbit_correction)
    println("Bundle Y: ", Y, ", proposed radius: ", radius)
    flush(stdout)
    # r < λ̄₋₁/2 keeps the unstable exponent separated from zero.
    bounds = (radius, Y, Z_2, polynomial, contraction, bundle["lambda"])
    if !(all(iscommon, bounds) && all(isguaranteed, bounds) && inf(radius) > 0 &&
         sup(polynomial) < 0 && sup(contraction) < 1 && sup(radius) < inf(bundle["lambda"]) / 2)
        error("Floquet validation at r = $radius failed. p(r) = $polynomial, Z₂r = $contraction, λ̄₋₁ = $(bundle["lambda"]).")
    end

    # Apply the barred component estimates at the proved solution.
    # Include the operator change acting on the correction and the quadratic remainder.
    remainder = inverse.orbit_error + inverse.delta_Gamma * radius + radius^2 / I"4"
    lambda_error = upper_bound(min(radius, lambda_correction + inverse.Klambda_bar * remainder))
    V_L2_error = upper_bound(min(radius, x_f + inverse.KL2_bar * remainder))
    V_X_error = upper_bound(min(radius, X_correction + inverse.KX_bar * remainder))
    exact_inverse_bound = K_V / (I"1" - contraction)

    return (; Y, Y_candidate, Z2 = Z_2, radius, polynomial, contraction, ell_f, Sf,
            corrected_norm, x_f, lambda_correction, X_correction,
            lambda_error, V_L2_error, V_X_error, exact_inverse_bound)
end


############ Count of the neutral and unstable directions ############

# Uniform profile bound from sample values and an enclosed variation between samples.
function sampled_uniform_norm(C, K; points = 512)

    points isa Integer && points > 0 || throw(ArgumentError("A positive number of sampling phases is required."))

    M = size(C, 1) - 1
    factors = zeros(Complex{Interval{Float64}}, M + 1, 2points)

    h = interval(Float64, π) / interval(points)
    # The evaluation row at 2π/points contains every root needed by the sampling grid.
    roots = fourier_evaluation_row(points - 1, I"2" * h)[0:points - 1]
    derivative_factors = fourier_derivative_factors(M)
    for j in 0:points - 1
        # At node j the nth mode uses root nj modulo points. Positive modes occur in conjugate pairs.
        column = view(factors, :, 2j + 1)
        column .= roots[mod.(j .* (0:M), points) .+ 1]
        column[2:end] .*= I"2"
        @views factors[:, 2j + 2] .= derivative_factors .* column
    end

    values = fourier_values(C, factors)
    weights = [I"2" / interval(kx^2 + ky^2) for (kx, ky) in spatial_modes(K)]
    # The nonzero temporal modes add to a real value. Include the enclosed imaginary part of the mean.
    mean_imaginary_squared = sum(weights .* abs2.(imag.(view(C, 1, :))))
    # Half a mesh step and a bound on the second derivative cover the interval between samples.
    second_derivative = time_derivative(C, 2)
    remainder = h^2 / I"2" * rigorous_supremum_norm(second_derivative, K, -1)
    bound = I"0"

    for j in 1:points
        center = sqrt(mean_imaginary_squared + sum(weights .* abs2.(values[:, 2j - 1])))
        derivative = sqrt(sum(weights .* abs2.(values[:, 2j])))
        local_bound = center + h * derivative + remainder
        bound = max(bound, local_bound)
    end

    triangle_bound = rigorous_supremum_norm(C, K, -1)
    return upper_bound(min(bound, triangle_bound))
end


# Bound all adjoint defects at the certified orbit for the Floquet index count.
function floquet_adjoint_bounds(periodic, data, certificate)

    K = periodic["K"]
    M = periodic["M"]
    Γ = positive_coefficients(periodic["Gamma"], M)
    core = ComplexF64.(mid.(truncate_coefficients(Γ, K, 48, 80)))
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(48)))
    remainder = I"0"

    # Include discarded coefficients and the rounding of every retained one.
    for (j, k) in enumerate(spatial_modes(K)), n in 0:M
        value = interval(Float64, Γ[n + 1, j])

        if haskey(positions, k) && n <= 80
            value -= interval(core[n + 1, positions[k]])
        end

        remainder += interval(n == 0 ? 1 : 2) * abs(value)
    end

    Ω = Float64(mid(periodic["Omega"]))
    frequency_error = abs(interval(Float64, periodic["Omega"]) - interval(Ω))
    e_Γ = certificate["bounds"].radius
    mixed_constant = (I"1" + sqrt(I"2")) * certificate["bounds"].CB
    K_ψ = periodic["observation_K"]
    M_ψ = periodic["observation_M"]
    original_fields = [positive_coefficients(field, M_ψ) for field in periodic["observations"]]
    new_M = data["M"]
    neutral = real_profile_coefficients(data["neutral"], data["K"], new_M, 0)

    # Embed ψ̄₀ in the larger Fourier rectangle of the new neutral profile before measuring their H⁻¹ distance.
    difference = copy(neutral)
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(data["K"])))

    for (j, k) in enumerate(spatial_modes(K_ψ))
        difference[1:M_ψ + 1, positions[k]] -= original_fields[1][:, j]
    end

    difference_norm = rigorous_supremum_norm(difference, data["K"], -1)
    println("Neutral adjoint change in uniform Hminus1: ", difference_norm)
    flush(stdout)

    ρ = Interval{Float64}[]
    prepared = prepare_adjoint_products(core, 48, data["K"], new_M)

    for j in 1:15
        if j == 1
            field = mid.(neutral)
            field_K = data["K"]
        else
            field = mid.(original_fields[j])
            field_K = K_ψ
        end

        if j == 2
            prepared = nothing
            GC.gc()
            prepared = prepare_adjoint_products(core, 48, K_ψ, M_ψ)
        end

        if j <= 5
            a = mid(periodic["rates"][j])
            b = 0.0
            other = field
        else
            block = (j - 6) ÷ 2 + 1
            a = mid(periodic["blocks"][block, 1])
            b = mid(periodic["blocks"][block, 2])

            if iseven(j)
                other = mid.(original_fields[j + 1])
            else
                b = -b
                other = mid.(original_fields[j - 1])
            end
        end

        R, residual_K = adjoint_polynomial_residual(field, other, a, b, field_K, Ω,
                                                    periodic["characters"][j], prepared)
        all(isguaranteed, R) || error("The Fourier coefficients of adjoint defect $j have no guaranteed enclosure.")
        field_interval = interval.(field)
        field_norm = rigorous_supremum_norm(field_interval, field_K, 1)
        derivative_norm = rigorous_supremum_norm(time_derivative(field_interval), field_K, -1)
        orbit_error = e_Γ * upper_bound(max(derivative_norm, mixed_constant * field_norm))
        # Enclose the defect between sample phases, then add the orbit truncation, frequency rounding and validation errors.
        residual_bound = sampled_uniform_norm(R, residual_K) + remainder * field_norm
        residual_bound += frequency_error * derivative_norm + orbit_error
        push!(ρ, residual_bound)
        println(periodic["observation_names"][j], ": uniform defect = ", residual_bound)
        flush(stdout)
    end

    real_parts = vcat(periodic["rates"], repeat(periodic["blocks"][:, 1]; inner = 2))
    return (; rho = ρ, real_parts, difference_norm, remainder, frequency_error)
end


# Bound c − α/2 − Σⱼ wⱼρⱼ²/(Re λ̄ⱼ + α)² for the Floquet index count.
function floquet_energy_bounds(c, ρ, real_parts, α; weights = fill(I"1", length(ρ)))

    if !(length(real_parts) == length(ρ) == length(weights))
        throw(DimensionMismatch("Each Floquet rate needs one adjoint defect and one weight."))
    end
    if !(inf(α) > 0 && all(w -> inf(w) > 0, weights))
        error("The shifted energy needs α > 0 and positive observation weights. α = $α, minimum weight = $(minimum(inf, weights)).")
    end

    # The sign of Re(λⱼ) + α selects the directions counted by the shifted energy estimate.
    shifted_rates = real_parts .+ α
    if !all(a -> inf(abs(a)) > 0, shifted_rates)
        error("A shifted Floquet rate contains zero. Re(λⱼ) + α = $shifted_rates.")
    end
    negative_directions = count(a -> inf(a) > 0, shifted_rates)

    # Each adjoint defect is divided by its own rate gap before summing its square.
    defect = sum(weights .* abs2.(ρ ./ shifted_rates))
    margin = c - α / I"2" - defect
    if !(iscommon(margin) && isguaranteed(margin))
        error("The Floquet index bound must be a finite nonempty interval. Computed $margin.")
    end

    return (; alpha = α, c, defect, margin, negative_directions)
end


############ Shifted inverses for the Taylor coefficients ############

# Bound the inverse of L̄_k at the numerical orbit and transfer it to L_k.
function taylor_inverse_bounds(order, λ, periodic, certificate)

    order >= 2 || throw(ArgumentError("The Taylor inverse requires order k ≥ 2. Received $order."))
    bounds = certificate["bounds"]
    adjoints = certificate["adjoints"]
    shift = interval(order) * λ
    rates = interval.(Float64, periodic["rates"])
    blocks = periodic["blocks"]
    Ω_bar = interval(Float64, periodic["Omega"])
    ξ = periodic["xi"]
    c = bounds.c
    C_bar_transport = bounds.CJ - interval(Float64, periodic["nu"])
    # The first Taylor shift 2λ₋₁ lies above every real part. Higher orders increase this gap.
    gap = minimum(inf(I"2" * λ - a) for a in vcat(rates, blocks[:, 1]))
    if !(inf(λ) > 0 && inf(Ω_bar) > 0 && gap > 0)
        error("Taylor inverse at k = $order requires positive λ₋₁, Ω̄ and rate gap. Values = $( (λ, Ω_bar, gap) ).")
    end
    S = shifted_observation_bound(adjoints["field_L2"], adjoints["field_sup"],
                                  Ω_bar, rates, blocks, shift)
    R = shifted_observation_bound(adjoints["residual_L2"], adjoints["residual_sup"],
                                  Ω_bar, rates, blocks, shift)
    # At orders k ≥ 2 every divisor is nonzero. There is no scalar normalization term in q₁ or q₂.
    q_0 = S^2
    q_1 = I"1" + I"2" * R * S
    q_2 = R^2
    if !(iscommon(q_2) && iscommon(c) && sup(q_2) < inf(c))
        error("The inverse at Taylor order $order requires q₂ < c. q₂ = $q_2, c = $c.")
    end
    K_bar_L2 = (q_1 + sqrt(q_1^2 + I"4" * (c - q_2) * q_0)) / (I"2" * (c - q_2))
    K_bar_X = sqrt(K_bar_L2^2 + ξ^2 / Ω_bar^2 * (I"1" + C_bar_transport * K_bar_L2)^2)

    # Both L̄ₖ and Lₖ contain kλ̃₋₁. Thus δ_Γ bounds the operator difference independently of k.
    e_Γ = bounds.radius
    C_B = bounds.CB
    δ_Γ = e_Γ * upper_bound(max(inv(ξ), I"2" * C_B))
    defect = δ_Γ * K_bar_X
    denominator = I"1" - defect
    if !(isguaranteed(defect) && inf(denominator) > 0)
        error("The Taylor inverse at k = $order requires δΓ K̄_X(k) < 1. The product is $defect.")
    end
    transfer_factor = inv(denominator)
    K_L2 = K_bar_L2 / denominator

    # Recover the graph norm with the exact frequency and transport bound.
    Ω = interval(Float64, certificate["frequency_enclosure"])
    C_transport = C_bar_transport + (I"1" + sqrt(I"2")) * C_B * e_Γ
    if !(inf(Ω) > 0)
        error("The graph norm bound at k = $order requires Ω > 0. Enclosure = $Ω.")
    end
    K_X = sqrt(K_L2^2 + ξ^2 / Ω^2 * (I"1" + C_transport * K_L2)^2)
    all(isguaranteed, (K_L2, K_X)) || error("The inverse bounds at Taylor order $order have no guaranteed enclosure.")

    return (; KL2 = K_L2, KX = K_X, KL2_bar = K_bar_L2, KX_bar = K_bar_X,
        delta_Gamma = δ_Γ, neumann_defect = defect, transfer_factor,
        R, S, q0 = q_0, q1 = q_1, q2 = q_2, c)
end
