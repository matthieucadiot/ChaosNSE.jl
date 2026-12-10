############ Orbit residual, adjoint defects and transfer to the candidate ############

# Compute the adjoint defects and their L² and uniform dual-space norms.
function periodic_adjoint_bounds(data)

    K = data["K"]
    M = data["M"]
    Γ = positive_coefficients(data["Gamma"], M)
    core = mid.(truncate_coefficients(Γ, K, 48, 80))
    Ω = mid(data["Omega"])
    K_ψ = data["observation_K"]
    M_ψ = data["observation_M"]
    fields = [mid.(positive_coefficients(field, M_ψ)) for field in data["observations"]]

    # Only the orbit truncated at (48,80) enters the products; bound the remaining coefficients.
    remainder = I"0"

    for (j, (kx, ky)) in enumerate(spatial_modes(K)), n in 0:M
        if max(abs(kx), abs(ky)) > 48 || n > 80
            multiplicity = interval(n == 0 ? 1 : 2)
            remainder += multiplicity * abs(interval(Float64, Γ[n + 1, j]))
        end
    end

    println("Preparing rigorous products for the adjoint defects.")
    flush(stdout)
    prepared = prepare_adjoint_products(core, 48, K_ψ, M_ψ)
    residual_L2 = Interval{Float64}[]
    residual_sup = Interval{Float64}[]
    field_L2 = Interval{Float64}[]
    field_sup = Interval{Float64}[]

    # A real rate uses one profile; a conjugate pair uses two coupled real profiles.
    for j in eachindex(fields)
        if j <= 5
            a = mid(data["rates"][j])
            b = 0.0
            other = fields[j]
        else
            # Rows 6,7 form the first complex pair; multiplying by i exchanges the rows with opposite signs.
            block = (j - 6) ÷ 2 + 1
            a = mid(data["blocks"][block, 1])

            if iseven(j)
                b = mid(data["blocks"][block, 2])
                other = fields[j + 1]
            else
                b = -mid(data["blocks"][block, 2])
                other = fields[j - 1]
            end
        end

        # rⱼ = Ω̄∂τψ̄ⱼ − J̄*ψ̄ⱼ − aψ̄ⱼ + bψ̄_companion, with b = 0 for a real rate.
        R, residual_K = adjoint_polynomial_residual(fields[j], other, a, b, K_ψ, Ω, data["characters"][j], prepared)
        all(isguaranteed, R) || error("The Fourier coefficients of periodic adjoint defect $j have no guarantee.")
        field_interval = interval.(fields[j])
        psi_L2 = rigorous_time_space_norm(field_interval, K_ψ, 1)
        psi_sup = rigorous_supremum_norm(field_interval, K_ψ, 1)
        # The discarded part of Γ̄ acts on ψⱼ through the transport bound.
        r_L2 = rigorous_time_space_norm(R, residual_K, -1) + remainder * psi_L2
        r_sup = rigorous_supremum_norm(R, residual_K, -1) + remainder * psi_sup

        push!(residual_L2, r_L2)
        push!(residual_sup, r_sup)
        push!(field_L2, psi_L2)
        push!(field_sup, psi_sup)
        println(data["observation_names"][j], ": L2 residual = ", r_L2, ", uniform residual = ", r_sup)
        flush(stdout)
    end

    return Dict("residual_L2" => residual_L2, "residual_sup" => residual_sup,
        "field_L2" => field_L2, "field_sup" => field_sup, "remainder" => remainder)
end


# Transfer coercivity and adjoint defects from the reference orbit to the refined orbit.
# Bound the change of coefficients and frequency without repeating the spatial certificate.
function transfer_candidate_estimates(input, reference, c_reference, reference_adjoints)

    # Transferring c and rⱼ only allows Γ̄ and Ω̄ to change.
    if !(isequal_interval(input["nu"], reference["nu"]) && isequal_interval(input["xi"], reference["xi"]) &&
         input["characters"] == reference["characters"])
        error("The two orbits must use the same viscosity, graph norm and temporal characters.")
    end
    for name in ("rates", "blocks")
        if !all(isequal_interval.(input[name], reference[name]))
            error("The two orbits use different Floquet $name.")
        end
    end

    for j in eachindex(input["observations"])
        ψ = coefficients(input["observations"][j])
        ψ_ref = coefficients(reference["observations"][j])
        if axes(ψ) != axes(ψ_ref)
            error("The two versions of observation $j have different supports.")
        end
        for n in eachindex(ψ)
            if !isequal_interval(ψ[n], ψ_ref[n])
                error("Coefficient $n of observation $j differs from the reference observation.")
            end
        end
    end

    # Embed both Fourier polynomials in the larger support before taking their difference.
    M = input["M"]
    old_M = reference["M"]
    difference = positive_coefficients(input["Gamma"], M)
    old_values = positive_coefficients(reference["Gamma"], old_M)
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(input["K"])))

    for (j, k) in enumerate(spatial_modes(reference["K"]))
        difference[1:old_M + 1, positions[k]] -= old_values[:, j]
    end

    δ_Γ = graph_norm(interval.(Float64, difference), input["K"], input["xi"])
    δ_Ω = abs(interval(Float64, input["Omega"] - reference["Omega"]))
    C_B = bilinear_constant(reference["xi"])
    # The change in the spatial energy comes from transport and is bounded by C_B δ_Γ.
    c = c_reference - C_B * δ_Γ
    residual_L2 = copy(reference_adjoints["residual_L2"])
    residual_sup = copy(reference_adjoints["residual_sup"])
    mixed_constant = (I"1" + sqrt(I"2")) * C_B

    # In rⱼ the change of frequency acts on ∂τψ̄ⱼ and the change of transport acts on ψ̄ⱼ.
    for j in eachindex(input["observations"])
        field = positive_coefficients(input["observations"][j], input["observation_M"])
        derivative = time_derivative(field)
        residual_L2[j] += δ_Ω * rigorous_time_space_norm(derivative, input["observation_K"], -1)
        residual_L2[j] += mixed_constant * δ_Γ * reference_adjoints["field_L2"][j]
        residual_sup[j] += δ_Ω * rigorous_supremum_norm(derivative, input["observation_K"], -1)
        residual_sup[j] += mixed_constant * δ_Γ * reference_adjoints["field_sup"][j]
    end

    if !(all(isguaranteed, residual_L2) && all(isguaranteed, residual_sup))
        error("The L² and uniform defect bounds transferred to the refined orbit need guaranteed enclosures.")
    end
    if !(isguaranteed(c) && inf(c) > 0)
        error("Transferring coercivity gives c = $c, with reference c = $c_reference and δΓ = $δ_Γ.")
    end
    adjoints = copy(reference_adjoints)
    adjoints["residual_L2"] = residual_L2
    adjoints["residual_sup"] = residual_sup

    return (; c, delta_Gamma = δ_Γ, delta_Omega = δ_Ω, adjoints)
end


############ The periodic inverse and the Newton bound ############

# C_J = ν + ½ supₜ ∑ₚ |Γₚ(t)|. Summing over one spatial representative cancels the factor ½.
# Evaluate the modes through spatial order 4 on eight time cells. Use the Fourier envelope elsewhere.
function periodic_jacobian_bound(Γ, K, ν)

    envelope = coefficient_envelope(Γ)
    low = [max(abs(kx), abs(ky)) <= 4 for (kx, ky) in spatial_modes(K)]
    core = Γ[:, low]
    core_envelope = envelope[low]
    core_bound = I"0"

    for j in 0:7
        t = interval(Float64, π) * interval(j, j + 1) / I"4"
        values = vec(fourier_taylor(core, t, 0))
        # For each low mode keep the smaller of its Fourier envelope and its range on this cell.
        core_bound = max(core_bound, sum(min.(core_envelope, abs.(values))))
    end

    C_J = ν + sum(envelope[.!low]) + core_bound
    return upper_bound(C_J)
end


# Compute the transport constant C_B, including the trace factor for the graph norm X.
function bilinear_constant(ξ; cutoff = 64)

    lattice_sum = I"0"

    for j in -cutoff:cutoff, k in -cutoff:cutoff
        j == 0 && k == 0 && continue
        lattice_sum += inv(interval(j^2 + k^2)^2)
    end

    # kx+ky even is parametrized by (kx,ky)=(j+k,j-k).
    # The square shell of radius m has 8m points, so its omitted sum is
    # at most integral(cutoff,infinity,8/x^3 dx) = 4/cutoff^2.
    C_star = sqrt(lattice_sum / I"8" + inv(interval(2cutoff^2)))
    C_t = time_trace_constant(ξ)

    return C_star * C_t
end


# Sharper Green-observation bound for forcing supported above first_frequency.
function observation_tail_bound(uniform_norms, Ω, rates, blocks, first_frequency)

    if !(length(uniform_norms) == 15 && length(rates) == 5 && size(blocks) == (5, 2))
        throw(DimensionMismatch("The observation tail uses five scalar rows and five conjugate pairs."))
    end
    if !(first_frequency >= 1 && inf(Ω) > 0)
        error("The Green tail requires a positive first omitted mode and positive Ω̄. Values = $first_frequency, $Ω.")
    end
    frequency = Ω * interval(first_frequency)
    total = I"0"
    for j in 1:5
        total += uniform_norms[j]^2 / (frequency^2 + rates[j]^2)
    end
    for block in 1:5
        j = 6 + 2(block - 1)
        # Both conjugate divisors satisfy |nΩ ± Im λ̄ⱼ| ≥ first_frequency·Ω − |Im λ̄ⱼ|.
        gap = frequency - abs(blocks[block, 2])
        if !(inf(gap) > 0)
            error("The observation tail requires nΩ̄ > |Im λ̄ⱼ|. At block $block the gap is $gap.")
        end
        denominator = gap^2 + blocks[block, 1]^2
        total += (uniform_norms[j]^2 + uniform_norms[j + 1]^2) / denominator
    end
    result = sqrt(total)
    isguaranteed(result) || error("The tail of the Green-observation operator needs a guaranteed norm bound.")

    return result
end


# Assemble the periodic inverse bound K and the prescribed-residual correction Y.
# Verify the radii polynomial and return the orbit and frequency error bounds.
function close_periodic_bounds(input, adjoints, residual, c; radius)

    K_space = input["K"]
    M = input["M"]
    Γ = interval.(Float64, positive_coefficients(input["Gamma"], M))
    Ω = interval(Float64, input["Omega"])
    ν = interval(Float64, input["nu"])
    ξ = input["xi"]
    fields = [positive_coefficients(field, input["observation_M"]) for field in input["observations"]]
    rates = interval.(Float64, input["rates"])
    blocks = input["blocks"]
    Γ_t = time_derivative(Γ)

    #### The phase condition and the inverse bound K

    Γ_t_norm = rigorous_time_space_norm(Γ_t, K_space, -1)
    raw_tangent = temporal_pairings(fields, Γ_t, K_space)
    center_tangent = (size(raw_tangent, 1) + 1) ÷ 2
    # ℓ(∂τΓ̄) is the zero time coefficient of ⟨ψ̄₀,∂τΓ̄⟩. It fixes the scalar frequency correction.
    phase = real(raw_tangent[center_tangent, 1])
    if !(in_interval(0, imag(raw_tangent[center_tangent, 1])) && inf(abs(phase)) > 0)
        error("The real phase pairing ℓ(∂τΓ̄) must exclude zero. Computed $(raw_tangent[center_tangent, 1]).")
    end
    H = shifted_green(raw_tangent, Ω, rates, blocks, I"0"; resonant = 1)
    H_norm = sqrt(sum(abs2, H))

    S_basic = shifted_observation_bound(adjoints["field_L2"], adjoints["field_sup"], Ω, rates, blocks, I"0"; resonant = 1)
    R_basic = shifted_observation_bound(adjoints["residual_L2"], adjoints["residual_sup"], Ω, rates, blocks, I"0"; resonant = 1)
    psi0_norm = adjoints["field_L2"][1]
    r0_norm = adjoints["residual_L2"][1]
    # In Ψw = ℛw + 𝒮f, ℛ pairs w with the defects rⱼ and 𝒮 pairs f with the profiles ψ̄ⱼ.
    # The terms containing H impose the phase condition.
    S = S_basic + H_norm / abs(phase) * psi0_norm
    R = R_basic + H_norm / abs(phase) * r0_norm
    # For ‖f‖_𝒴 = 1, x = ‖w‖_{L²H¹} satisfies (c−q₂)x² ≤ q₁x + q₀.
    q_0 = S^2
    q_1 = psi0_norm * Γ_t_norm / abs(phase) + I"2" * R * S
    q_2 = R^2 + r0_norm * Γ_t_norm / abs(phase)

    println("Phase denominator: ", phase)
    println("Observation bounds R, S: ", R, ", ", S)
    println("Periodic coercivity c = ", c, ", q₂ = ", q_2)
    if !(iscommon(q_2) && iscommon(c) && sup(q_2) < inf(c))
        error("The periodic inverse requires q₂ < c. q₂ = $q_2, c = $c.")
    end

    C_J = periodic_jacobian_bound(Γ, K_space, ν)
    K_L2 = (q_1 + sqrt(q_1^2 + I"4" * (c - q_2) * q_0)) / (I"2" * (c - q_2))
    # Use the neutral mean for |θ| and the equation for ‖∂τw‖_𝒴. The product norm is |θ| + ‖w‖_X.
    K_Ω = (psi0_norm + r0_norm * K_L2) / abs(phase)
    K = K_Ω + sqrt(K_L2^2 + ξ^2 / Ω^2 * (I"1" + C_J * K_L2 + Γ_t_norm * K_Ω)^2)

    # The second derivative contains the transport term and the frequency variation.
    C_B = bilinear_constant(ξ)
    C_nl = upper_bound(max(I"2" * C_B, inv(ξ)))
    Z_2 = K * C_nl

    #### Bound Y for the prescribed forcing f̄ (Lemma 2.11)

    retained_K = get(residual, "retained_K", 112)
    retained_M = get(residual, "retained_M", 190)
    if !(retained_K >= input["observation_K"] && retained_M >= input["observation_M"])
        error("The retained residual of order ($retained_K,$retained_M) must contain the periodic observations.")
    end
    f = positive_coefficients(residual["residual"], retained_M)
    raw_forcing = temporal_pairings(fields, f, retained_K)
    center_forcing = (size(raw_forcing, 1) + 1) ÷ 2
    ell_f = real(raw_forcing[center_forcing, 1])
    if !in_interval(0, imag(raw_forcing[center_forcing, 1]))
        error("The mean of the neutral forcing pairing must be real. Pairing = $(raw_forcing[center_forcing, 1]).")
    end
    # Subtract the resonant scalar contribution before applying the Green operator.
    corrected = copy(raw_forcing)
    offset = center_forcing - center_tangent
    corrected[1 + offset:size(raw_tangent, 1) + offset, :] -= (ell_f / phase) * raw_tangent
    Sf_polynomial = shifted_green(corrected, Ω, rates, blocks, I"0"; resonant = 1)

    # The residual rectangle contains ψ̄₀, so its complement has zero phase pairing.
    # After pairing with ψ̄ⱼ, omitted time modes have |n| ≥ outside_M − M_ψ + 1.
    S_outside = S_basic
    if haskey(residual, "outside_K") && haskey(residual, "outside_M")
        if !(residual["outside_K"] >= input["observation_K"] && residual["outside_M"] >= input["observation_M"])
            error("The residual projection must contain the support of the neutral observation.")
        end
        first_frequency = residual["outside_M"] - input["observation_M"] + 1
        tail = observation_tail_bound(adjoints["field_sup"], Ω, rates, blocks, first_frequency)
        S_outside = upper_bound(min(S_basic, tail))
    end
    Sf_polynomial_norm = sqrt(sum(abs2, Sf_polynomial))
    Sf_norm = Sf_polynomial_norm + S_outside * interval(Float64, residual["norm_outside"])
    f_norm = interval(Float64, residual["norm_residual"])
    corrected_norm = f_norm + abs(ell_f) / abs(phase) * Γ_t_norm
    # Use the computed bound for ‖𝒮f̄‖ and the same q₂ as in the inverse estimate.
    q0_f = Sf_norm^2
    q1_f = corrected_norm + I"2" * R * Sf_norm
    x_f = (q1_f + sqrt(q1_f^2 + I"4" * (c - q_2) * q0_f)) / (I"2" * (c - q_2))
    frequency_correction = (abs(ell_f) + r0_norm * x_f) / abs(phase)
    Y = frequency_correction + sqrt(x_f^2 + ξ^2 / Ω^2 *
        (corrected_norm + (C_J + r0_norm * Γ_t_norm / abs(phase)) * x_f)^2)

    #### Validation of the periodic radius

    if isnothing(radius)
        radius = upper_bound(I"1.1" * Y)
    end

    target_radius = I"1" / I"10"^15
    radii_polynomial = Y + Z_2 * radius^2 / I"2" - radius
    contraction = Z_2 * radius

    # Check the reported radius and the 10⁻¹⁵ uniqueness ball.
    for r in (radius, target_radius)
        p = Y + Z_2 * r^2 / I"2" - r
        Zr = Z_2 * r
        bounds = (r, Y, Z_2, p, Zr, Ω)
        if !(all(iscommon, bounds) && all(isguaranteed, bounds) && inf(r) > 0 &&
             sup(p) < 0 && sup(Zr) < 1 && sup(r) < inf(Ω))
            error("Periodic validation at r = $r failed. p(r) = $p, Z₂r = $Zr, Ω̄ = $Ω.")
        end
    end

    return (; c, q0 = q_0, q1 = q_1, q2 = q_2, R, S, H_norm, phase, Gamma_t_norm = Γ_t_norm, CJ = C_J, CB = C_B, Cnl = C_nl,
            KL2 = K_L2, KOmega = K_Ω, K, ell_f, Sf_norm, Sf_polynomial_norm, S_outside, f_norm, x_f, Y, Z2 = Z_2, radius,
            target_radius, radii_polynomial, contraction, frequency_correction)
end
