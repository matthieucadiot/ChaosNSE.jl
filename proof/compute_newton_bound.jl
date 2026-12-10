# Combine the polynomial Newton correction, inherited errors, and physical-tail residual.
# Check the radii polynomial and contraction for the final connection radius.
# Lemma 4.8 supplies Y; Lemma 4.9 and Proposition 4.10 give the validation inequalities.
function connection_newton_bound(inverse, reference, initial_data, fixed, numerical, tail,
    integrals, forcing_squared, inherited_squared, green_error; radius)

    initial = initial_data.initial
    boundary = initial_data.boundary
    initial_residual = initial_data.residual
    components = shortened_inverse_components(inverse, boundary)

    # First form hⱼ = ⟨ηⱼ(0),v₀⟩ + ∫e^(−λⱼt)⟨ηⱼ,f⟩ for the polynomial datum.
    # The cancellation in these two rows is retained in θ = M⁻¹h.
    h = interval.(Float64, initial["centers"][1:2, 3]) + integrals
    M⁻¹ = LinearOperator(interval.(Float64, inverse["inverse"]))
    θ = coefficients(M⁻¹ * Sequence(h))

    # Compare the signed parameter correction with that used in the Green approximation.
    theta_difference = abs.(θ - fixed["theta"])
    initial_error = initial_green_error(interval.(Float64, initial["centers"][:, 3]) -
        interval.(numerical["f_green"].nodes[1, :]), reference)

    # At the saved θ, bound the change in the two Green columns p and q.
    p_norm = initial_green_error(fixed["initial_P"], reference)
    parameter_error = abs(fixed["theta"][1]) * (inverse["p_norm"] + p_norm) +
        abs(fixed["theta"][2]) * (inverse["q_norm"] + fixed["b_norm"])
    if !isguaranteed(parameter_error)
        error("The change in the fixed parameter pairings has no guaranteed enclosure.")
    end

    # Start from the weighted norm of the saved Green profile and add the verified errors.
    S = interval(Float64, fixed["approximation_bound"] + parameter_error) + green_error + initial_error
    S += interval(Float64, inverse["p_norm"]) * theta_difference[1] + interval(Float64, inverse["q_norm"]) * theta_difference[2]

    # Evaluate the polynomial Newton correction with the combined initial trace.
    V = initial_newton_norm(initial_residual, boundary, θ)
    # Only θ₂ enters f − b θ₂. forcing_squared sums the disjoint finite-cell integrals.
    forcing = sqrt(forcing_squared) + interval(Float64, inverse["b_L2"]) * abs(θ[2])
    polynomial = inverse_data_bound(S, V, forcing, abs.(θ), inverse)

    # Apply the separate inverse bounds to the inherited errors.
    inherited_initial = interval(Float64, components.initial.bound * initial_residual["inherited_error"])
    inherited_forcing = interval(Float64, components.forcing.bound) * sqrt(inherited_squared)
    # Multiplying the tail and endpoint residual bound by K_F gives their contribution to Y.
    additional_forcing = interval(Float64, inverse["bounds"].KF * tail.total_weighted_L2)

    #### Newton bound Y

    Y = polynomial.bound + inherited_initial + inherited_forcing + additional_forcing
    Z_2 = inverse["bounds"].Z2

    #### Radii polynomial and contraction

    radii_polynomial = Y + Z_2 * radius^2 / I"2" - radius
    contraction = Z_2 * radius
    radius_limit = inverse["radius_limit"]
    # C_F was bounded on the departure ball of radius radius_limit, so the tested r must lie within it.
    bounds = (S, V, forcing, Y, Z_2, radius, radius_limit, radii_polynomial, contraction)
    if !all(x -> isguaranteed(x) && iscommon(x), bounds)
        error("The Newton bound and radius tests require finite, nonempty, guaranteed intervals.")
    end
    closed = 0 < inf(radius) <= sup(radius) <= inf(radius_limit) &&
        sup(radii_polynomial) < 0 && sup(contraction) < 1
    if !closed
        error("At r = $radius the proof needs p(r) < 0, Z₂r < 1 and 0 < r ≤ $radius_limit. Found p(r) = $radii_polynomial and Z₂r = $contraction.")
    end

    return (; Y, Z2 = Z_2, radius, radii_polynomial, contraction, polynomial,
        inherited_initial, inherited_forcing, additional_forcing, green_error,
        parameter_error, theta = θ, existence_proved = closed)
end


############ Energy estimate for prescribed data ############

# For prescribed (v₀,f), S bounds ‖Q𝒮(v₀,f)‖ and V bounds ‖𝒱(v₀,f)‖₀.
# The data enter q₀ and q₁, while q₂ comes from the inverse estimate (Lemma 4.8).
function inverse_data_bound(S, V, forcing, θ, certificate)

    if !(length(θ) == 2) ||
       !(all(x -> isguaranteed(x) && iscommon(x) && inf(x) >= 0, vcat([S, V, forcing], θ)))
        error("The energy estimate requires two parameter bounds and nonnegative, guaranteed norms S, V and forcing.")
    end
    bounds = certificate["bounds"]
    if !(isguaranteed(bounds.margin) && iscommon(bounds.margin) && inf(bounds.margin) > 0)
        error("The prescribed-data inverse needs c_conn − α/2 − q₂ > 0. Found $(bounds.margin).")
    end

    # The larger root of (c_conn−α/2−q₂)x² − q₁x − q₀ = 0 bounds ‖w‖_{L²_α H¹}.
    q₀ = S^2 + V^2 / I"2"
    q₁ = forcing + I"2" * bounds.R * S + bounds.C0 * V
    x = (q₁ + sqrt(q₁^2 + I"4" * bounds.margin * q₀)) / (I"2" * bounds.margin)

    # Recover the time derivative and the two parameter corrections.
    derivative = forcing + (certificate["jacobian_bound"] + bounds.bT2) * x
    parameter = sum(θ) + sum(certificate["parameter"]) * x
    result = parameter + hypot(x, derivative)
    if !isguaranteed(result)
        error("The prescribed Newton correction has no guaranteed enclosure.")
    end

    return (; bound = result, x, derivative, parameter, q0 = q₀, q1 = q₁)
end


# H⁰ norm of the initial Newton data after combining the two parameter corrections.
# Combine coefficient vectors before taking norms to retain cancellation.
function initial_newton_norm(residual, boundary, θ)

    K = maximum((residual["K"], boundary["departure_K"], boundary["gamma_K"]))
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(K)))
    values = zeros(Interval{Float64}, length(positions))

    # 𝒱(v₀,f) = v₀ + ∂₁P θ₁ − γ̇ θ₂. Sum these three signed vectors mode by mode.
    for (profile, order, multiplier) in ((residual["v0_center"], residual["K"], I"1"),
        (boundary["departure_profile"], boundary["departure_K"], θ[1]),
        (boundary["gamma_profile"], boundary["gamma_K"], -θ[2]))
        C = coefficients(profile)
        if !all(isreal, C)
            error("The initial trace must have real Fourier coefficients in the stored spatial basis.")
        end
        add_spatial_field!(values, interval.(Float64, real.(C)), order, positions, multiplier)
    end

    # Parseval gives the H⁰ norm. Add the two validated trace errors.
    result = sqrt(I"2" * sum(abs2, values))
    result += abs(θ[1]) * interval(Float64, boundary["departure_error"])
    result += abs(θ[2]) * interval(Float64, boundary["gamma_error"])
    if !isguaranteed(result)
        error("The corrected initial trace has no guaranteed norm enclosure.")
    end

    return result
end


# Separate inverse bounds for initial-data errors and forcing errors of the refined connection.
function shortened_inverse_components(inverse, boundary)

    initial_rows = inverse["parameter_rows"].initial
    forcing_rows = inverse["parameter_rows"].forcing
    departure = boundary["departure_norm"]
    gamma = boundary["gamma_norm"]
    b = inverse["b_L2"]

    # With f=0 the datum enters the trace directly. With v₀=0 it enters the forcing directly.
    # These are the two unit contributions in the following bounds.
    initial = inverse_data_bound(inverse["S_initial"],
        I"1" + departure * initial_rows[1] + gamma * initial_rows[2],
        b * initial_rows[2], initial_rows, inverse)
    forcing = inverse_data_bound(inverse["S_forcing"],
        departure * forcing_rows[1] + gamma * forcing_rows[2],
        I"1" + b * forcing_rows[2], forcing_rows, inverse)

    # For general unit data the same formula must recover K_F.
    rows = inverse["parameter_rows"].rows
    general = inverse_data_bound(inverse["bounds"].S, inverse["bounds"].KV,
        I"1" + b * rows[2], rows, inverse)
    if !(abs(sup(general.bound) / sup(inverse["bounds"].KF) - 1) < 1e-12)
        error("The general inverse and K_F must agree within relative error 1e−12. Found $(general.bound) and $(inverse["bounds"].KF).")
    end

    return (; initial, forcing)
end


# Weighted observation bound for an error in the stable initial Green coefficients.
function initial_green_error(values, reference)

    if !all(isguaranteed, values)
        error("The stable initial Green coefficients lack guaranteed enclosures.")
    end
    result = I"0"
    join_time = sum(reference["widths"])

    # Stable initial data propagate forward with exponential decay β.
    for (k, block) in enumerate(reference["groups"])
        first(block) <= 2 && continue
        β = reference["beta"][k]
        if !(inf(β) > 0)
            error("The initial Green integral requires β > 0. Found $β in block $k.")
        end
        integral = I"0"
        for i in eachindex(reference["widths"])
            integral += reference["Q"][i, k]^2 * exp(-I"2" * β * reference["left_times"][i]) *
                (-expm1(-I"2" * β * reference["widths"][i])) / (I"2" * β)
        end

        # On the infinite interval the squared kernel integrates to 1/(2β).
        integral += reference["Q_tail"][k]^2 * exp(-I"2" * β * join_time) / (I"2" * β)
        result += sqrt(sum(abs2, values[block])) * sqrt(integral)
    end
    if !isguaranteed(result)
        error("The initial Green error has no guaranteed enclosure.")
    end

    return result
end
