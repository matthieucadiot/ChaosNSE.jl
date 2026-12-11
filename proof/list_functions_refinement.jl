############ Newton correction on the phase hyperplane ############

# For the saved v, form d_Γ = v − ℓ(v)∂τΓ̄/ℓ(∂τΓ̄), so ℓ(d_Γ) = 0.
function periodic_phase_projection(delta, K, Γ, gamma_K, psi, psi_K)

    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(K)))
    M_ψ = size(psi, 1) - 1
    # The row for ℓ includes ±k and both signs of each nonzero temporal mode.
    weights = fill(I"4", M_ψ + 1)
    weights[1] = I"2"
    phase = LinearOperator(adjoint(vec(weights .* psi)))
    v = truncate_coefficients(delta, K, psi_K, M_ψ)
    tangent = time_derivative(truncate_coefficients(Γ, gamma_K, psi_K, M_ψ))
    numerator = real(only(coefficients(phase * Sequence(vec(v)))))
    denominator = real(only(coefficients(phase * Sequence(vec(tangent)))))
    if !(isguaranteed(numerator) && isguaranteed(denominator) && inf(abs(denominator)) > 0)
        error("The phase correction needs ℓ(∂τΓ̄) separated from zero. Numerator = $numerator, denominator = $denominator.")
    end
    translation = numerator / denominator
    result = copy(delta)
    derivative = fourier_derivative_factors(size(Γ, 1) - 1, 1, one(real(Γ[1])))
    for (j, k) in enumerate(spatial_modes(gamma_K))
        @views result[1:size(Γ, 1), positions[k]] .-= translation .* (derivative .* Γ[:, j])
    end
    all(isguaranteed, result) || error("The phase-projected correction has Fourier coefficients without a guarantee.")

    return (; coefficients = result, translation, numerator, denominator)
end


# Compute the residual left after the saved correction is inserted in the linearized equation.
function periodic_linear_defect(input, saved, correction, C_B; core_K = 80, core_M = 120)

    M = correction["M"]
    K = correction["K"]
    Γ = positive_coefficients(input["Gamma"], input["M"])
    delta = positive_coefficients(correction["correction"], M)
    psi = positive_coefficients(input["observations"][1], input["observation_M"])
    projected = periodic_phase_projection(delta, K, Γ, input["K"], psi, input["observation_K"])
    D = interval.(Float64, projected.coefficients)
    G = interval.(Float64, Γ)
    frequency_correction = interval(Float64, correction["frequency_correction"])
    correction_X = graph_norm(D, K, input["xi"])
    correction_norm = correction_X + abs(frequency_correction)
    # Sum over ±n for each spatial mode, then take the H⁰ norm over ±k.
    correction_uniform = rigorous_supremum_norm(D, K, 0)

    # Bound B(Γ_rem,d_Γ) + B(d_Γ,Γ_rem) by 2 C_B ‖Γ_rem‖_X ‖d_Γ‖_X in 𝒴.
    core = truncate_coefficients(G, input["K"], core_K, core_M)
    remainder = discarded_profile(G, input["K"], core_K, core_M)
    gamma_remainder = graph_norm(remainder, input["K"], input["xi"])
    discarded_transport = I"2" * C_B * gamma_remainder * correction_X
    translation = projected.translation
    correction = nothing
    projected = nothing
    delta = nothing
    Γ = nothing
    remainder = nothing
    psi = nothing
    GC.gc()
    println("Projected correction norm: ", correction_norm)
    println("Discarded periodic transport bound: ", discarded_transport)
    flush(stdout)

    # Start DG d with B(Γ_core,d_Γ) + B(d_Γ,Γ_core), then add Ω̄∂τd_Γ − νΔd_Γ.
    product = floating_fourier_transport(core, core_K, D, K)
    R = product.coefficients
    output_K = product.K
    output_M = product.M
    transform_error = product.error_L2
    product = nothing
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(output_K)))
    Ω = interval(Float64, input["Omega"])
    ν = I"19" / I"500"
    D = diagonal_profile(D, K, Ω, ν, I"0")
    for (j, k) in enumerate(spatial_modes(K))
        @views R[1:M + 1, positions[k]] .+= D[:, j]
    end
    # The frequency correction acts on the full tangent ∂τΓ̄.
    derivative = fourier_derivative_factors(input["M"], 1, frequency_correction)
    for (j, k) in enumerate(spatial_modes(input["K"]))
        @views R[1:size(G, 1), positions[k]] .+= derivative .* G[:, j]
    end

    # Add the original residual before taking the L²H⁻¹ norm.
    F = positive_coefficients(saved["residual"], saved["retained_M"])
    for (j, k) in enumerate(spatial_modes(saved["retained_K"]))
        R[1:size(F, 1), positions[k]] += F[:, j]
    end
    # For a real, spatially even profile the time mean of each spatial mode is real.
    R[1, :] = real.(R[1, :])
    all(isguaranteed, R) || error("The corrected linear defect has Fourier coefficients without a guarantee.")
    polynomial_norm = rigorous_time_space_norm(R, output_K, -1)
    outside_norm = interval(Float64, saved["norm_outside"])
    residual = Dict("residual" => polynomial_sequence(R, output_K),
        "retained_K" => output_K, "retained_M" => output_M,
        "norm_residual" => polynomial_norm + outside_norm, "norm_outside" => outside_norm)
    # norm_outside still refers to the original residual rectangle, which sets the first omitted time frequency.
    residual["outside_K"] = saved["retained_K"]
    residual["outside_M"] = saved["retained_M"]
    extra_error = transform_error + discarded_transport
    println("Linear defect polynomial: ", polynomial_norm, "; old outside residual: ", outside_norm)
    println("DFT error: ", transform_error, "; total additional error: ", extra_error)
    flush(stdout)
    D = nothing
    G = nothing
    F = nothing
    R = nothing
    saved = nothing
    GC.gc()
    return (; residual, correction_norm, correction_X, correction_uniform, translation, frequency_correction,
        polynomial_norm, outside_norm, transform_error, discarded_transport, extra_error,
        core_K, core_M)
end


############ Projection of the corrected residual at 128 bits ############

# Recompute the small retained residual after correction, preserving cancellation.
function periodic_residual_projection(input, correction, C_B, correction_X; retained_K = 32, retained_M = 128)

    K, M = correction["K"], correction["M"]
    Γ = positive_coefficients(input["Gamma"], input["M"])
    delta = positive_coefficients(correction["correction"], M)
    psi = positive_coefficients(input["observations"][1], input["observation_M"])
    projected = periodic_phase_projection(delta, K, Γ, input["K"], psi, input["observation_K"])
    # H represents Γ̄ plus the correction satisfying the phase condition.
    H = projected.coefficients
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(K)))
    for (j, k) in enumerate(spatial_modes(input["K"]))
        H[1:size(Γ, 1), positions[k]] += Γ[:, j]
    end
    Ω = input["Omega"] + correction["frequency_correction"]
    ν = interval(big(19)) / interval(big(500))
    ξ = interval(Float64, input["xi"])
    # G(x̄+d) differs from G(x̄)+DG(x̄)d by B(d_Γ,d_Γ) + d_Ω ∂τd_Γ. Enclose these two terms separately.
    nonlinear_error = C_B * correction_X^2
    nonlinear_error += interval(Float64, abs(correction["frequency_correction"])) * correction_X / ξ
    input = nothing
    correction = nothing
    Γ = nothing
    delta = nothing
    psi = nothing
    projected = nothing
    GC.gc()

    # The packed DFT grid separates the retained modes of B(H,H) from their aliases.
    if !(all(isguaranteed, H) && all(isreal, @view H[1, :]))
        error("The corrected orbit requires guaranteed Fourier coefficients and a real temporal mean.")
    end
    product = fourier_transport(H, K, H, K; symmetric = false, retained_K, retained_M,
        normwise_inverse = true)
    R = zeros(Complex{Interval{BigFloat}}, retained_M + 1, length(spatial_modes(retained_K)))
    temporal = imag.(fourier_derivative_factors(retained_M, 1, Ω))
    laplacian = real.(spatial_fourier_diagonal(Laplacian(), retained_K))
    for (j, (kx, ky)) in enumerate(spatial_modes(retained_K))
        column = get(positions, (kx, ky), 0)
        for n in mod(kx, 2):2:retained_M
            parity, index = packed_index(kx, ky, n, product.shape)
            value = parity == 1 ? product.even[index] : product.odd[index]
            R[n + 1, j] = interval(BigFloat, value)

            # Add the linear term on the support of H before rounding the residual to Float64.
            if column != 0 && n <= M
                multiplier = complex(-ν * interval(big(laplacian[j])), temporal[n + 1])
                R[n + 1, j] += multiplier * H[n + 1, column]
            end
        end
        if kx == 0 && ky == 4
            R[1, j] += interval(big(2))
        end
    end
    R[1, :] = real.(R[1, :])
    if !(all(iscommon, R) && all(isguaranteed, R) && isguaranteed(nonlinear_error))
        error("The retained Fourier coefficients of the corrected residual need finite, guaranteed enclosures.")
    end
    # Charge the norm error once when combining this projection with the linear defect.
    return (; residual = polynomial_sequence(interval.(Float64, R), retained_K),
        retained_K, retained_M, nonlinear_error, transform_error = product.transform_error)
end


# Replace the retained residual contribution by its sharper enclosure.
# Keep the previously bounded coefficients outside the projection.
function replace_periodic_projection(data, projection)

    residual = copy(data.residual)
    M = residual["retained_M"]
    K = residual["retained_K"]
    R = positive_coefficients(residual["residual"], M)
    P = positive_coefficients(projection.residual, projection.retained_M)
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(K)))

    for (j, k) in enumerate(spatial_modes(projection.retained_K))
        R[1:projection.retained_M + 1, positions[k]] = P[:, j]
    end

    polynomial_norm = rigorous_time_space_norm(R, K, -1)
    residual["residual"] = polynomial_sequence(R, K)
    residual["norm_residual"] = polynomial_norm + data.outside_norm
    # Passing from the projected G(x̄+d) to the linear defect costs the quadratic and DFT error bounds.
    extra_error = data.extra_error + projection.nonlinear_error + projection.transform_error

    return merge(data, (; residual, polynomial_norm, extra_error))
end


############ Refined radius, frequency and uniform orbit error ############

# Validate the corrected approximation using the existing inverse and the linear defect.
function periodic_correction_bounds(data, input, adjoints, old)

    (; residual, correction_norm, correction_X, translation, frequency_correction,
        polynomial_norm, outside_norm, transform_error, discarded_transport, extra_error,
        core_K, core_M) = data
    linear = close_periodic_bounds(input, adjoints, residual, old.c; radius = nothing)
    # linear.Y bounds DG⁻¹ applied to the known defect. K covers the remaining transform and transport errors.
    defect_bound = linear.Y + old.K * extra_error
    nonlinear_error = old.Z2 * old.radius^2 / I"2"
    error_about_correction = defect_bound + nonlinear_error
    # If e is the exact displacement, the preceding terms bound ‖e−d‖. Adding ‖d‖ gives a bound on ‖e‖.
    radius = correction_norm + error_about_correction

    # Use the scalar inverse bound K_Ω for the correction to Ω.
    frequency_error = abs(frequency_correction) + linear.frequency_correction + old.KOmega * extra_error +
        old.KOmega * old.Cnl * old.radius^2 / I"2"
    bounds = (defect_bound, nonlinear_error, error_about_correction, radius, frequency_error)
    if !(all(iscommon, bounds) && all(isguaranteed, bounds) && inf(radius) >= 0 && sup(radius) < sup(old.radius))
        error("The corrected radius $radius must be smaller than the original radius $(old.radius).")
    end
    frequency = interval(BigFloat, input["Omega"], frequency_error; format = :midpoint)
    uniform_bounds = (;)
    if hasproperty(data, :correction_uniform)
        ξ = interval(Float64, input["xi"])
        C_t = time_trace_constant(ξ)
        uniform_error = data.correction_uniform + C_t * error_about_correction
        isguaranteed(uniform_error) || error("The uniform orbit bound after the Newton correction has no guarantee.")
        uniform_bounds = (; correction_uniform = data.correction_uniform, uniform_error)
    end

    return (; radius, frequency, frequency_error, correction_norm, correction_X, translation,
        uniform_bounds..., defect_bound, nonlinear_error, error_about_correction, polynomial_norm,
        outside_norm, transform_error, discarded_transport, extra_error, core_K, core_M, linear)
end


# Convert the refined periodic enclosure into a uniform-in-time error using the equation.
function periodic_uniform_error(data, old, adjoints, Ω)

    linear = data.linear
    extra = data.extra_error + old.Cnl * old.radius^2 / I"2"
    r_0 = adjoints["residual_L2"][1]
    L2 = linear.x_f + old.KL2 * extra
    f = linear.f_norm + abs(linear.ell_f / linear.phase) * linear.Gamma_t_norm
    derivative = (f + (linear.CJ + r_0 * linear.Gamma_t_norm / abs(linear.phase)) * linear.x_f) / Ω
    derivative += (I"1" + old.CJ * old.KL2 + old.Gamma_t_norm * old.KOmega) / Ω * extra
    # Balance the bounds on h and ∂τh in the time trace estimate.
    if !(inf(L2) > 0 && inf(derivative) > 0)
        error("The trace weight needs positive norm bounds. L²H¹ bound = $L2, derivative bound = $derivative.")
    end
    ξ = interval(sup(L2) / sup(derivative))
    C_t = time_trace_constant(ξ)
    # The trace estimate bounds the error left after d; correction_uniform adds back d_Γ itself.
    uniform_error = data.correction_uniform + C_t * hypot(L2, ξ * derivative)
    if !(iscommon(uniform_error) && isguaranteed(uniform_error))
        error("The uniform orbit error must be a finite nonempty enclosure. Computed $uniform_error.")
    end

    return uniform_error
end
