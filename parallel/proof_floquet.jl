# Compute the signed residual of the Floquet pair before taking its norm.
function floquet_residual(periodic, data)

    Γ = positive_coefficients(periodic["Gamma"], periodic["M"])
    V = positive_coefficients(data["V"], data["M"])

    # Γ̄, V̄ and Ω̄ are point intervals. Their midpoints give the same numerical pair.
    for C in (Γ, V)
        if !(all(isguaranteed, C) && all(isthin, C))
            error("The Floquet residual requires guaranteed point coefficients for Γ̄ and V̄.")
        end
    end
    if !(isguaranteed(periodic["Omega"]) && isthin(periodic["Omega"]))
        error("The numerical frequency Ω̄ must be a guaranteed point interval.")
    end

    # Compute B(Γ̄,V̄) + B(V̄,Γ̄). The linear terms are added in fourier_residual.
    V = mid.(V)
    product = fourier_transport(mid.(Γ), periodic["K"], V, data["K"];
        character_B = data["character"])
    # Keep f̄ on |k|∞ ≤ K, |n| ≤ M. norm_outside bounds the other modes in L²H⁻¹.
    K = data["K"] + 16
    M = data["M"] + 30
    polynomial = fourier_residual(V, data["K"], mid(periodic["Omega"]), product;
        retained_K = K, retained_M = M, shift = mid(data["lambda"]))

    return Dict("residual" => polynomial_sequence(polynomial.residual, K),
        "norm_residual" => polynomial.norm_residual, "norm_outside" => polynomial.norm_outside,
        "retained_K" => K, "retained_M" => M)
end


# The numerical neutral profile uses a larger Fourier rectangle than the other fourteen.
# One set of orbit transforms for each rectangle is shared by its adjoint rows.
function parallel_floquet_observations(input_dir, work_dir, periodic, bundle, certificate)

    #### Fourier truncation of the orbit

    data = load(joinpath(input_dir, "floquet_count.jld2"))
    K = periodic["K"]
    M = periodic["M"]
    Γ = positive_coefficients(periodic["Gamma"], M)
    core = ComplexF64.(mid.(truncate_coefficients(Γ, K, 48, 80)))
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(48)))
    remainder = I"0"

    # Sum the coefficient errors of Γ̄ on and outside the (48,80) rectangle.
    # For n > 0 the conjugate mode −n contributes the same error.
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

    #### Change of neutral adjoint

    K_ψ = periodic["observation_K"]
    M_ψ = periodic["observation_M"]
    original_fields = [positive_coefficients(field, M_ψ) for field in periodic["observations"]]
    new_M = data["M"]
    neutral = real_profile_coefficients(data["neutral"], data["K"], new_M, 0)

    # Compare the two neutral profiles on the larger Fourier rectangle.
    difference = copy(neutral)
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(data["K"])))

    for (j, k) in enumerate(spatial_modes(K_ψ))
        difference[1:M_ψ + 1, positions[k]] -= original_fields[1][:, j]
    end

    difference_norm = rigorous_supremum_norm(difference, data["K"], -1)
    println("Neutral adjoint change in uniform Hminus1: ", difference_norm)
    flush(stdout)

    neutral_products = prepare_adjoint_products(core, 48, data["K"], new_M)
    other_products = prepare_adjoint_products(core, 48, K_ψ, M_ψ)

    #### Bordered inverse and adjoint defects ρⱼ

    # Job 0 bounds the inverse. Jobs 1 to 15 bound the defects, with the neutral row first.
    # Memory estimates in GiB for the inverse, the neutral row and the other rows.
    estimates = [2; 5; fill(3, 14)]
    values = parallel_map(0:15; gib = j -> estimates[j + 1], label = "Floquet observations") do j
        if j == 0
            return proof_checkpoint(work_dir, "floquet_inverse") do
                bundle_inverse_bounds(periodic, bundle, certificate)
            end
        end
        proof_checkpoint(work_dir, "floquet/adjoints/row_$j") do
            if j == 1
                field = mid.(neutral)
                field_K = data["K"]
                prepared = neutral_products
            else
                field = mid.(original_fields[j])
                field_K = K_ψ
                prepared = other_products
            end

            # Five real exponents are followed by five conjugate pairs a ± ib.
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

            # The orbit and frequency errors multiply ‖ψ̄ⱼ‖₁ and ‖∂τψ̄ⱼ‖₋₁ in the adjoint equation.
            field_interval = interval.(field)
            field_norm = rigorous_supremum_norm(field_interval, field_K, 1)
            derivative_norm = rigorous_supremum_norm(time_derivative(field_interval), field_K, -1)
            orbit_error = e_Γ * upper_bound(max(derivative_norm, mixed_constant * field_norm))
            # ρⱼ bounds the H⁻¹ norm of the defect uniformly in the periodic phase.
            residual_bound = sampled_uniform_norm(R, residual_K) + remainder * field_norm
            residual_bound += frequency_error * derivative_norm + orbit_error
            println(periodic["observation_names"][j], ": uniform defect = ", residual_bound)
            return residual_bound
        end
    end
    # Store each ρⱼ next to the real part of its Floquet exponent.
    ρ = Interval{Float64}[values[j + 1] for j in 1:15]
    real_parts = vcat(periodic["rates"], repeat(periodic["blocks"][:, 1]; inner = 2))
    defects = (; rho = ρ, real_parts, difference_norm, remainder, frequency_error)
    return values[1], defects
end


# Validate the Floquet pair and certify the nonstable index using the orbit's energy estimate.
function parallel_floquet_pair(input_dir, work_dir, periodic_certificate)

    #### The numerical Floquet pair and the periodic orbit

    if !periodic_certificate["existence_proved"]
        error("The Floquet proof requires the periodic orbit certificate.")
    end
    center_sha256 = check_proof_centers(input_dir, periodic_certificate; include_next = true)
    periodic = load(joinpath(input_dir, "periodic_orbit.jld2"))
    data = load(joinpath(input_dir, "floquet_pair.jld2"))
    λ̄ = unstable_rate(data["lambda"])
    check_unstable_center(periodic_certificate, λ̄)
    periodic["rates"] = rates_at_unstable_center(periodic["rates"], λ̄)
    parameters = load(joinpath(input_dir, "parameters.jld2"), "floquet_pair")

    #### The bordered inverse and the residual of (λ̄₋₁,V̄)

    # The full 128-bit transport product occupies most of RAM. Release its scratch before the 15 rows.
    residual = proof_checkpoint(work_dir, "floquet_residual") do
        floquet_residual(periodic, data)
    end
    GC.gc()
    inverse, defects = parallel_floquet_observations(input_dir, work_dir, periodic, data, periodic_certificate)

    bounds = close_bundle_bounds(periodic, data, inverse, residual)

    #### Enclosures of the exponent and the profile

    # The chart uses λ̃₋₁ at every order. Its scalar error gives a tighter interval than the pair radius.
    λ = interval(BigFloat, λ̄, bounds.lambda_error; format = :midpoint)
    # The first Taylor shift 2λ̃₋₁ must lie above the numerical unstable rate λ̄₋₁.
    gap = I"2" * λ - periodic["rates"][2]
    if !(inf(λ) > 0 && inf(gap) > 0)
        error("The Taylor equations require λ₋₁ > 0 and 2λ₋₁ − λ̄₋₁ > 0. λ₋₁ = $λ, gap = $gap.")
    end

    # Check the radii polynomial at the radius of the Floquet pair.
    e_V = I"3.6e-19"
    p = bounds.Y + bounds.Z2 * e_V^2 / I"2" - e_V
    contraction = bounds.Z2 * e_V
    radii_bounds = (bounds.radius, bounds.Y, bounds.Z2, e_V, p, contraction)
    if !(all(iscommon, radii_bounds) && all(isguaranteed, radii_bounds) && 0 < inf(bounds.radius) &&
         sup(bounds.radius) < inf(e_V) && sup(p) < 0 && sup(contraction) < 1)
        error("Floquet validation at e_V = $e_V failed. r = $(bounds.radius), p(e_V) = $p, Z₂ e_V = $contraction.")
    end

    #### Count of the neutral and unstable directions

    α = parameters.α
    ε = parameters.ε
    # Only the neutral profile is replaced for this count. Young’s inequality weights its square by 1+ε.
    weights = fill(I"1", length(defects.rho))
    weights[1] = I"1" + ε
    # Subtract the change in the orbit first, then the H⁻¹ error of the neutral profile.
    c = periodic_certificate["bounds"].c - periodic_certificate["bounds"].CB * periodic_certificate["bounds"].radius
    c -= (I"1" + inv(ε)) * defects.difference_norm^2
    # The first rate is neutral, the second unstable, and every other rate lies below −α.
    stable_rates = maximum(sup(a + α) for a in defects.real_parts[3:end])
    if !(iszero(defects.real_parts[1]) && inf(defects.real_parts[2]) > 0 && stable_rates < 0)
        error("The Floquet rates have the wrong signs. First two = $(defects.real_parts[1:2]), " *
              "maximum stable Re(λⱼ) + α = $stable_rates.")
    end

    # A positive κ makes the shifted energy decrease. Its two possible negative directions
    # are already accounted for by the orbit tangent and the validated unstable profile.
    index = floquet_energy_bounds(c, defects.rho, defects.real_parts, α; weights)
    if !(index.negative_directions == 2 && inf(index.margin) > 0)
        error("Floquet index test failed. Count = $(index.negative_directions), c − α/2 − defect = $(index.margin).")
    end

    # Over one period the unstable multiplier is exp(λ̃₋₁T) and the stable moduli lie below exp(−αT).
    T = periodic_certificate["period_enclosure"]
    stable_multiplier = exp(-interval(BigFloat, α) * T)
    unstable_multiplier = exp(λ * T)
    multipliers = (stable_multiplier, unstable_multiplier)
    if !(all(iscommon, multipliers) && all(isguaranteed, multipliers) &&
         sup(stable_multiplier) < 1 < inf(unstable_multiplier))
        error("The multipliers must lie on opposite sides of one. Stable ≤ $stable_multiplier, unstable ∈ $unstable_multiplier.")
    end

    # The chart uses the exponent interval. The connection also needs the Floquet index count.
    result = Dict("bounds" => bounds, "inverse" => inverse,
        "lambda_enclosure" => λ, "index" => index, "stable_multiplier" => stable_multiplier,
        "unstable_multiplier" => unstable_multiplier, "residual" => residual, "unstable_rate" => λ̄,
        "validation_radius" => e_V, "center_sha256" => center_sha256,
        "existence_proved" => true, "index_proved" => true)
    check_proof_centers(input_dir, periodic_certificate, result)
    save_proof_result(work_dir, "bounds_floquet", result)
    println("Floquet inverse Neumann defect: ", inverse.neumann_defect)
    println("Floquet pair validated at e_V = ", e_V, ", with radius ", bounds.radius)
    println("Floquet index margin: ", index.margin)

    return result
end
