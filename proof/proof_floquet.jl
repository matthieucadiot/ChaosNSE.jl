if !isdefined(@__MODULE__, :spatial_modes)
    include("list_functions.jl")
end


# Validate the Floquet pair and certify the nonstable index using the orbit's energy estimate.
function proof_floquet_pair(periodic_certificate = nothing)

    #### The numerical Floquet pair and the periodic orbit

    directory = joinpath(@__DIR__, "..", "data")
    if isnothing(periodic_certificate)
        periodic_certificate = load(joinpath(directory, "bounds_periodic.jld2"), "result")
    end
    if !periodic_certificate["existence_proved"]
        error("The Floquet proof requires the periodic orbit certificate.")
    end
    center_sha256 = check_proof_centers(directory, periodic_certificate; include_next = true)
    periodic = load(joinpath(directory, "periodic_orbit.jld2"))
    data = load(joinpath(directory, "floquet_pair.jld2"))
    λ̄ = unstable_rate(data["lambda"])
    check_unstable_center(periodic_certificate, λ̄)
    periodic["rates"] = rates_at_unstable_center(periodic["rates"], λ̄)
    parameters = load(joinpath(directory, "parameters.jld2"), "floquet_pair")

    #### The bordered inverse and the residual of (λ̄₋₁,V̄)

    # The bordered equation determines the exponent correction θ and a profile w with ℓ₋₁(w) = 0.
    # K̄_V bounds its inverse at the numerical orbit and K_V includes the change to the exact orbit.
    inverse = bundle_inverse_bounds(periodic, data, periodic_certificate)

    residual = let
        Γ = positive_coefficients(periodic["Gamma"], periodic["M"])
        V = positive_coefficients(data["V"], data["M"])
        # Form B(Γ̄,V̄) + B(V̄,Γ̄) from the point coefficients of the two profiles.
        for C in (Γ, V)
            if !(all(isguaranteed, C) && all(isthin, C))
                error("The Floquet residual requires guaranteed point coefficients for Γ̄ and V̄.")
            end
        end
        if !(isguaranteed(periodic["Omega"]) && isthin(periodic["Omega"]))
            error("The numerical frequency Ω̄ must be a guaranteed point interval.")
        end
        V = mid.(V)
        product = fourier_transport(mid.(Γ), periodic["K"], V, data["K"];
            character_B = data["character"])
        # Keep |k|∞ ≤ K and |n| ≤ M in f̄. The remaining modes enter norm_outside in L²H⁻¹.
        K = data["K"] + 16
        M = data["M"] + 30
        polynomial = fourier_residual(V, data["K"], mid(periodic["Omega"]), product;
            retained_K = K, retained_M = M, shift = mid(data["lambda"]))

        Dict("residual" => polynomial_sequence(polynomial.residual, K),
            "norm_residual" => polynomial.norm_residual, "norm_outside" => polynomial.norm_outside,
            "retained_K" => K, "retained_M" => M)
    end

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

    count_data = load(joinpath(directory, "floquet_count.jld2"))
    defects = floquet_adjoint_bounds(periodic, count_data, periodic_certificate)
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

    # κ = c − α/2 − defect must be positive. The two counted directions are γ̇ and Ṽ.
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
    check_proof_centers(directory, periodic_certificate, result)
    jldsave(joinpath(directory, "bounds_floquet.jld2"); result)
    println("Floquet inverse Neumann defect: ", inverse.neumann_defect)
    println("Floquet pair validated at e_V = ", e_V, ", with radius ", bounds.radius)
    println("Floquet index margin: ", index.margin)

    return result
end


if abspath(PROGRAM_FILE) == @__FILE__
    proof_floquet_pair()
end
