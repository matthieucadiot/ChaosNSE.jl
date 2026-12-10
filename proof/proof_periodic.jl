if !isdefined(@__MODULE__, :spatial_modes)
    include("list_functions.jl")
end

include("compute_periodic_coercivity.jl")
include("compute_periodic_bounds.jl")
include("list_functions_refinement.jl")


# Recompute the orbit certificate, then validate the saved correction with the same inverse.
# Save the refined radius, frequency enclosure, and uniform error for subsequent stages.
function proof_periodic_orbit()

    #### The reference orbit and the periodic observations

    directory = joinpath(@__DIR__, "..", "data")
    center_sha256 = check_proof_centers(directory; include_next = true)
    parameters = load(joinpath(directory, "parameters.jld2"), "periodic_orbit")
    λ̄ = unstable_rate(load(joinpath(directory, "floquet_pair.jld2"), "lambda"))
    reference = load(joinpath(directory, "periodic_reference.jld2"))
    reference["rates"] = rates_at_unstable_center(reference["rates"], λ̄)

    # At the reference orbit, the 15 adjoints give ⟨J_ref v,v⟩ + ∑ⱼ|⟨ψ̄ⱼ,v⟩|² ≥ c‖v‖₁².
    # Their defects rⱼ enter the bound for the inverse.
    energy = periodic_coercivity(reference, parameters.c;
        output = joinpath(directory, "periodic_coercivity.jld2"))
    adjoints = periodic_adjoint_bounds(reference)

    #### Transfer of coercivity from the reference orbit to Γ̄

    data = load(joinpath(directory, "periodic_orbit.jld2"))
    data["rates"] = rates_at_unstable_center(data["rates"], λ̄)
    check_input_symmetries(data)
    # The residual uses the larger orbit polynomial. Transfer c by subtracting C_B ‖Γ̄−Γ_ref‖_X.
    transferred = transfer_candidate_estimates(data, reference, energy.c, adjoints)
    reference = nothing
    GC.gc()

    #### Fourier coefficients of the periodic residual

    # The 128-bit convolution starts from point coefficients of Γ̄ and Ω̄.
    K, M = data["K"], data["M"]
    residual = let
        Γ = positive_coefficients(data["Gamma"], M)
        if !(all(isthin, Γ) && isthin(data["Omega"]))
            error("The Fourier coefficients of Γ̄ and the frequency Ω̄ must be point intervals.")
        end
        Γ = mid.(Γ)
        Ω̄ = mid(data["Omega"])
        product = fourier_transport(Γ, K, Γ, K; symmetric = false)

        # Keep |k|∞ ≤ K_f and |n| ≤ M_f. The remaining modes enter norm_outside in L²H⁻¹.
        K_f, M_f = K + 16, M + 30
        f = fourier_residual(Γ, K, Ω̄, product; retained_K = K_f, retained_M = M_f, forcing = true)
        Dict("residual" => polynomial_sequence(f.residual, K_f),
            "norm_residual" => f.norm_residual, "norm_outside" => f.norm_outside,
            "retained_K" => K_f, "retained_M" => M_f)
    end

    #### Existence of the periodic orbit (Proposition 2.12)

    adjoints = transferred.adjoints

    # The product norm gives |Ω̃−Ω̄| + ‖Γ̃−Γ̄‖_X ≤ e_Γ.
    e_Γ = I"1.213e-24"
    bounds = close_periodic_bounds(data, adjoints, residual, transferred.c; radius = e_Γ)

    # A Neumann series gives the inverse at (Ω̃,Γ̃) from K at (Ω̄,Γ̄).
    Ω = interval(BigFloat, data["Omega"], bounds.radius; format = :midpoint)
    inverse = bounds.K / (I"1" - bounds.contraction)
    if !(iscommon(Ω) && inf(Ω) > 0 && iscommon(inverse) && isguaranteed(inverse))
        error("The periodic inverse requires Ω > 0 and a guaranteed inverse bound. Ω = $Ω, K = $inverse.")
    end

    #### Sharper enclosure using the saved Newton correction

    # The numerical correction d approximates −DG⁻¹G. Impose ℓ(d_Γ) = 0 and compute G + DG d.
    correction = load(joinpath(directory, "periodic_correction.jld2"))
    defect = periodic_linear_defect(data, residual, correction, bounds.CB)

    # Keep cancellation in the low Fourier modes of the corrected residual.
    projection = periodic_residual_projection(data, correction, bounds.CB, defect.correction_X)
    defect = replace_periodic_projection(defect, projection)
    # Adding ‖d‖ to the error about d gives a tighter radius about the original (Ω̄,Γ̄).
    refined = periodic_correction_bounds(defect, data, adjoints, bounds)

    # The time trace bounds sup_τ ‖Γ̃(τ)−Γ̄(τ)‖₀. The physical orbit is γ(t) = Γ̃(Ω̃t).
    uniform = periodic_uniform_error(refined, bounds, adjoints, data["Omega"])
    if !(iscommon(refined.frequency) && isguaranteed(refined.frequency) && inf(refined.frequency) > 0)
        error("The corrected frequency must be strictly positive. Ω = $(refined.frequency).")
    end
    period = interval(big(2)) * interval(BigFloat, pi) / refined.frequency

    result = Dict("bounds" => bounds, "adjoints" => adjoints, "residual" => residual, "energy" => energy,
        "refined" => refined, "uniform_error" => uniform, "frequency_enclosure" => refined.frequency,
        "period_enclosure" => period, "exact_inverse_bound" => inverse, "unstable_rate" => λ̄,
        "center_sha256" => center_sha256, "existence_proved" => true)
    check_proof_centers(directory, result)
    jldsave(joinpath(directory, "bounds_periodic.jld2"); result)
    println("Periodic orbit validated at e_Γ = ", e_Γ)
    println("Radius after correction = ", refined.radius, ", uniform error = ", uniform)

    return result
end


if abspath(PROGRAM_FILE) == @__FILE__
    proof_periodic_orbit()
end
