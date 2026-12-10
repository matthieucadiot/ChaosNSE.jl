############ Coercivity of the periodic orbit ############

# Reuse a full cover only after matching its orbit, 15 observations, Schur estimates and target.
function parallel_periodic_cover(reference, c, work_dir, cover)

    prepared = periodic_energy_data(reference, c)
    signature = periodic_energy_signature(prepared, c)
    endpoint = sup(interval(Float64, π))

    if !isnothing(cover)
        previous = load(cover, "energy")
        if previous.signature == signature && previous.complete && iszero(previous.start) &&
           isequal_interval(last(previous.intervals)[2], interval(endpoint))
            check_periodic_energy_input(previous, prepared, c, signature)
            println("Verified the saved periodic cover on [0,π]: ", length(previous.intervals), " cells.")
            return previous
        end
        println("The supplied cover has a different signature or range. Recomputing the half-period.")
    end

    # Each worker takes the next subinterval when it finishes. Neighboring endpoints are identical.
    grid = range(0.0, endpoint; length = 33)
    directory = joinpath(work_dir, "periodic", "cover", signature)
    mkpath(directory)
    parts = parallel_map(1:length(grid) - 1; gib = 2.5, label = "Periodic coercivity") do k
        path = joinpath(directory, "part_$k.jld2")
        cover_periodic_energy(prepared, c; left = grid[k], right = grid[k + 1], output = path, resume = true)
    end
    # Join the cells in phase order and check the two saved endpoint certificates on each cell.
    intervals = vcat([part.intervals for part in parts]...)
    certificates = vcat([part.certificates for part in parts]...)
    if !(all(part -> part.complete && part.signature == signature, parts) &&
         iszero(first(intervals)[1]) && isequal_interval(last(intervals)[2], interval(endpoint)))
        error("The periodic workers did not complete [0,π] with the current inputs.")
    end
    energy = merge(first(parts), (; intervals, certificates, start = first(intervals)[1],
        endpoint = last(intervals)[2], complete = true))
    check_periodic_energy_input(energy, prepared, c, signature)
    return energy
end


############ Defects of the 15 periodic adjoints ############

# The workers share the transforms of Γ̄. Each worker computes the four transforms of its own ψ̄ⱼ.
function parallel_periodic_adjoints(reference, work_dir)

    K = reference["K"]
    M = reference["M"]
    Γ = positive_coefficients(reference["Gamma"], M)
    core = mid.(truncate_coefficients(Γ, K, 48, 80))
    K_ψ = reference["observation_K"]
    M_ψ = reference["observation_M"]
    Ω = mid(reference["Omega"])
    fields = [mid.(positive_coefficients(field, M_ψ)) for field in reference["observations"]]

    # The part of Γ̄ outside (48,80) acts on ψⱼ through its H¹ norm.
    remainder = I"0"
    for (j, (kx, ky)) in enumerate(spatial_modes(K)), n in 0:M
        if max(abs(kx), abs(ky)) > 48 || n > 80
            multiplicity = interval(n == 0 ? 1 : 2)
            remainder += multiplicity * abs(interval(Float64, Γ[n + 1, j]))
        end
    end
    prepared = prepare_adjoint_products(core, 48, K_ψ, M_ψ)
    rows = parallel_map(eachindex(fields); gib = 2.5, label = "Periodic adjoint") do j
        proof_checkpoint(work_dir, "periodic/adjoints/row_$j") do
            if j <= 5
                a, b = mid(reference["rates"][j]), 0.0
                other = fields[j]
            else
                # Multiplication by i couples the real and imaginary rows with opposite signs.
                block = (j - 6) ÷ 2 + 1
                a, b = mid.(reference["blocks"][block, 1:2])
                if iseven(j)
                    other = fields[j + 1]
                else
                    b = -b
                    other = fields[j - 1]
                end
            end
            # R contains the Fourier coefficients of rⱼ for the truncated orbit.
            R, K_r = adjoint_polynomial_residual(fields[j], other, a, b, K_ψ, Ω,
                reference["characters"][j], prepared)
            all(isguaranteed, R) || error("The coefficients of periodic adjoint defect $j lost their guarantee.")
            ψ = interval.(fields[j])
            field_L2 = rigorous_time_space_norm(ψ, K_ψ, 1)
            field_sup = rigorous_supremum_norm(ψ, K_ψ, 1)
            residual_L2 = rigorous_time_space_norm(R, K_r, -1) + remainder * field_L2
            residual_sup = rigorous_supremum_norm(R, K_r, -1) + remainder * field_sup
            return (; field_L2, field_sup, residual_L2, residual_sup)
        end
    end
    return Dict("residual_L2" => [r.residual_L2 for r in rows], "residual_sup" => [r.residual_sup for r in rows],
        "field_L2" => [r.field_L2 for r in rows], "field_sup" => [r.field_sup for r in rows], "remainder" => remainder)
end


############ Newton bounds about the numerical orbit ############

# Enclose the orbit and its frequency. Compute the large transforms in succession to limit memory use.
function parallel_periodic_orbit(input_dir, work_dir; cover = nothing)

    #### Coercivity and adjoint bounds at Γ̄

    centers = check_proof_centers(input_dir; include_next = true)
    λ̄ = unstable_rate(load(joinpath(input_dir, "floquet_pair.jld2"), "lambda"))
    c = load(joinpath(input_dir, "parameters.jld2"), "periodic_orbit").c
    reference = load(joinpath(input_dir, "periodic_reference.jld2"))
    reference["rates"] = rates_at_unstable_center(reference["rates"], λ̄)

    energy = proof_checkpoint(work_dir, "periodic/energy") do
        parallel_periodic_cover(reference, c, work_dir, cover)
    end
    adjoints = proof_checkpoint(work_dir, "periodic/adjoints/reference") do
        parallel_periodic_adjoints(reference, work_dir)
    end
    data = load(joinpath(input_dir, "periodic_orbit.jld2"))
    data["rates"] = rates_at_unstable_center(data["rates"], λ̄)
    check_input_symmetries(data)
    # Subtract C_B ‖Γ̄−Γ_ref‖_X from c and transfer the defects rⱼ to Γ̄.
    transferred = transfer_candidate_estimates(data, reference, energy.c, adjoints)
    reference = nothing
    adjoints = transferred.adjoints
    GC.gc()

    #### Residual and radius of the periodic orbit

    # Keep the Fourier coefficients in (K_f,M_f) and bound the remainder in L²H⁻¹.
    residual = proof_checkpoint(work_dir, "periodic/residual") do
        K, M = data["K"], data["M"]
        Γ = positive_coefficients(data["Gamma"], M)
        if !(all(isthin, Γ) && isthin(data["Omega"]))
            error("The periodic residual requires point coefficients for Γ̄ and Ω̄.")
        end
        Γ = mid.(Γ)
        K_f, M_f = K + 16, M + 30
        product = fourier_transport(Γ, K, Γ, K; symmetric = false)
        f = fourier_residual(Γ, K, mid(data["Omega"]), product; retained_K = K_f, retained_M = M_f, forcing = true)
        return Dict("residual" => polynomial_sequence(f.residual, K_f), "norm_residual" => f.norm_residual,
            "norm_outside" => f.norm_outside, "retained_K" => K_f, "retained_M" => M_f)
    end
    bounds = proof_checkpoint(work_dir, "periodic/base_bounds") do
        close_periodic_bounds(data, adjoints, residual, transferred.c; radius = I"1.213e-24")
    end
    # The product norm bounds the frequency error by e_Γ. The Neumann estimate gives the inverse at Γ̃.
    Ω = interval(BigFloat, data["Omega"], bounds.radius; format = :midpoint)
    inverse = bounds.K / (I"1" - bounds.contraction)
    if !(iscommon(Ω) && inf(Ω) > 0 && iscommon(inverse) && isguaranteed(inverse))
        error("The periodic inverse requires a positive frequency and a guaranteed Neumann bound.")
    end

    #### Refinement with the Newton correction

    # Impose ℓ(d_Γ) = 0 and compute the remaining defect G + DG d.
    correction = load(joinpath(input_dir, "periodic_correction.jld2"))
    defect = proof_checkpoint(work_dir, "periodic/linear_defect") do
        periodic_linear_defect(data, residual, correction, bounds.CB)
    end
    # Recompute the low Fourier coefficients at 128 bits to retain their cancellation.
    projection = proof_checkpoint(work_dir, "periodic/projection") do
        periodic_residual_projection(data, correction, bounds.CB, defect.correction_X)
    end
    correction = nothing
    defect = replace_periodic_projection(defect, projection)
    refined = periodic_correction_bounds(defect, data, adjoints, bounds)
    uniform = periodic_uniform_error(refined, bounds, adjoints, data["Omega"])
    if !(iscommon(refined.frequency) && isguaranteed(refined.frequency) && inf(refined.frequency) > 0)
        error("The corrected frequency must be positive and guaranteed.")
    end
    period = interval(big(2)) * interval(BigFloat, π) / refined.frequency
    result = Dict("bounds" => bounds, "adjoints" => adjoints, "residual" => residual, "energy" => energy,
        "refined" => refined, "uniform_error" => uniform, "frequency_enclosure" => refined.frequency,
        "period_enclosure" => period, "exact_inverse_bound" => inverse, "unstable_rate" => λ̄,
        "center_sha256" => centers, "existence_proved" => true)
    check_proof_centers(input_dir, result)
    save_proof_result(work_dir, "bounds_periodic", result)
    println("Periodic orbit validated at e_Γ = ", bounds.radius, ". After correction: ", refined.radius)
    return result
end
