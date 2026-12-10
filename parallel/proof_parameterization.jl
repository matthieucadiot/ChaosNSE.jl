# Recompute the finite Taylor residuals and validate the μ-weighted unstable chart.
# Return the recursive coefficient errors and the radius of the infinite tail.
function parallel_parameterization(input_dir, work_dir, periodic_certificate, bundle_certificate)

    #### The Taylor coefficients and the unstable exponent

    if !(periodic_certificate["existence_proved"] && bundle_certificate["existence_proved"])
        error("The unstable chart requires the validated periodic orbit and Floquet pair.")
    end
    center_sha256 = check_proof_centers(input_dir, periodic_certificate, bundle_certificate; include_next = true)
    periodic = load(joinpath(input_dir, "periodic_orbit.jld2"))
    bundle = load(joinpath(input_dir, "floquet_pair.jld2"))

    # λ̄₋₁ is the center used to compute the residuals f̄ₖ.
    λ̄ = unstable_rate(bundle["lambda"])
    check_unstable_center(periodic_certificate, λ̄)
    check_unstable_center(bundle_certificate, λ̄)
    periodic["rates"] = rates_at_unstable_center(periodic["rates"], λ̄)
    data = load(joinpath(input_dir, "parameterization.jld2"))
    parameters = load(joinpath(input_dir, "parameters.jld2"), "parameterization")

    μ = parameters.μ  # The coefficient of θ₁ᵏ is μᵏP̃ₖ.
    N₄ = parameters.N  # Last order of the finite recursion (N₄ = 64).
    C_B = periodic_certificate["bounds"].CB

    #### Norms of P̄ₖ, residuals at k = 2,3,4 and inverses of Lₖ

    # Lₖ uses the validated exponent. Two tail indices can first add to 2N₄+2.
    λ = interval(Float64, bundle_certificate["lambda_enclosure"])
    # The full Fourier product at k = 2 needs the most memory. The estimates are in GiB.
    jobs = [(key = "chart_residual_2", order = 2, gib = 22),
            (key = "chart_norms", order = 0, gib = 3),
            (key = "chart_inverses", order = 0, gib = 1),
            (key = "chart_residual_3", order = 3, gib = 8),
            (key = "chart_residual_4", order = 4, gib = 9)]

    # At k = 3,4 the product uses a smaller Fourier rectangle and encloses the discarded terms.
    r₂, norms, inverse, r₃, r₄ = parallel_map(jobs; gib = job -> job.gib, label = "Taylor") do job
        proof_checkpoint(work_dir, job.key) do
            if job.order >= 2
                return parameterization_residual(job.order, periodic, bundle, data, C_B)
            elseif job.key == "chart_norms"
                return parameterization_profile_bounds(data, bundle, periodic)
            else
                return [taylor_inverse_bounds(k, λ, periodic, periodic_certificate) for k in 2:2N₄ + 2]
            end
        end
    end

    # Slot 1 is unused. For k ≥ 2, inverse[k] bounds Lₖ⁻¹.
    inverse = [first(inverse); inverse]

    #### Residuals at k ≥ 5

    # P̄ₖ = 0 for k > 13. The products B(P̄ᵢ,P̄ⱼ) can contribute up to k = i+j = 26.
    degree = length(norms.X)
    residual = zeros(Interval{Float64}, 2degree)
    residual[2:4] = [r₂, r₃, r₄]  # Bounds obtained from the signed Fourier residuals.
    if !all(x -> isguaranteed(x) && inf(x) >= 0, norms.X)
        error("The Taylor profile norms must have guaranteed nonnegative bounds.")
    end
    # quadratic[k] sums ‖P̄ᵢ‖_X ‖P̄ⱼ‖_X over i+j = k, with i,j ≥ 1.
    quadratic = Sequence(Taylor(degree), [I"0"; norms.X])^2
    # Removing the viscous part of C_J leaves the bound for transport by Γ̄.
    C_transport = periodic_certificate["bounds"].CJ - interval(Float64, periodic["nu"])

    # For k ≥ 5, bound the diagonal term and the transport by Γ̄ in 𝒴 = L²H⁻¹.
    for k in 5:length(residual)
        # For k > 13 the linear term vanishes, since P̄ₖ = 0.
        residual[k] = C_B * quadratic[k]
        if k <= degree
            residual[k] += norms.diagonal_Y[k] + C_transport * norms.L2[k]
        end
    end

    #### Finite coefficient errors and the radius of the tail

    # The tail starts at k = N₄ + 1. Its forcing includes errors from the finite recursion.
    bounds = parameterization_tail_bounds(μ, N₄, norms, residual, inverse,
        periodic_certificate["refined"].radius, bundle_certificate["bounds"], C_B)

    # e_P bounds Σ_{k>N₄} μᵏ‖P̃ₖ‖_X. The full chart error also includes orders 0 through N₄.
    e_P = I"3.206e-24"
    p = bounds.Y + bounds.Z2 * e_P^2 / I"2" - e_P
    contraction = bounds.Z2 * e_P
    radii_bounds = (bounds.radius, bounds.Y, bounds.Z2, e_P, p, contraction)
    if !(all(iscommon, radii_bounds) && all(isguaranteed, radii_bounds) && 0 < inf(bounds.radius) &&
         sup(bounds.radius) < inf(e_P) && sup(p) < 0 && sup(contraction) < 1)
        error("Taylor tail validation at e_P = $e_P failed. r = $(bounds.radius), p(e_P) = $p, Z₂ e_P = $contraction.")
    end

    # The connection evaluates the finite errors at θ̄₁ and the tail at order N₄+1.
    result = Dict("bounds" => bounds, "inverse" => inverse, "norms" => norms,
        "residual" => residual, "unstable_rate" => λ̄,
        "validation_radius" => e_P, "center_sha256" => center_sha256, "existence_proved" => true)
    check_proof_centers(input_dir, periodic_certificate, bundle_certificate, result)
    save_proof_result(work_dir, "bounds_parameterization", result)
    println("Taylor inverse Neumann defect at order 2: ", inverse[2].neumann_defect)
    println("Taylor tail validated at e_P = ", e_P, ", with radius ", bounds.radius)
    println("Complete chart error: ", bounds.full_error)

    return result
end
