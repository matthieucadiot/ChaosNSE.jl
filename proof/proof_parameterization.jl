if !isdefined(@__MODULE__, :spatial_modes)
    include("list_functions.jl")
end


# Recompute the finite Taylor residuals and validate the μ-weighted unstable chart.
# Return the recursive coefficient errors and the radius of the infinite tail.
function proof_parameterization(periodic_certificate = nothing, bundle_certificate = nothing)

    #### The Taylor coefficients and the unstable exponent

    directory = joinpath(@__DIR__, "..", "data")
    if isnothing(periodic_certificate)
        periodic_certificate = load(joinpath(directory, "bounds_periodic.jld2"), "result")
    end
    if isnothing(bundle_certificate)
        bundle_certificate = load(joinpath(directory, "bounds_floquet.jld2"), "result")
    end
    if !(periodic_certificate["existence_proved"] && bundle_certificate["existence_proved"])
        error("The unstable chart requires the validated periodic orbit and Floquet pair.")
    end
    center_sha256 = check_proof_centers(directory, periodic_certificate, bundle_certificate; include_next = true)
    periodic = load(joinpath(directory, "periodic_orbit.jld2"))
    bundle = load(joinpath(directory, "floquet_pair.jld2"))

    # λ̄₋₁ is the center used to compute the residuals f̄ₖ.
    λ̄ = unstable_rate(bundle["lambda"])
    check_unstable_center(periodic_certificate, λ̄)
    check_unstable_center(bundle_certificate, λ̄)
    periodic["rates"] = rates_at_unstable_center(periodic["rates"], λ̄)
    data = load(joinpath(directory, "parameterization.jld2"))
    parameters = load(joinpath(directory, "parameters.jld2"), "parameterization")

    # The coefficient of θ₁ᵏ is μᵏP̃ₖ. We enclose P̃₁ through P̃_{N₄} with N₄ = 64.
    μ = parameters.μ
    N₄ = parameters.N
    C_B = periodic_certificate["bounds"].CB

    #### Residual of each homological equation

    norms = parameterization_profile_bounds(data, bundle, periodic)

    # The stored profiles stop at k = 13. Their quadratic products contribute through k = 26,
    # and the recursion encloses the true coefficients through N₄ = 64.
    degree = length(norms.X)
    residual = zeros(Interval{Float64}, 2degree)
    if !all(x -> isguaranteed(x) && inf(x) >= 0, norms.X)
        error("The Taylor profile norms must have guaranteed nonnegative bounds.")
    end
    # The kth coefficient of this square sums ‖P̄ᵢ‖_X ‖P̄ⱼ‖_X over i+j=k, i,j ≥ 1.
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

    # At orders 2, 3 and 4, sum the signed Fourier coefficients before taking the norm.
    for k in 2:4
        residual[k] = parameterization_residual(k, periodic, bundle, data, C_B)
        GC.gc()
    end

    #### Inverses of the homological operators Lₖ

    # Lₖ uses the enclosed true exponent λ̃₋₁. Two tail indices can first add to 2N₄+2.
    λ = interval(Float64, bundle_certificate["lambda_enclosure"])
    inverse = [taylor_inverse_bounds(k, λ, periodic, periodic_certificate) for k in 2:2N₄ + 2]
    pushfirst!(inverse, inverse[1])  # Slot 1 is unused; inverse[k] bounds Lₖ⁻¹ for k ≥ 2.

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
    check_proof_centers(directory, periodic_certificate, bundle_certificate, result)
    jldsave(joinpath(directory, "bounds_parameterization.jld2"); result)
    println("Taylor inverse Neumann defect at order 2: ", inverse[2].neumann_defect)
    println("Taylor tail validated at e_P = ", e_P, ", with radius ", bounds.radius)
    println("Complete chart error: ", bounds.full_error)

    return result
end


if abspath(PROGRAM_FILE) == @__FILE__
    proof_parameterization()
end
