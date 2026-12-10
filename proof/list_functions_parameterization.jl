############ Fourier coefficients of the Taylor profiles ############

# Load the first Taylor profile from the Floquet pair and the higher saved profiles.
# Check their reality and alternating temporal characters.
function parameterization_profiles(data, bundle; last_order = data["last_order"])

    # P̄₁ is the Floquet profile. The saved Taylor data start at P̄₂.
    if !(data["first_order"] == 2 && data["last_order"] == 13 &&
         length(data["profiles"]) == 12 && 1 <= last_order <= data["last_order"])
        error("Expected the twelve profiles P̄₂ through P̄₁₃. Requested last order = $last_order.")
    end
    bundle["character"] == 1 || error("The first Taylor profile must have temporal character 1.")
    V = real_profile_coefficients(bundle["V"], bundle["K"], bundle["M"], 1)
    profiles = [interval.(Float64, V)]
    spatial_orders = [bundle["K"]]

    for j in 1:last_order - 1
        M = data["temporal_orders"][j]
        # Entry j is P̄_{j+1}; its permitted modes have n−kₓ ≡ j+1 (mod 2).
        character = mod(j + 1, 2)
        data["characters"][j] == character || error("P̄_$(j+1) must have temporal character $character.")
        C = real_profile_coefficients(data["profiles"][j], data["spatial_orders"][j], M, character)

        push!(profiles, interval.(Float64, C))
        push!(spatial_orders, data["spatial_orders"][j])
    end

    return profiles, spatial_orders
end


# The diagonal part of L̄ₖ multiplies mode (kₓ,kᵧ,n) by iΩ̄n + ν(kₓ²+kᵧ²) + kλ̄₋₁.
function diagonal_profile(C, K, Ω, ν, shift)

    spatial = shift .- ν .* interval.(real.(spatial_fourier_diagonal(Laplacian(), K)))
    temporal = imag.(fourier_derivative_factors(size(C, 1) - 1, 1, Ω))

    # Each column has its spatial multiplier and each row has its temporal frequency.
    return complex.(transpose(spatial), temporal) .* C
end


# For each P̄ₖ, L2[k] bounds its L²H¹ norm and Y[k] bounds its 𝒴 = L²H⁻¹ norm.
function parameterization_profile_bounds(data, bundle, periodic)

    profiles, spatial_orders = parameterization_profiles(data, bundle)
    Ω = interval(Float64, periodic["Omega"])
    ν = interval(Float64, periodic["nu"])
    λ = interval(Float64, bundle["lambda"])
    ξ = periodic["xi"]
    X = Interval{Float64}[]
    L2 = Interval{Float64}[]
    Y = Interval{Float64}[]
    derivative_Y = Interval{Float64}[]
    transport = Interval{Float64}[]
    diagonal_Y = Interval{Float64}[]

    for order in eachindex(profiles)
        C = profiles[order]
        K = spatial_orders[order]
        push!(L2, rigorous_time_space_norm(C, K, 1))
        push!(Y, rigorous_time_space_norm(C, K, -1))
        push!(derivative_Y, rigorous_time_space_norm(time_derivative(C), K, -1))
        # X combines L²H¹ and the phase derivative in L²H⁻¹ with weight ξ.
        push!(X, hypot(L2[end], ξ * derivative_Y[end]))

        # One representative of each pair ±k′ gives ½ Σₙ |(P̄ₖ)ₙ| in the transport estimate.
        push!(transport, sum(coefficient_envelope(C)))
        diagonal = diagonal_profile(C, K, Ω, ν, interval(order) * λ)
        push!(diagonal_Y, rigorous_time_space_norm(diagonal, K, -1))
        println("Taylor norms, order ", order, ": X = ", X[end])
        flush(stdout)
    end

    return (; X, L2, Y, derivative_Y, transport, diagonal_Y)
end


############ Residuals of the first homological equations ############

# Compute one full homological residual with extended precision.
# Include orbit-profile and lower Taylor-profile products before taking the norm.
function parameterization_residual(order, periodic, bundle, data, C_B; core_K = 80, core_M = 120)

    order in 2:4 || throw(ArgumentError("The extended-precision Taylor residual is computed for k = 2, 3, 4. Received $order."))
    if !isequal_interval(periodic["nu"], interval(big(19)) / interval(big(500)))
        error("The Taylor residual uses viscosity 19/500. Received $(periodic["nu"]).")
    end
    profiles, spatial_orders = parameterization_profiles(data, bundle; last_order = order)
    Γ = positive_coefficients(periodic["Gamma"], periodic["M"])
    if !(all(isguaranteed, Γ) && all(isthin, Γ) &&
         all(isguaranteed, (periodic["Omega"], bundle["lambda"])) &&
         all(isthin, (periodic["Omega"], bundle["lambda"])))
        error("The homological residual requires guaranteed point values for Γ̄, Ω̄ and λ̄₋₁.")
    end
    exact_centers = [mid.(positive_coefficients(bundle["V"], bundle["M"]))]

    for j in 1:order - 1
        values = positive_coefficients(data["profiles"][j], data["temporal_orders"][j])
        push!(exact_centers, Complex{BigFloat}.(mid.(values)))
    end

    #### Fourier projection of the kth equation

    # The second equation uses the full support. Orders three and four use a core and a tail bound.
    core_orders = order == 2 ? spatial_orders[1:order] : fill(core_K, order)
    core_temporal_orders = order == 2 ? [size(C, 1) - 1 for C in exact_centers] : fill(core_M, order)
    gamma_K = order == 2 ? periodic["K"] : core_K
    gamma_M = order == 2 ? periodic["M"] : core_M
    if !all(0 <= core_orders[j] <= spatial_orders[j] && 0 <= core_temporal_orders[j] < size(exact_centers[j], 1)
            for j in 1:order)
        throw(DimensionMismatch("The retained Fourier rectangle must fit in each profile through Taylor order $order."))
    end
    core_Gamma = truncate_coefficients(mid.(Γ), periodic["K"], gamma_K, gamma_M)
    core = [truncate_coefficients(exact_centers[j], spatial_orders[j], core_orders[j], core_temporal_orders[j])
            for j in 1:order]
    Ω = mid(periodic["Omega"])
    λ = mid(bundle["lambda"])

    discarded_bound = I"0"

    # Bound the discarded diagonal term and each transport product involving a discarded mode.
    if order > 2
        ξ = periodic["xi"]
        Γ = interval.(Float64, Γ)
        δ_Γ = discarded_profile(Γ, periodic["K"], gamma_K, gamma_M)
        Gamma_transport = sum(coefficient_envelope(Γ))
        Gamma_L2_error = rigorous_time_space_norm(δ_Γ, periodic["K"], 1)
        delta = [discarded_profile(profiles[j], spatial_orders[j], core_orders[j], core_temporal_orders[j]) for j in 1:order]
        delta_L2 = [rigorous_time_space_norm(delta[j], spatial_orders[j], 1) for j in 1:order]
        delta_X = [graph_norm(delta[j], spatial_orders[j], ξ) for j in 1:order - 1]
        core_transport = [sum(coefficient_envelope(interval.(Float64, core[j]))) for j in 1:order]
        diagonal = diagonal_profile(delta[order], spatial_orders[order],
                                    interval(Float64, periodic["Omega"]), interval(Float64, periodic["nu"]),
                                    interval(order) * interval(Float64, bundle["lambda"]))
        discarded_bound += rigorous_time_space_norm(diagonal, spatial_orders[order], -1)
        # Pair the full Γ̄ with discarded P̄ₖ and the retained P̄ₖ with discarded Γ̄.
        discarded_bound += Gamma_transport * delta_L2[order] + core_transport[order] * Gamma_L2_error

        # The mixed terms use the coefficient sum of each retained P̄ᵢ. Two discarded parts use C_B.
        for i in 1:order - 1
            j = order - i
            discarded_bound += core_transport[i] * delta_L2[j] + C_B * delta_X[i] * delta_X[j]
        end
    end

    # The discarded modes are now enclosed, so only the retained coefficients enter the transforms.
    periodic = nothing
    bundle = nothing
    data = nothing
    Γ = nothing
    profiles = nothing
    exact_centers = nothing
    values = nothing
    δ_Γ = nothing
    delta = nothing
    diagonal = nothing
    GC.gc()

    #### Polynomial residual on the retained modes

    # At order 2 take the larger support of B(Γ̄,P̄₂) and B(P̄₁,P̄₁).
    # At orders 3 and 4 every input uses the same cutoff, so both sums give the full support.
    residual_K = max(gamma_K + core_orders[order], 2 * core_orders[1])
    residual_M = max(gamma_M + core_temporal_orders[order], 2 * core_temporal_orders[1])

    # Start with B(Γ̄,P̄ₖ) + B(P̄ₖ,Γ̄) and the diagonal part of L̄ₖP̄ₖ.
    residual = let
        product = fourier_transport(core_Gamma, gamma_K, core[order], core_orders[order];
                                    character_B = mod(order, 2))
        transport_residual_coefficients(product, core[order], core_orders[order], Ω, λ, order,
                                        residual_K, residual_M; extended = order == 2)
    end

    for i in 1:order ÷ 2
        j = order - i

        # Group B(P̄ᵢ,P̄ⱼ) and B(P̄ⱼ,P̄ᵢ) for i < j. The diagonal pair i = j enters once.
        product = fourier_transport(core[i], core_orders[i], core[j], core_orders[j];
            character_A = mod(i, 2), character_B = mod(j, 2), symmetric = (i != j))

        add_product_coefficients!(residual, residual_K, product)
        product = nothing
        GC.gc()
    end

    if order == 2
        # The squared H⁻¹ weight is 2/|k′|² for n=0 and 4/|k′|² for n>0.
        # Scale the final coefficient matrix in place, then take its Arb Frobenius norm.
        for (j, (kx, ky)) in enumerate(spatial_modes(residual_K))
            kk = kx^2 + ky^2
            mean_weight = sqrt(Arb(2) / kk)
            weight = sqrt(Arb(4) / kk)
            for n in mod(kx + order, 2):2:residual_M
                r = residual[n + 1, j]
                Arblib.mul!(r, r, n == 0 ? mean_weight : weight)
            end
        end
        core_residual = interval(Float64, norm(residual))
    else
        core_residual = rigorous_time_space_norm(residual, residual_K, -1)
    end
    norm_residual = core_residual + discarded_bound
    if !(isguaranteed(norm_residual) && iscommon(norm_residual))
        error("The Taylor residual at order $order needs a finite guaranteed norm. Bound = $norm_residual.")
    end
    return norm_residual
end


# Keep only the coefficients outside the retained space-time rectangle.
function discarded_profile(C, K, retained_K, retained_M)

    discarded = copy(C)

    for (j, (kx, ky)) in enumerate(spatial_modes(K))
        if max(abs(kx), abs(ky)) <= retained_K
            discarded[1:retained_M + 1, j] .= zero(eltype(C))
        end
    end

    return discarded
end


# Recover the transport coefficients and add Ω∂ₜP - νΔP + kλP to form the residual.
function transport_residual_coefficients(product, P, K, Ω, λ, order, residual_K, residual_M; extended = false)

    if extended
        result = AcbRefMatrix(residual_M + 1, length(spatial_modes(residual_K)); prec = 128)
    else
        result = zeros(Complex{Interval{Float64}}, residual_M + 1, length(spatial_modes(residual_K)))
    end
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(K)))
    value = Acb(0)
    coefficient = Acb(0)
    ν = Arb(19) / 500
    temporal = imag.(fourier_derivative_factors(size(P, 1) - 1, 1, interval(BigFloat, Ω)))
    all(isguaranteed, temporal) || error("The temporal Fourier derivative requires guaranteed coefficients.")
    laplacian = real.(spatial_fourier_diagonal(Laplacian(), K))
    shift = Arb(λ) * order

    for (j, (kx, ky)) in enumerate(spatial_modes(residual_K))
        max(abs(kx), abs(ky)) > product.K && continue
        column = get(positions, (kx, ky), 0)

        for n in 0:product.M
            iseven(n - kx - order) || continue
            parity, index = packed_index(kx, ky, n, product.shape, product.character)
            source = parity == 1 ? product.even : product.odd
            Arblib.set!(value, source[index])

            # The product can extend beyond P̄ₖ. Only modes present in P̄ₖ receive its diagonal term.
            if column != 0 && n < size(P, 1)
                Arblib.set!(coefficient, P[n + 1, column])
                multiplier = Acb(shift - ν * laplacian[column], temporal[n + 1])
                Arblib.addmul!(value, multiplier, coefficient)
            end

            if extended
                Arblib.set!(result[n + 1, j], value)
            else
                result[n + 1, j] = interval(Float64, value)
            end
        end
    end

    if !extended && !all(isguaranteed, result)
        error("The transport and diagonal terms at Taylor order $order have coefficients without a guarantee.")
    end

    return result
end


# Add a transport product into a common residual coefficient array.
function add_product_coefficients!(result, result_K, product)

    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(result_K)))

    for (kx, ky) in spatial_modes(product.K)
        column = positions[(kx, ky)]

        for n in 0:product.M
            iseven(n - kx - product.character) || continue
            parity, index = packed_index(kx, ky, n, product.shape, product.character)
            source = parity == 1 ? product.even : product.odd
            if result isa AcbRefMatrix
                Arblib.add!(result[n + 1, column], result[n + 1, column], source[index])
            else
                result[n + 1, column] += interval(Float64, source[index])
            end
        end
    end

    return nothing
end


############ Recursive coefficient errors and the tail at scale μ ############

# Given hᵢ = P̃ᵢ − P̄ᵢ for i < k, bound μᵏ‖Lₖhₖ‖_𝒴 and apply Lₖ⁻¹.
function recursive_coefficient_bounds(μ, N, norms, residual, inverse, periodic_error, bundle_bounds, C_B)

    degree = length(norms.X)
    # errors_X and errors_L2 bound μᵏ‖hₖ‖. coefficient_norms bounds μᵏ‖P̃ₖ‖_X.
    errors_X = zeros(Interval{Float64}, N)
    errors_L2 = zeros(Interval{Float64}, N)
    coefficient_norms = zeros(Interval{Float64}, N)
    weights = [pown(μ, k) for k in 1:max(N, length(residual))]
    # The validated Floquet profile supplies both first-order errors.
    errors_X[1] = upper_bound(μ * bundle_bounds.V_X_error)
    errors_L2[1] = upper_bound(μ * bundle_bounds.V_L2_error)
    coefficient_norms[1] = upper_bound(μ * norms.X[1] + errors_X[1])
    total_error = errors_X[1]

    # The known profiles have a Fourier coefficient bound for B(P̄ᵢ,h) + B(h,P̄ᵢ).
    known_transport = sum(weights[k] * norms.transport[k] for k in 1:min(N, degree))

    for k in 2:N
        # forcing collects μᵏ yₖ. Above twice the saved degree, f̄ₖ vanishes.
        forcing = I"0"

        if k <= length(residual)
            forcing += weights[k] * residual[k]
        end

        # e_Γ bounds |Ω̃−Ω̄| + ‖Γ̃−Γ̄‖_X, so it multiplies the larger of the two coefficients.
        if k <= degree
            profile_constant = upper_bound(min(norms.transport[k], I"2" * C_B * norms.X[k]))
            orbit_constant = upper_bound(max(norms.derivative_Y[k], profile_constant))
            operator_error = periodic_error * orbit_constant
            # The scalar Floquet error contributes k e_λ ‖P̄ₖ‖_𝒴.
            operator_error += interval(k) * bundle_bounds.lambda_error * norms.Y[k]
            forcing += weights[k] * operator_error
        end

        # The Fourier bound on P̄ᵢ controls both B(P̄ᵢ,hₖ₋ᵢ) and B(hₖ₋ᵢ,P̄ᵢ) in L²H⁻¹.
        for i in 1:min(k - 1, degree)
            forcing += weights[i] * norms.transport[i] * errors_L2[k - i]
        end

        # The kth coefficient of the quadratic error is Σᵢ ‖hᵢ‖ ‖hₖ₋ᵢ‖ in the scaled norm.
        forcing += C_B * dot(view(errors_X, 1:k - 1), view(errors_X, k - 1:-1:1))

        # Apply Lₖ⁻¹ to the same forcing in the two norms used at higher orders.
        errors_L2[k] = upper_bound(inverse[k].KL2 * forcing)
        errors_X[k] = upper_bound(inverse[k].KX * forcing)
        coefficient_norms[k] = errors_X[k]

        # For degree < k ≤ N the approximation is zero, so hₖ equals P̃ₖ.
        if k <= degree
            coefficient_norms[k] += weights[k] * norms.X[k]
        end

        total_error += errors_X[k]
    end

    return (; errors_X, errors_L2, coefficient_norms, known_transport, total_error)
end


# Combine the exact finite recursion with the contraction estimate for the infinite Taylor tail.
function parameterization_tail_bounds(μ, N, norms, residual, inverse, periodic_error, bundle_bounds, C_B)

    if !(isguaranteed(μ) && iscommon(μ) && inf(μ) > 0 && N >= length(norms.X) >= 1)
        throw(ArgumentError("The Taylor scale μ must be positive and the cutoff N must include every nonzero candidate coefficient."))
    end
    prefix = recursive_coefficient_bounds(μ, N, norms, residual, inverse, periodic_error, bundle_bounds, C_B)
    mixed_constant = (I"1" + sqrt(I"2")) * C_B
    b_mu = sum(prefix.coefficient_norms)

    #### Bound for the inverse on orders k > N

    # Use the transport norm for P̄ᵢ and the mixed bilinear estimate for Pᵢ − P̄ᵢ.
    transport = prefix.known_transport + mixed_constant * prefix.total_error
    # A finite index i ≥ 1 and a tail index j ≥ N+1 give i+j ≥ N+2.
    Z_1 = inverse[N + 2].KL2 * transport
    if !(iscommon(Z_1) && isguaranteed(Z_1) && sup(Z_1) < 1)
        error("The inverse on Taylor orders k > $N requires Z₁ < 1. Z₁ = $Z_1 at μ = $μ.")
    end
    # Sum the Neumann series in L²H¹, then use K_X(N+2) to bound its correction in X.
    KP = I"1" + inverse[N + 2].KX * transport / (I"1" - Z_1)

    #### The Y and Z₂ bounds for the infinite Taylor tail

    # The kth coefficient of the square sums μⁱ‖P̃ᵢ‖_X μʲ‖P̃ⱼ‖_X over i+j=k.
    # With zero approximate tail, only orders N+1 through 2N contribute to Y.
    if !all(x -> isguaranteed(x) && inf(x) >= 0, prefix.coefficient_norms)
        error("The scaled Taylor coefficient norms must have guaranteed nonnegative bounds.")
    end
    quadratic = Sequence(Taylor(N), [I"0"; prefix.coefficient_norms])^2
    residual_Y = C_B * sum(quadratic[N + 1:2N])
    # G_X and G_L2 bound G_P(0) in the two weighted norms. Only the inverse correction uses G_L2.
    G_X = inverse[N + 1].KX * residual_Y
    G_L2 = inverse[N + 1].KL2 * residual_Y
    Y = G_X + (KP - I"1") * G_L2
    # Two tail indices first interact at 2(N+1). Differentiating the quadratic term gives the factor 2.
    Z_2 = I"2" * KP * C_B * inverse[2N + 2].KX
    # Try r ≈ 2Y for the tail and verify both contraction inequalities at that radius.
    radius = upper_bound(max(I"1e-30", I"2" * Y))
    polynomial = Y + Z_2 * radius^2 / I"2" - radius
    contraction = Z_2 * radius

    bounds = (radius, Y, Z_2, polynomial, contraction)
    if !(all(iscommon, bounds) && all(isguaranteed, bounds) && inf(radius) > 0 &&
         sup(polynomial) < 0 && sup(contraction) < 1)
        error("Taylor tail at r = $radius failed. Y = $Y, p(r) = $polynomial, Z₂r = $contraction.")
    end

    # On |θ₁| ≤ 1/2 the finite errors gain 2⁻ᵏ and the tail gains 2^(-N-1).
    full_error = periodic_error + prefix.total_error + radius
    error_bound = Sequence(Taylor(N + 1), [periodic_error; prefix.errors_X; radius])
    local_error = error_bound(I"0.5")
    chart = (b_mu, transport, Z_1, KP, full_error, local_error)
    if !(all(iscommon, chart) && all(isguaranteed, chart))
        error("The chart coefficient and trace bounds must be finite, nonempty enclosures.")
    end

    return (; mu = μ, N, prefix, b_mu, transport, Z1 = Z_1, KP, G_X, G_L2, Y, Z2 = Z_2, radius,
            polynomial, contraction, full_error, local_error)
end
