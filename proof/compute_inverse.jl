############ Inverse along the reference connection ############

# Assemble Q-composed Green bounds and the matching feedback for the reference connection.
# Scalar and conjugate-pair blocks are grouped before taking their Euclidean norms.
function connection_inverse(matching, adjoint, boundary, jacobian, energy, H, green, initial, tail)

    rates = interval.(Float64, matching["rates"])
    α = interval(Float64, matching["alpha"])
    edges = matching["edges"]
    # Conjugating the Green kernel by e^{αt} gives decay at β = |α + Re λⱼ|.
    # The unstable and neutral kernels run backward. Each stable block runs forward.
    groups = tail_blocks(rates)
    β = [first(g) <= 2 ? α + rates[first(g), first(g)] : -α - rates[first(g), first(g)] for g in groups]
    if !all(x -> inf(x) > 0, β)
        error("The weighted Green rates must be positive for each block. Found β = $β.")
    end
    widths = Interval{Float64}[]
    left_times = Interval{Float64}[]
    piece_indices = Int[]
    output_rows = Vector{Interval{Float64}}[]
    residual_rows = Vector{Interval{Float64}}[]
    forcing_rows = Vector{Interval{Float64}}[]
    initial_P = interval.(Float64, initial["pairings"][:, 1])
    p_squared = I"0"
    q_squared = I"0"

    # Apply the certified cell weight to the initial and forcing Green profiles.
    for piece in 1:length(edges) - 1
        local_energy = energy["pieces"][piece]
        targets = connection_kernel_targets(local_energy.intervals, local_energy.contractions,
            green["profiles"][piece], edges[piece], edges[piece + 1], rates, initial_P)
        residual = interval.(Float64, adjoint["uniform"][piece, :])

        for target in targets
            push!(widths, interval(Float64, target.width))
            push!(left_times, interval(Float64, inf(target.time)))
            push!(piece_indices, piece)
            transform = interval.(Float64, target.transform)
            push!(output_rows, [upper_bound(sqrt(sum(abs2, transform[g, :]))) for g in groups])
            push!(residual_rows, [upper_bound(sqrt(sum(abs2, residual[g]))) for g in groups])
            push!(forcing_rows, [upper_bound(sqrt(sum(abs2, H[piece, g]))) for g in groups])
            # p propagates ∂₁P at t = 0. q includes γ̇ at t = 0 and the response to b.
            weight = exp(I"2" * α * interval(Float64, target.time))
            Qᵀ = LinearOperator(transpose(transform))
            p_squared += target.width * weight * sum(abs2, coefficients(Qᵀ * Sequence(target.p)))
            q_squared += target.width * weight * sum(abs2, coefficients(Qᵀ * Sequence(target.q)))
        end
    end

    # Rows index time cells, columns index Floquet blocks. Q bounds the output weight,
    # R bounds the adjoint defects in H⁻¹, and HH bounds the observations in H¹.
    Q = stack(output_rows; dims = 1)
    R = stack(residual_rows; dims = 1)
    HH = stack(forcing_rows; dims = 1)
    envelope = interval.(Float64, tail.envelope)
    Q_tail = [upper_bound(sqrt(sum(abs2, envelope[:, g]))) for g in groups]
    R_tail = [upper_bound(sqrt(sum(abs2, interval.(Float64, tail.bounds.residual[g])))) for g in groups]
    H_tail = [upper_bound(sqrt(sum(abs2, interval.(Float64, tail.bounds.H1[g])))) for g in groups]
    G = connection_green_matrix(rates, interval(Float64, last(edges)), I"0"; forward = true)
    p_join = coefficients(G * Sequence(initial_P))
    q_join = green["nodes"][end, :]
    p_tail = I"0"
    q_tail = I"0"
    initial_direct = I"0"

    # Integrate the stable initial modes, including their exponential tail.
    for (k, g) in enumerate(groups)
        first(g) <= 2 && continue
        p_tail += Q_tail[k] * sqrt(sum(abs2, p_join[g])) / sqrt(I"2" * β[k])
        q_tail += Q_tail[k] * sqrt(sum(abs2, q_join[g])) / sqrt(I"2" * β[k])
        integral = I"0"

        for i in eachindex(widths)
            integral += Q[i, k]^2 * exp(-I"2" * β[k] * left_times[i]) *
                (-expm1(-I"2" * β[k] * widths[i])) / (I"2" * β[k])
        end
        integral += Q_tail[k]^2 * exp(-I"2" * β[k] * interval(Float64, last(edges))) / (I"2" * β[k])
        initial_H0 = sqrt(sum(abs2, initial["H0"][g]))
        initial_direct += initial_H0 * sqrt(integral)
    end

    # Add the finite and infinite time contributions in L².
    weight = exp(I"2" * α * interval(Float64, last(edges)))
    p_norm = sqrt(p_squared + weight * p_tail^2)
    q_norm = sqrt(q_squared + weight * q_tail^2)

    # Apply the scalar kernel bound to each Floquet block with rⱼ as source for ℛ and ηⱼ as source for 𝒮.
    direct_R = [scalar_green_schur(widths, Q[:, k], R[:, k], Q_tail[k], R_tail[k], β[k], first(groups[k]) > 2) for k in eachindex(groups)]
    direct_S = [scalar_green_schur(widths, Q[:, k], HH[:, k], Q_tail[k], H_tail[k], β[k], first(groups[k]) > 2) for k in eachindex(groups)]
    M_abs = LinearOperator(abs.(interval.(Float64, matching["inverse"])))
    parameter = coefficients(M_abs * Sequence(sqrt.(interval.(Float64, adjoint["residual_integrals"]))))
    green_error = I"0"
    if !(length(green["errors"]) == length(groups) && green["blocks"] == groups)
        error("The Green errors must correspond to the same Floquet blocks as the matching data.")
    end

    # Bound the effect of each Green defect after applying Q.
    for k in eachindex(groups)
        output = interval(max(maximum(sup, view(Q, :, k)), sup(Q_tail[k])))
        green_error += output * interval(Float64, green["errors"][k])
    end
    # Add the two parameter columns to the direct Green bound for the defects rⱼ.
    complete_R = sum(direct_R) + p_norm * parameter[1] + (q_norm + green_error) * parameter[2]
    forcing_theta = interval.(Float64, matching["parameter_rows"].forcing)
    initial_theta = interval.(Float64, matching["parameter_rows"].initial)
    S_forcing = sum(direct_S) + p_norm * forcing_theta[1] + (q_norm + green_error) * forcing_theta[2]
    S_initial = initial_direct + p_norm * initial_theta[1] + (q_norm + green_error) * initial_theta[2]
    # With ‖(v₀,f)‖ = ‖v₀‖₀ + ‖f‖_{L²_α H⁻¹}, the larger of the two gains bounds ‖Q𝒮‖.
    S = upper_bound(max(S_forcing, S_initial))
    bounds = scalar_inverse_bounds(complete_R, S, matching, boundary, energy, adjoint, jacobian)
    if !all(isguaranteed, (p_norm, q_norm, initial_direct, S_forcing, S_initial))
        error("The two weighted parameter profiles or the initial and forcing Green bounds lack guaranteed enclosures.")
    end

    return Dict("bounds" => bounds, "groups" => groups, "beta" => β,
        "widths" => widths, "left_times" => left_times, "piece_indices" => piece_indices,
        "Q" => Q, "R" => R, "H" => HH, "Q_tail" => Q_tail, "R_tail" => R_tail,
        "H_tail" => H_tail, "direct_R" => direct_R, "direct_S" => direct_S,
        "p_norm" => p_norm, "q_norm" => q_norm, "S_forcing" => S_forcing,
        "S_initial" => S_initial, "initial_direct" => initial_direct,
        "green_error" => green_error)
end


# Solve the scalar energy inequality and recover the full inverse bound K_F.
# q₀, q₁, q₂ include the matching feedback and the initial trace term.
# Lemma 4.6 and Proposition 4.7; Appendix A.1 keeps the two parameter rows separate.
function scalar_inverse_bounds(R, S, matching, boundary, energy, adjoint, jacobian)

    # θ[j] and parameter[j] bound the operator norms of row j of Θ and 𝖱, respectively.
    # Only the phase component (row 2) multiplies b in the equation for w.
    θ = interval.(Float64, matching["theta_rows"])
    parameter = abs.(interval.(Float64, matching["inverse"])) *
        sqrt.(interval.(Float64, adjoint["residual_integrals"]))
    b = interval(Float64, matching["b_L2"])
    departure = interval(Float64, boundary["departure_norm"])
    gamma = interval(Float64, boundary["gamma_norm"])

    # For unit data, ‖w(0)‖₀ ≤ K_V + C₀ x, where x = ‖w‖_{L²_α H¹}.
    C_0 = departure * parameter[1] + gamma * parameter[2]
    K_V = I"1" + departure * θ[1] + gamma * θ[2]
    bT2 = b * parameter[2]
    forcing = I"1" + b * θ[2]

    # Expand (S + R x)² for the observations and ½(K_V + C₀ x)² for the trace.
    # The equation adds forcing*x + bT2*x².
    q₀ = S^2 + K_V^2 / I"2"
    q₁ = forcing + I"2" * R * S + C_0 * K_V
    q₂ = R^2 + bT2 + C_0^2 / I"2"

    # (c_conn − α/2 − q₂)x² ≤ q₁x + q₀ bounds x when c_conn − α/2 − q₂ > 0.
    threshold = interval(Float64, energy["global_margin"]) - interval(Float64, matching["alpha"]) / I"2"
    margin = threshold - q₂
    if !(isguaranteed(margin) && iscommon(margin) && inf(margin) > 0)
        error("The inverse requires q₂ < c_conn − α/2. Found q₂ = $q₂ and c_conn − α/2 = $threshold.")
    end

    # The positive root bounds ‖w‖_{L²_α H¹}. The equation then bounds ‖wₜ‖_{L²_α H⁻¹}.
    K_L2 = (q₁ + sqrt(q₁^2 + I"4" * margin * q₀)) / (I"2" * margin)
    derivative = forcing + (interval(Float64, jacobian["global_bound"]) + bT2) * K_L2
    # The E₁ norm adds the two absolute parameter values to the graph norm of w.
    K_F = sum(θ) + sum(parameter) * K_L2 + hypot(K_L2, derivative)

    # r − Z₂ r²/2 is largest at r = 1/Z₂, subject to the chart radius limit.
    Z_2 = K_F * interval(Float64, boundary["nonlinear_bound"])
    radius = interval(min(inf(boundary["radius_limit"]), inf(inv(Z_2))))
    Y_limit = radius - Z_2 * radius^2 / I"2"
    if !all(x -> isguaranteed(x) && iscommon(x), (R, S, C_0, K_V, q₀, q₁, q₂, threshold, margin, K_F, radius, Y_limit)) ||
       !(inf(Y_limit) > 0)
        error("The inverse must give guaranteed bounds and Y_limit > 0. Found K_F = $K_F and Y_limit = $Y_limit.")
    end

    return (; R, S, C0 = C_0, KV = K_V, bT2, q0 = q₀, q1 = q₁, q2 = q₂, threshold, margin, KL2 = K_L2, KF = K_F,
            Z2 = Z_2, radius, Y_limit)
end


# Schur-test bound for an exponential Green kernel with piecewise source and output envelopes.
# Include the infinite tail and return sqrt(maximum row integral × maximum column integral).
function scalar_green_schur(widths, output, source, output_tail, source_tail, β, stable)

    if !(length(widths) == length(output) == length(source)) ||
       !all(x -> isguaranteed(x) && iscommon(x) && inf(x) > 0, widths)
        error("The source and output envelopes need one entry per positive cell width.")
    end
    if !(isguaranteed(β) && iscommon(β) && inf(β) > 0)
        error("The Green integral requires β > 0. Found β = $β.")
    end
    if !all(x -> isguaranteed(x) && iscommon(x) && inf(x) >= 0, vcat(output, source, [output_tail, source_tail]))
        error("The Schur estimate requires nonnegative source and output bounds.")
    end

    # The backward kernel is the transpose of a forward kernel with exchanged weights.
    if !stable
        output, source = source, output
        output_tail, source_tail = source_tail, output_tail
    end

    # past is the integral up to the left endpoint. On a cell with constant envelopes
    # it moves monotonically toward source[i]/β, so its maximum is at an endpoint.
    exponent = -β .* widths
    decay = exp.(exponent)
    integral = -expm1.(exponent) ./ β
    row = upper_bound(output_tail * source_tail / β, Float64)
    column = row
    past = I"0"
    for i in eachindex(widths)
        following = decay[i] * past + integral[i] * source[i]
        maximum_value = interval(max(sup(past), sup(following)))
        row = interval(max(sup(row), sup(output[i] * maximum_value)))
        past = upper_bound(following, Float64)
    end
    # On the tail the possible maxima are the join value and the limit output_tail*source_tail/β.
    row = interval(max(sup(row), sup(output_tail * past)))

    # Integral over later output times, starting from the explicit infinite tail.
    future = output_tail / β
    for i in reverse(eachindex(widths))
        previous = decay[i] * future + integral[i] * output[i]
        maximum_value = interval(max(sup(previous), sup(future)))
        column = interval(max(sup(column), sup(source[i] * maximum_value)))
        future = upper_bound(previous, Float64)
    end

    return sqrt(row * column)
end


############ Transfer to the refined connection ############

# Transfer the reference inverse estimates to the refined connection.
# Account for the changes in matching, initial data, forcing, and coercivity.
function transferred_green_bounds(energy, initial, boundary, reference, matching,
    adjoint, old_initial, old_boundary, derivatives, w_H1, tail, jacobian)

    groups = reference["groups"]
    β = reference["beta"]
    widths = reference["widths"]
    left_times = reference["left_times"]
    pieces = reference["piece_indices"]
    Q = reference["Q"]
    H = reference["H"]
    R = copy(reference["R"])
    H_tail = reference["H_tail"]
    Q_tail = reference["Q_tail"]
    R_tail = copy(reference["R_tail"])
    C_star = interval(Float64, energy["Cstar"])
    mixed = (I"1" + sqrt(I"2")) * C_star
    delta_z = interval.(Float64, energy["delta_z"])
    finite_count = length(matching["edges"]) - 1
    tail_delta = upper_bound(maximum(view(delta_z, finite_count + 1:length(delta_z))))
    # Beyond the zero tails of the finite trajectories, only their phase displacement persists.
    phase_delta = interval(Float64, derivatives.gamma1) * energy["phase"]
    tail_delta = upper_bound(max(tail_delta, phase_delta))
    perturbation_squared = zeros(Interval{Float64}, 2)

    # Transfer each adjoint defect to the new candidate on the finite cells.
    for i in eachindex(widths), k in eachindex(groups)
        loss = mixed * delta_z[pieces[i]] * H[i, k]
        R[i, k] += loss

        if first(groups[k]) <= 2
            weight = exp(-I"2" * β[k] * left_times[i]) *
                (-expm1(-I"2" * β[k] * widths[i])) / (I"2" * β[k])
            perturbation_squared[first(groups[k])] += weight * loss^2
        end
    end

    # Integrate the same perturbation on the periodic adjoint tail.
    for k in eachindex(groups)
        loss = mixed * tail_delta * H_tail[k]
        R_tail[k] += loss

        if first(groups[k]) <= 2
            weight = exp(-I"2" * β[k] * interval(Float64, last(matching["edges"]))) / (I"2" * β[k])
            perturbation_squared[first(groups[k])] += weight * loss^2
        end
    end

    # Add the L² norms of the old defect and its change before squaring.
    # The change in b also perturbs the second column of M.
    residual_integrals = (sqrt.(interval.(Float64, adjoint["residual_integrals"])) + sqrt.(perturbation_squared)).^2
    delta_b = mixed * (interval(Float64, derivatives.gamma1) * energy["difference_H1"] +
        interval(Float64, derivatives.gamma2) * energy["phase"] * interval(Float64, w_H1))
    delta_departure = boundary_difference(boundary, old_boundary, "departure")
    delta_gamma = boundary_difference(boundary, old_boundary, "gamma")
    matrix = matching["matrix"] + initial["matching_boundary"] - old_initial["matching_boundary"]
    forcing_gram = matching["forcing_gram"]
    tail_squared = tail.weighted_H1_squared

    # Cauchy–Schwarz bounds ∫e^(−λⱼt)⟨ηⱼ,Δb⟩ by the jth kernel norm times ‖Δb‖_{L²_α H⁻¹}.
    for j in 1:2
        error = sqrt(upper_bound(forcing_gram[j, j] + tail_squared[j], Float64)) * delta_b
        matrix[j, 2] = interval(BigFloat, matrix[j, 2], error; format = :midpoint)
    end

    # Invert the new matching matrix before estimating the two parameter rows.
    inverse, determinant = connection_matching_inverse(matrix)
    parameter_rows = connection_parameter_row_bounds(inverse, old_initial["initial_gram"], forcing_gram, tail_squared)
    updated_matching = Dict("inverse" => inverse, "theta_rows" => parameter_rows.rows,
        "b_L2" => interval(Float64, matching["b_L2"]) + delta_b, "alpha" => matching["alpha"])
    updated_adjoint = Dict("residual_integrals" => residual_integrals)
    M_abs = LinearOperator(abs.(interval.(Float64, inverse)))
    parameter = coefficients(M_abs * Sequence(sqrt.(residual_integrals)))
    direct_R = [scalar_green_schur(widths, Q[:, k], R[:, k], Q_tail[k], R_tail[k], β[k],
        first(groups[k]) > 2) for k in eachindex(groups)]

    # Update the Green contributions from the departure and the phase.
    p_norm = reference["p_norm"] + reference["initial_direct"] * delta_departure
    q_norm = reference["q_norm"] + reference["green_error"] +
        sum(reference["direct_S"]) * delta_b + reference["initial_direct"] * delta_gamma
    complete_R = sum(direct_R) + p_norm * parameter[1] + q_norm * parameter[2]
    S_forcing = sum(reference["direct_S"]) + p_norm * parameter_rows.forcing[1] + q_norm * parameter_rows.forcing[2]
    S_initial = reference["initial_direct"] + p_norm * parameter_rows.initial[1] + q_norm * parameter_rows.initial[2]
    S = upper_bound(max(S_forcing, S_initial))
    largest_delta = upper_bound(max(maximum(delta_z), phase_delta))
    updated_jacobian = Dict("global_bound" => jacobian["global_bound"] + mixed * largest_delta)
    bounds = scalar_inverse_bounds(complete_R, S, updated_matching, boundary, energy, updated_adjoint, updated_jacobian)
    if !all(isguaranteed, residual_integrals) ||
       !all(isguaranteed, (delta_b, delta_departure, delta_gamma, p_norm, q_norm))
        Base.error("The transferred matching and adjoint bounds have no guaranteed enclosure.")
    end

    return (; bounds, matrix, inverse, determinant, parameter_rows, parameter,
        residual_integrals, perturbation_squared, delta_b, delta_departure, delta_gamma,
        direct_R, R, R_tail, p_norm, q_norm, S_forcing, S_initial,
        b_L2 = updated_matching["b_L2"], jacobian_bound = updated_jacobian["global_bound"])
end


# Bound the change of the energy estimate caused by refining the connection polynomial.
function connection_energy_change(reference, updated, energy, periodic, derivatives; α)

    C_B = interval(Float64, periodic["bounds"].CB)
    C_t = interval(Float64, derivatives.Ct)
    C_star = C_B / C_t
    gamma1 = interval(Float64, derivatives.gamma1)
    delta_w = Interval{Float64}[]
    weighted_H1_squared = I"0"

    if !all(isequal_interval.(updated["edges"], reference["edges"]))
        error("The reference and refined profiles must have identical time grids.")
    end
    phase = abs(interval(Float64, updated["theta"][2] - reference["theta"][2]))
    K = updated["K"]
    degree = updated["degree"]
    edges = updated["edges"]
    gram = chebyshev_gram(degree)

    for piece in 1:length(edges) - 1
        # Subtract the two profiles in extended precision before estimating their norm.
        old = connection_candidate_piece(reference, piece; bound_type = BigFloat)
        old = extend_connection_polynomial(old, reference["K"], K, degree)
        new = refined_piece(updated, piece)
        difference = interval(Float64, new - old)
        C = reshape(coefficients(difference), degree + 1, :)
        push!(delta_w, rigorous_supremum_norm(C, K, 0))
        half_width = interval(Float64, (edges[piece + 1] - edges[piece]) / interval(big(2)))
        weight = exp(I"2" * α * interval(Float64, edges[piece + 1]))
        weighted_H1_squared += weight * half_width * chebyshev_spatial_integral(difference, K, 1, gram)
    end
    if !all(iszero, updated["nodes/$(length(edges))"]) ||
       !(updated["tail"] == reference["tail"] == "zero")
        error("Both finite candidates must have zero tails, with a zero final refined node.")
    end

    # The shift in the orbit adds ‖γ̇‖₀ times the change in phase.
    delta_z = delta_w .+ gamma1 * phase
    margins = energy["margins"] - C_star * delta_z[1:length(energy["margins"])]
    tail_delta = interval(maximum(sup, delta_z[length(margins) + 1:end]))
    tail_margin = energy["tail_margin"] - C_star * tail_delta
    finite_margin = interval(minimum(inf, margins))
    global_margin = interval(min(inf(finite_margin), inf(tail_margin)))
    if !all(x -> isguaranteed(x) && iscommon(x), margins) ||
       !(isguaranteed(tail_margin) && iscommon(tail_margin)) ||
       !(inf(global_margin) > sup(α / I"2"))
        error("The transferred coercivity bound must exceed α/2. Found c = $global_margin, α/2 = $(α / I"2").")
    end
    difference_H1 = sqrt(weighted_H1_squared)
    if !isguaranteed(difference_H1)
        error("The weighted H¹ change in the candidate has no guaranteed enclosure.")
    end

    return Dict("margins" => margins, "finite_margin" => finite_margin,
        "tail_margin" => tail_margin, "global_margin" => global_margin,
        "delta_z" => delta_z, "phase" => phase,
        "difference_H1" => difference_H1, "Cstar" => C_star, "alpha" => α)
end


# Check the three coercivity bounds stated for the excursion, late return, and tail.
# On the tail the remaining time-dependent loss is Cstar*‖w(t)‖₀.
function connection_coercivity_bounds(energy, phase, weight_start)

    if !(1 < weight_start <= length(energy["margins"]))
        error("The index $weight_start for t_Q must split the finite coercivity cells into two parts.")
    end

    # The three bounds correspond to t ≤ t_Q, t_Q < t ≤ t_* and t > t_*.
    if !all(x -> isguaranteed(x) && iscommon(x), energy["margins"]) ||
       !(isguaranteed(phase.periodic_margin) && iscommon(phase.periodic_margin))
        error("The finite, middle and periodic coercivity estimates need finite, nonempty, guaranteed intervals.")
    end
    finite = interval(minimum(inf, energy["margins"][1:weight_start-1]))
    middle = interval(minimum(inf, energy["margins"][weight_start:end]))
    periodic = phase.periodic_margin
    if !(inf(finite) > sup(I"0.00249999"))
        error("On [0,t_Q], c = $finite. Required c > 0.00249999.")
    end
    if !(inf(middle) > sup(I"0.00349889"))
        error("On (t_Q,t_*], c = $middle. Required c > 0.00349889.")
    end
    if !(inf(periodic) > sup(I"0.00399719"))
        error("On the periodic tail, c = $periodic. Required c > 0.00399719.")
    end

    return (; finite, middle, periodic, Cstar = energy["Cstar"])
end


# Bound the changes of the departure and orbit-tangent vectors in the boundary equation.
function boundary_difference(updated, reference, name)

    order = name == "departure" ? "departure_K" : "gamma_K"
    K = max(updated[order], reference[order])
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(K)))
    values = zeros(Interval{BigFloat}, length(positions))

    # Subtract the two traces on the same spatial index set.
    for (data, sign) in ((updated, interval(big(1))), (reference, interval(big(-1))))
        profile = real.(coefficients(data[name * "_profile"]))
        add_spatial_field!(values, profile, data[order], positions, sign)
    end

    result = sqrt(interval(big(2)) * sum(abs2, values))
    result += updated[name * "_error"] + reference[name * "_error"]
    if !isguaranteed(result)
        error("The change in the $name boundary column has no guaranteed enclosure.")
    end

    return interval(Float64, result)
end


# Bound J_z:H¹→H⁻¹ for z(t) = γ(t + θ₂) + w(t) along the reference trajectory.
function connection_jacobian(reference, periodic, certificate)

    edges = reference["edges"]
    θ₂ = reference["theta"][2]
    degree = reference["degree"]
    Ω = certificate["frequency_enclosure"]
    ν = interval(Float64, periodic["nu"])
    bounds = certificate["bounds"]

    # On the infinite tail w = 0, so we start with the periodic bound.
    if reference["tail"] != "zero" || !all(iszero, reference["nodes/$(length(edges))"])
        error("The reference candidate needs a zero tail and a zero final node.")
    end
    C_J = bounds.CJ

    # Keep |k|∞ ≤ 16 and |n| ≤ 64 in Γ. Match the spatial modes of Γ and w.
    K₀ = 16
    M₀ = 64
    Γ = interval.(Float64, positive_coefficients(periodic["Gamma"], periodic["M"]))
    modes_Γ = spatial_modes(periodic["K"])
    modes_w = spatial_modes(reference["K"])
    low_Γ = [max(abs(k₁), abs(k₂)) <= K₀ for (k₁, k₂) in modes_Γ]
    low_w = [max(abs(k₁), abs(k₂)) <= K₀ for (k₁, k₂) in modes_w]
    if size(Γ, 2) != length(modes_Γ) || modes_Γ[low_Γ] != modes_w[low_w]
        error("The low spatial modes of Γ and w must agree.")
    end

    # The two spatial signs cancel the factor 1/2 in the estimate of J_z.
    # For |n| > M₀, include both temporal signs on the retained spatial modes.
    spatial = sum(coefficient_envelope(Γ[:, .!low_Γ]))
    temporal = I"2" * sum(abs, Γ[M₀+2:end, low_Γ])
    remainder_Γ = upper_bound(spatial + temporal)
    core = Γ[1:M₀+1, low_Γ]

    # Reuse the Fourier to Chebyshev conversion on intervals of the same length.
    prepared = nothing
    for j in 1:length(edges)-1
        center = (edges[j+1] + edges[j]) / I"2"
        width = (edges[j+1] - edges[j]) / I"2"
        if isnothing(prepared) || !isequal_interval(prepared.half_width, width)
            prepared = prepare_fourier_chebyshev(M₀, degree, Ω, width)
        end

        # Impose the endpoint values of w and add γ and w before taking absolute values.
        w = connection_candidate_piece(reference, j; bound_type = Float64)
        W = reshape(coefficients(w), degree + 1, length(modes_w))
        γ, tail = fourier_chebyshev_profile(core, center, θ₂, prepared)
        G = reshape(interval.(Float64, coefficients(γ)), degree + 1, :)
        Z = G + W[:, low_w]

        # Add the omitted modes of w and Γ and the Chebyshev tail of γ.
        remainder = sum(coefficient_envelope(W)[.!low_w]) + remainder_Γ + interval(Float64, sum(tail))
        C_J = max(C_J, upper_bound(ν + sum(coefficient_envelope(Z)) + remainder))
    end

    # Account for the error between Γ and the exact periodic profile.
    loss = (I"1" + sqrt(I"2")) * bounds.CB * bounds.radius

    return Dict("global_bound" => upper_bound(C_J + loss))
end
