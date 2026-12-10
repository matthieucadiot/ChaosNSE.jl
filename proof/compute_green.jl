############ Green estimates for the matching and residual equations ############

# Certify the saved Green approximation for the matching forcing.
# Return its piecewise profiles, endpoint values, and propagated defect bounds.
function connection_green_error(approximation, records, initial, tail; rates)

    if !all(isequal_interval.(initial["rates"], rates)) ||
       !all(record -> all(isequal_interval.(record.rates, rates)), records)
        Base.error("The initial data and every finite adjoint record must use the same Floquet rates.")
    end
    rates = interval.(Float64, rates)
    edges = approximation.edges
    α = approximation.alpha
    blocks = tail_blocks(rates)
    if !(length(records) == length(edges) - 1) ||
       !isequal_interval(last(edges), tail.join_time) ||
       !all(iszero, approximation.nodes[end, 1:2])
        Base.error("The Green grid must cover every finite interval through t_* with zero terminal values in rows 1 and 2.")
    end
    errors = Interval{Float64}[]
    profiles = Sequence[]

    # Reconstruct the low coefficients from the shared endpoint values.
    for j in eachindex(records)
        interior = approximation.interior_profiles[j]
        profile = connection_chebyshev_piece(interior, approximation.nodes[j, :], approximation.nodes[j + 1, :])
        push!(profiles, profile)
    end

    # A scalar block uses one profile. A conjugate pair uses u₁ + i u₂.
    fields = unpack.(profiles)
    for block in blocks
        j = first(block)
        λ = complex(rates[block, j]...)
        residual_squared = I"0"

        for piece in eachindex(records)
            profile = complex(fields[piece][block]...)
            forcing = complex(records[piece].pairings[block]...)
            H1 = sqrt(sum(abs2, records[piece].H1_uniform[block]))
            # Pair the error in b with η in H¹ to bound the missing part of the scalar forcing.
            forcing_error = H1 * records[piece].parameter_bounds.error_L2
            result = green_piece_error(profile, forcing, λ, edges[piece], edges[piece + 1], α, forcing_error)
            residual_squared += result.error^2
        end

        # Stable blocks start at ⟨η(0),γ̇⟩. The other two blocks use the condition at infinity.
        value = complex(initial["pairings"][block, 2]...)
        node = complex(approximation.nodes[1, block]...)
        initial_error = j <= 2 ? I"0" : abs(value - node)
        tail_error = sqrt(sum(abs2, tail.pairing_L2[block]))
        error = green_halfline_error(residual_squared, tail_error, initial_error, λ, α; backward = j <= 2)
        push!(errors, error)
    end

    if !all(isguaranteed, errors)
        Base.error("The block Green defects have no guaranteed enclosure.")
    end

    return Dict("profiles" => profiles, "nodes" => approximation.nodes,
        "errors" => errors, "blocks" => blocks)
end


# Certify one piece of the fixed Green approximation to the residual pairings.
function connection_residual_green(pairing, reference, matching, numerical, piece)

    constants = piece_green_constants(pairing, reference, matching, piece)
    if !(size(numerical.fields, 2) == length(pairing["pairings"])) ||
       !(size(numerical.nodes) == (size(numerical.fields, 1) + 1, size(numerical.fields, 2))) ||
       !all(iszero, numerical.nodes[end, 1:2])
        Base.error("The Green fields and nodes must cover every pairing, with zero terminal values in rows 1 and 2.")
    end
    degree = max(maximum(order, numerical.fields[piece, :]), maximum(order, pairing["pairings"]))
    fixed = fixed_green_piece(numerical.fields[piece, :], numerical.nodes[piece, :],
        numerical.nodes[piece + 1, :]; degree)
    fields = unpack(fixed.profile)
    half_width = interval(Float64, (pairing["right"] - pairing["left"]) / interval(big(2)))
    errors = Interval{Float64}[]
    bounds = Interval{Float64}[]

    # Keep the signs of the profile and its forcing in each complex block.
    for (k, block) in enumerate(reference["groups"])
        j = first(block)
        profile = complex(fields[block]...)
        forcing = complex(pairing["pairings"][block]...)
        rate = complex(pairing["rates"][block, j]...)
        # The scalar defect is u′−λu−⟨η,f⟩. Both members of a conjugate pair enter u.
        residual = green_polynomial_residual(profile, forcing, rate, half_width)

        # Apply the Green bound for a source supported on this piece.
        polynomial_error = scalar_chebyshev_L2(residual, half_width)
        error = polynomial_error + sqrt(sum(abs2, pairing["error_L2"][block]))
        push!(errors, error)
        push!(bounds, constants[k] * error)
        println("Rows ", block, ": polynomial defect ", polynomial_error,
            "; contracted contribution ", bounds[end])
    end

    error = sum(bounds)
    if !(all(isguaranteed, errors) && isguaranteed(error))
        Base.error("The residual Green defect on piece $piece has no guaranteed enclosure.")
    end

    return (; error, errors, profile = fixed.profile)
end


# Weighted scalar Green gains for one time interval and the saved Floquet blocks.
function piece_green_constants(pairing, reference, matching, piece)

    if !all(isequal_interval.(matching["rates"], pairing["rates"]))
        error("The matching and forcing profiles have different Floquet rates.")
    end
    finite_count = length(matching["edges"]) - 1
    if !(1 <= piece)
        error("The Green piece index must be positive. Found $piece.")
    end
    if piece <= finite_count
        if !isequal_interval(pairing["left"], matching["edges"][piece]) ||
           !isequal_interval(pairing["right"], matching["edges"][piece + 1])
            error("Forcing and matching endpoints differ on piece $piece.")
        end

        # Use the indicator of this piece as the source in the Schur estimate.
        widths = reference["widths"]
        source = [index == piece ? I"1" : I"0" for index in reference["piece_indices"]]
        Q = reference["Q"]
    else
        join_time = last(matching["edges"])
        count = piece - finite_count
        if !isequal_interval(pairing["left"] - join_time, interval(BigFloat, count - 1)) ||
           !isequal_interval(pairing["right"] - pairing["left"], interval(big(1)))
            error("Past the adjoint join, Green piece $piece must occupy the specified unit interval.")
        end

        # Past the adjoint join the finite grid is extended in unit time steps.
        widths = vcat(reference["widths"], fill(I"1", count))
        source = zeros(Interval{Float64}, length(widths))
        source[end] = I"1"
        Q = vcat(reference["Q"], repeat(transpose(reference["Q_tail"]), count, 1))
    end
    if !(length(widths) == length(source) == size(Q, 1))
        error("The kernel widths, source and observation envelopes must have one entry per cell.")
    end
    α = interval(Float64, matching["alpha"])
    # The defect is measured in unweighted L² on this piece. Its output is measured
    # after Q on the whole half-line, with the weight e^{αt}.
    weight = exp(α * interval(Float64, pairing["right"]))
    constants = Interval{Float64}[]
    for (j, block) in enumerate(reference["groups"])
        inverse = scalar_green_schur(widths, Q[:, j], source, reference["Q_tail"][j], I"0",
            reference["beta"][j], first(block) > 2)
        push!(constants, weight * inverse)
    end

    return constants
end


# Uniform H¹ norms of the adjoint rows on one piece, for pairing with H⁻¹ forcing.
function connection_source_norms(adjoints, piece; subdivisions = 4)

    K = adjoints["K"]
    degree = adjoints["degree"]
    count = adjoints["number_fields"]
    subdivisions > 0 || error("The adjoint norm requires a positive number of subdivisions.")
    boxes = mince(interval(-1, 1), subdivisions)
    profile = connection_candidate_piece(adjoints, piece; bound_type = Float64)
    fields = reshape(coefficients(profile), degree + 1, length(spatial_modes(K)), count)
    norms = zeros(Interval{Float64}, count)

    # The Gram polynomial encloses ‖ηⱼ(t)‖₁² throughout the piece.
    for j in 1:count
        gram = connection_observation_gram(fields[:, :, j:j], K)

        for box in boxes
            value = connection_polynomial_range(gram, 1, box)[1]
            if !(isguaranteed(value) && iscommon(value) && sup(value) >= 0)
                error("The squared H¹ norm of adjoint $j on piece $piece has no finite nonnegative upper bound: $value.")
            end
            bound = sqrt(interval(sup(value)))
            norms[j] = interval(max(sup(norms[j]), sup(bound)))
        end
    end

    return norms
end


############ Weighted observations of the Newton correction ############

# Bound Q applied to the saved Newton-observation approximation on the whole half-line.
function connection_fixed_observations(numerical, energy, initial, edges, tail, envelope; subdivisions = 64)

    if !(subdivisions > 0)
        error("The observation integral needs a positive number of subdivisions. Found $subdivisions.")
    end
    rates = tail.rates
    count = size(rates, 1)
    join = interval(Float64, tail.join_time)
    if !iszero(first(edges))
        error("The connection grid must start at time zero.")
    end
    θ = numerical["theta"]
    initial_P = Sequence(interval.(Float64.(mid.(initial["pairings"][:, 1]))))
    f_green, b_green = numerical["f_green"], numerical["b_green"]
    α = numerical["matching"].alpha
    squared_values = Interval{Float64}[]
    b_squared_values = Interval{Float64}[]

    for piece in 1:length(edges)-1
        # Combine the two Green polynomials before applying Q.
        degree = max(maximum(order, f_green.fields[piece, :]), maximum(order, b_green.fields[piece, :]))
        f = fixed_green_piece(f_green.fields[piece, :], f_green.nodes[piece, :],
            f_green.nodes[piece + 1, :]; degree)
        b = fixed_green_piece(b_green.fields[piece, :], b_green.nodes[piece, :],
            b_green.nodes[piece + 1, :]; degree)
        profile = f.profile - θ[2] * b.profile
        left, right = edges[piece], edges[piece + 1]
        squared = I"0"
        b_squared = I"0"
        if piece <= length(energy["pieces"])
            local_energy = energy["pieces"][piece]
            intervals, choices = local_energy.intervals, local_energy.contractions
        else
            if !(inf(left - tail.join_time) >= 0)
                error("The periodic weights start at $(tail.join_time), beyond the left endpoint $left.")
            end
            intervals, choices = [(-1.0, 1.0)], [nothing]
        end
        check_connection_cover(intervals, -1, 1)
        length(choices) == length(intervals) || error("Each cell on piece $piece needs an observation weight.")
        for (item, choice) in zip(intervals, choices)
            number = max(1, ceil(Int, subdivisions * (item[2] - item[1]) / 2))
            for box in mince(interval(item[1], item[2]), number)
                # Recover the physical times corresponding to this normalized subcell.
                physical_left = left + (right - left) * (interval(BigFloat, inf(box)) + interval(big(1))) / interval(big(2))
                physical_right = left + (right - left) * (interval(BigFloat, sup(box)) + interval(big(1))) / interval(big(2))
                time_box = interval(Float64, inf(physical_left), sup(physical_right))
                width = interval(Float64, physical_right - physical_left)
                # After t_Q, the analytical identity undoes the mixing of the stored rows.
                # Before t_Q, use the same cell weight as in the coercivity calculation.
                if isnothing(choice) || get(choice, :representation, nothing) === :analytical_identity
                    Q = LinearOperator(analytical_observation_weight(tail, time_box - join))
                else
                    Q = LinearOperator(transpose(connection_weight_transpose(choice, box)))
                end
                value = Sequence(connection_polynomial_range(profile, count, box))
                # The departure θ₁ propagates from the left boundary in the stable rows.
                value += θ[1] * (connection_green_matrix(rates, time_box, I"0"; forward = true) * initial_P)

                # Integrate the squared weighted norm of each observation.
                contracted = Q * value
                weight = width * exp(I"2" * α * time_box)
                squared += weight * sum(abs2, coefficients(contracted))
                b_value = Q * Sequence(connection_polynomial_range(b.profile, count, box))
                b_squared += weight * sum(abs2, coefficients(b_value))
            end
        end
        if !(isguaranteed(squared) && isguaranteed(b_squared))
            error("The weighted observation integral on piece $piece has no guaranteed enclosure.")
        end
        push!(squared_values, squared)
        push!(b_squared_values, b_squared)
    end

    # Integrate the exponential continuation beyond the last node.
    join_time = interval(Float64, last(edges))
    p_join = coefficients(connection_green_matrix(rates, join_time, I"0"; forward = true) * initial_P)
    q_join = interval.(b_green.nodes[end, :])
    forcing_join = interval.(f_green.nodes[end, :])
    tail_data = connection_tail_kernel_data(rates, α, envelope)
    tail_bound = connection_newton_observation_tail(forcing_join, p_join, q_join, θ, join_time, tail_data)
    # Finite cells and the last half-line are disjoint, so their squared L² norms add.
    approximation_bound = sqrt(sum(squared_values) + tail_bound^2)
    b_tail = exp(α * join_time) * connection_tail_output_bound(
        [sum(abs2, q_join[block]) for block in tail_data.blocks], tail_data)
    b_norm = sqrt(sum(b_squared_values) + b_tail^2)
    if !isguaranteed(approximation_bound)
        error("The half-line Newton observation bound has no guaranteed enclosure.")
    end
    return Dict("approximation_bound" => approximation_bound, "b_norm" => b_norm,
        "theta" => θ, "initial_P" => coefficients(initial_P), "tail_bound" => tail_bound)
end
