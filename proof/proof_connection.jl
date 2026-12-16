if !isdefined(@__MODULE__, :spatial_modes)
    include("list_functions.jl")
end

# Profiles, adjoint defects and coercivity along the connection.
include("compute_profiles.jl")
include("compute_coercivity.jl")
include("compute_adjoints.jl")

# The two matching equations and the inverse of DF.
include("compute_matching.jl")
include("compute_green.jl")
include("compute_inverse.jl")

# The finite and exponential parts of the Newton residual.
include("compute_tail.jl")
include("compute_polynomial_residual.jl")
include("compute_tail_residual.jl")
include("compute_newton_bound.jl")


# For z̄(t) = γ(t + θ̄₂) + w̄(t), enclose DF(θ̄,w̄)⁻¹ and its action on F(θ̄,w̄).
# These give K_F and Y in the radius test of Proposition 4.10.
function proof_connection(periodic_certificate = nothing, bundle_certificate = nothing,
    chart_certificate = nothing)

    directory = joinpath(@__DIR__, "..", "data")

    #### Periodic orbit, Floquet pair and unstable chart

    if isnothing(periodic_certificate)
        periodic_certificate = load(joinpath(directory, "bounds_periodic.jld2"), "result")
    end
    if isnothing(bundle_certificate)
        bundle_certificate = load(joinpath(directory, "bounds_floquet.jld2"), "result")
    end
    if isnothing(chart_certificate)
        chart_certificate = load(joinpath(directory, "bounds_parameterization.jld2"), "result")
    end
    if !(periodic_certificate["existence_proved"] && bundle_certificate["existence_proved"]) ||
       !(bundle_certificate["index_proved"] && chart_certificate["existence_proved"])
        error("The connection requires a validated orbit, Floquet pair with its index count, and unstable chart.")
    end
    check_proof_centers(directory, periodic_certificate, bundle_certificate, chart_certificate)

    # The adjoints were computed along the reference trajectory. The Newton datum is evaluated at the candidate.
    result = jldopen(joinpath(directory, "connection_reference.jld2"), "r") do reference
        jldopen(joinpath(directory, "connection.jld2"), "r") do candidate
            jldopen(joinpath(directory, "connection_adjoints.jld2"), "r") do adjoints
                connection_bounds(reference, candidate, adjoints, directory,
                    periodic_certificate, bundle_certificate, chart_certificate)
            end
        end
    end

    jldsave(joinpath(directory, "bounds_connection.jld2"); result)
    println("q₂ = ", result.inverse.q2, ", c_conn − α/2 = ", result.inverse.threshold)
    println("K_F = ", result.inverse.KF, ", Y = ", result.bounds.Y)
    println("r = ", result.bounds.radius, ", p(r) = ", result.bounds.radii_polynomial,
        ", Z₂r = ", result.bounds.contraction)

    return result
end


# Bound the inverse about the reference connection, transfer it to w̄, and enclose Y.
function connection_bounds(reference, candidate, adjoints, directory,
    periodic_certificate, bundle_certificate, chart_certificate)

    #### Adjoint profiles and their common unstable exponent

    periodic = load(joinpath(directory, "periodic_orbit.jld2"))
    bundle = load(joinpath(directory, "floquet_pair.jld2"))
    λ̄ = unstable_rate(bundle["lambda"])
    for certificate in (periodic_certificate, bundle_certificate, chart_certificate)
        check_unstable_center(certificate, λ̄)
    end
    periodic["rates"] = rates_at_unstable_center(periodic["rates"], λ̄)
    chart = load(joinpath(directory, "parameterization.jld2"))
    tail = load(joinpath(directory, "connection_adjoint_tail.jld2"))
    numerical = load(joinpath(directory, "green.jld2"))
    # The unstable Green kernel and the adjoint change of coordinates both use the stored λ̄₋₁.
    rates = rates_at_unstable_center(tail["rates"], λ̄)
    tail["rates"] = rates
    parameters = load(joinpath(directory, "parameters.jld2"), "connection")
    edges = adjoints["edges"]
    count = adjoints["number_fields"]
    # start indexes t_*. The earlier edges join_index and weight_start mark the tail of w̄ and t_Q.
    start = check_connection_data(reference, candidate, adjoints, tail, numerical,
        parameters, λ̄, bundle_certificate["index"].alpha)

    #### Periodic coercivity and adjoints on [t_*,∞)

    derivatives = orbit_derivative_bounds(periodic, periodic_certificate)
    w_H1 = connection_H1_norm(reference, parameters.α)
    change = observation_change(periodic, tail, periodic_certificate)
    observations = tail_observation_bounds(periodic, tail, periodic_certificate)

    # At the candidate phase, the same physical adjoint has Fourier multiplier exp(inΩ(θ_ref − θ̄₂)).
    adjoint_phase = connection_adjoint_phase(tail, candidate,
        periodic_certificate, derivatives, change)
    if !(sup(adjoint_phase.phase_loss) < inf(I"5.72e-11"))
        error("Phase translation costs $(adjoint_phase.phase_loss), exceeding the permitted bound 5.72e-11.")
    end
    # The loss from linearizing along γ + w on the tail is bounded by C_* sup_{t ≥ t_*} ‖w(t)‖₀.
    tail_norms = connection_tail_norms(reference, parameters.α, start)
    tail_energy = connection_tail_coercivity(tail, periodic_certificate, change,
        tail_norms, derivatives, length(periodic["observations"]))
    # At t_* the last Chebyshev piece and the periodic formula share the same adjoint value.
    terminal = terminal_connection_observations(tail, adjoints["K"],
        periodic_certificate["frequency_enclosure"], tail_energy.common_scale)
    node = adjoints["nodes/$(length(edges))"]
    if !all(iscommon, terminal) || !issubset_interval(vec(terminal), node)
        error("The last adjoint node must enclose the periodic terminal value at t_* = $(tail["join_time"]).")
    end
    tail_bounds = connection_tail_estimates(tail, tail_energy, tail_norms, derivatives, observations)
    common = return_coercivity_data(tail, tail_energy, periodic_certificate, change)
    # For t > t_Q, Q = I on the analytical observations. In stored coordinates we undo the mixing and scaling.
    coordinates = (; rates = interval.(Float64, rates),
        inverse_correction = inverse_tail_correction(interval.(Float64, tail["correction"])),
        scales = interval(Float64, tail_energy.common_scale) .* interval.(Float64, tail["amplitudes"]),
        join_time = tail["join_time"], weight = interval(Float64, tail_energy.reference_weight))

    #### Coercivity, adjoint defects and matching on [0,t_*]

    # The pairings at t = 0 give the boundary entries of M.
    reference_initial = connection_initial_data(reference, adjoints, periodic, bundle, chart,
        periodic_certificate, chart_certificate, derivatives, w_H1; rates, radius_limit = parameters.radius_limit)
    reference_edges = reference["edges"]
    θ₂ = reference["theta"][2]
    energy_pieces = NamedTuple[]
    adjoint_pieces = NamedTuple[]
    matching_pieces = NamedTuple[]
    # H[piece,j] bounds ‖η_j‖_{L∞H¹}, the dual norm for pairing with H⁻¹ forcing.
    H = zeros(Interval{Float64}, length(edges) - 1, count)

    for piece in 1:length(edges) - 1
        if piece < parameters.return_start
            # Excursion: Rump's test for the finite spatial matrix with the chosen observations.
            energy = finite_connection_coercivity(reference, adjoints, periodic,
                periodic_certificate, piece, parameters)
        elseif piece < parameters.weight_start
            # Return up to t_Q: fit the weighted adjoints to the periodic profiles on each cell.
            energy = return_connection_coercivity(reference, adjoints, common, piece)
        else
            # From t_Q to t_*: compare the integrated adjoints themselves with the periodic profiles.
            energy = identity_connection_coercivity(reference, adjoints, common, piece, coordinates)
        end
        push!(energy_pieces, energy)

        # The defect rⱼ measures how closely the saved ηⱼ solves the adjoint equation along γ + w.
        orbit = connection_orbit_piece(periodic, periodic_certificate, reference_edges, θ₂, piece)
        defect = connection_adjoint_piece(reference, adjoints, orbit, periodic_certificate,
            derivatives, piece; α = parameters.α, rates)
        push!(adjoint_pieces, defect)

        # The phase derivative of γ gives the forcing b in the second matching column.
        orbit_t = connection_orbit_piece(periodic, periodic_certificate, reference_edges, θ₂, piece;
            derivative = 1)
        parameter = connection_parameter_piece(reference, orbit_t, periodic_certificate,
            derivatives, piece; α = parameters.α)
        push!(matching_pieces, connection_matching_piece(adjoints, parameter, piece; rates))
        H[piece, :] = connection_source_norms(adjoints, piece)
        println("Coercivity and adjoints: ", piece, "/", length(edges) - 1)
        GC.gc()
    end

    #### Matching matrix and inverse bound for the reference connection

    energy = connection_energy_bounds(energy_pieces, tail_energy, count)
    adjoint = connection_adjoint_bounds(adjoint_pieces, tail_bounds, rates)
    matching = connection_matching_bounds(matching_pieces, reference_initial.initial,
        tail_bounds, edges, rates)

    # Bound the error of the saved Green profiles for the forcing ⟨ηⱼ,b⟩.
    green = connection_green_error(numerical["matching"], matching_pieces,
        reference_initial.initial, tail_bounds; rates)

    # Bound J_z on the sum of the periodic orbit and the reference profile.
    jacobian = connection_jacobian(reference, periodic, periodic_certificate)

    # The unstable and neutral rows determine θ₁ and θ₂. All 17 rows enter the estimates for Qℛ and Q𝒮.
    inverse_reference = connection_inverse(matching, adjoint, reference_initial.boundary,
        jacobian, energy, H, green, reference_initial.initial, tail_bounds)

    #### Transfer to the refined trajectory and its exponential tail

    # On each cell, ‖w̄ − w_ref‖₀ and the change in θ₂ bound the change of the linearization.
    energy_change = connection_energy_change(reference, candidate, energy,
        periodic_certificate, derivatives; α = parameters.α)
    # The initial residual is v̄₀ = w̄(0) + γ(θ̄₂) − P(θ̄₁,0). Its two parameter derivatives enter M.
    initial = connection_initial_data(candidate, adjoints, periodic, bundle, chart,
        periodic_certificate, chart_certificate, derivatives,
        w_H1 + energy_change["difference_H1"]; rates, radius_limit = parameters.radius_limit)
    # At the candidate join, w̄ changes from a Chebyshev polynomial to a sum of exponentials.
    physical = connection_physical_tail(load(joinpath(directory, "connection_tail.jld2")),
        candidate, periodic_certificate; α = parameters.α)
    if !(physical["join_index"] == parameters.join_index == numerical["join_index"])
        error("The physical tail starts at index $(physical["join_index"]), expected $(parameters.join_index) in both the connection and the Green data.")
    end
    transferred_energy, nonlinear_increase = connection_tail_energy(physical,
        reference, energy_change, derivatives)

    # Subtract the transfer losses from c on [0,t_Q], (t_Q,t_*] and (t_*,∞).
    coercivity = connection_coercivity_bounds(transferred_energy, adjoint_phase,
        parameters.weight_start)
    initial.boundary["nonlinear_bound"] += nonlinear_increase
    inverse = transferred_green_bounds(transferred_energy, initial.initial, initial.boundary,
        inverse_reference, matching, adjoint, reference_initial.initial, reference_initial.boundary,
        derivatives, w_H1, tail_bounds, jacobian)
    inverse = Dict(string(k) => v for (k, v) in pairs(inverse))
    inverse["radius_limit"] = initial.boundary["radius_limit"]

    #### Newton correction on the finite trajectory

    candidate_edges = candidate["edges"]
    # Norm of the fixed Green approximation after application of Q.
    fixed = connection_fixed_observations(numerical, energy, initial.initial,
        candidate_edges, coordinates, tail_bounds.envelope)

    # The two signed integrals will be added to ⟨ηⱼ(0),v̄₀⟩ before applying the matching inverse.
    integrals = zeros(Interval{Float64}, 2)
    forcing_squared = I"0"
    inherited_squared = I"0"
    green_error = I"0"
    # The orbit frequency is fixed. Reuse the conversion for pieces of the same degree and half-width.
    conversions = Dict()

    for piece in 1:length(candidate_edges) - 1
        if piece < parameters.join_index
            # On this piece f̄ = ∂ₜw̄ + J_γ w̄ + B(w̄,w̄), with γ evaluated at t+θ̄₂.
            residual = connection_residual_piece(candidate, adjoints, periodic,
                periodic_certificate, derivatives, piece; conversions, rates)
            pairing = residual.pairing
            integrals += pairing["complete_integrals"]
            # The cell interiors are disjoint. Add squared L² bounds with e^(αt) bounded at the right endpoint.
            weight = exp(parameters.α * interval(Float64, residual.right))
            forcing_squared += (weight * residual.polynomial_L2)^2
            inherited_squared += (weight * residual.error_L2)^2
        else
            # Extend the polynomial forcing by zero. Its stable Green components still propagate past the join.
            pairing = Dict("pairings" => [zeros(Interval{Float64}, Chebyshev(0)) for _ in 1:count],
                "error_L2" => zeros(Interval{Float64}, count), "rates" => matching["rates"],
                "left" => candidate_edges[piece], "right" => candidate_edges[piece + 1])
        end
        local_green = connection_residual_green(pairing, inverse_reference,
            matching, numerical["f_green"], piece)
        green_error += local_green.error
        println("Residual and Green defect: ", piece, "/", length(candidate_edges) - 1)
        GC.gc()
    end

    #### Residual on the exponential tail and final radius

    # Evaluate the linear residual of the slowest exponential separately to retain its cancellation.
    leading = connection_leading_tail(physical, periodic, periodic_certificate, derivatives)
    other = connection_other_tail(physical, periodic, periodic_certificate, derivatives)
    nonlinear = connection_tail_nonlinear(physical, transferred_energy["Cstar"])

    # The endpoint correction contributes on the last polynomial piece.
    endpoint = connection_endpoint_residual(physical, candidate, periodic,
        periodic_certificate, derivatives)
    residual_tail = connection_tail_residual(physical, leading, other, nonlinear, endpoint)

    # Y includes K_F times the tail and join errors. Test Y + Z₂r²/2 < r and Z₂r < 1.
    bounds = connection_newton_bound(inverse, inverse_reference, initial, fixed,
        numerical, residual_tail, integrals, forcing_squared, inherited_squared, green_error;
        radius = parameters.radius)
    # The validated departure stays inside the chart and away from the periodic orbit itself.
    θ₁ = abs(candidate["theta"][1])
    if !(isguaranteed(θ₁) && iscommon(θ₁) && sup(θ₁ + bounds.radius) < 1 && inf(θ₁) > sup(bounds.radius))
        error("The departure interval |θ₁| ± r must lie in (0,1). Found |θ₁| = $θ₁ and r = $(bounds.radius).")
    end

    return (; bounds, inverse = inverse["bounds"], tail = residual_tail,
        coercivity = transferred_energy["global_margin"], unstable_rate = λ̄,
        coercivity_intervals = coercivity, adjoint_phase,
        weight_cutoff = edges[parameters.weight_start], existence_proved = true)
end


############ Connection grids, phase and Floquet rates ############

# Verify that the orbit shift, weight and Floquet blocks refer to the same adjoints.
# Return the node at t_* on the reference connection grid.
function check_connection_data(reference, candidate, adjoints, tail, numerical, parameters, λ̄, α)

    edges = adjoints["edges"]
    reference_edges = reference["edges"]
    matching = numerical["matching"]
    rates = tail["rates"]

    # The finite observations cover [0,t_*]. The weight changes at an earlier node.
    if !(1 < parameters.return_start < parameters.weight_start < length(edges)) ||
       !isequal_interval(last(edges), tail["join_time"])
        error("The adjoint grid must include the fitted return and t_Q and end at t_* = $(tail["join_time"]).")
    end
    if length(reference_edges) < length(edges) ||
       !all(isequal_interval.(edges, reference_edges[1:length(edges)]))
        error("The reference connection and the adjoints must share the same edges through t_*.")
    end

    # The exact integration edges are stored with the candidate. The Green nodes are in Float64.
    if Float64.(mid.(candidate["edges"])) != Float64.(mid.(numerical["edges"])) ||
       !all(isequal_interval.(matching.edges, edges))
        error("The numerical Green data use different time nodes from the connection or the adjoints.")
    end
    if !(isequal_interval(parameters.α, α) && isequal_interval(parameters.α, matching.alpha))
        error("The Floquet, connection and matching estimates require a common weight α = $(parameters.α).")
    end

    # All adjoint and Green rows use the same unstable exponent and the same phase at t_*.
    if adjoints["number_fields"] != length(tail["observations"]) ||
       !all(isequal_interval.(tail["theta"], reference["theta"]))
        error("The finite and periodic adjoint data must have the same row count and reference phase.")
    end
    for saved_rates in (adjoints["rates"], matching.rates)
        if !all(isequal_interval.(rates_at_unstable_center(saved_rates, λ̄), rates))
            error("The Floquet exponents used for the finite adjoints, tail and Green data must agree.")
        end
    end

    return length(edges)
end


if abspath(PROGRAM_FILE) == @__FILE__
    proof_connection()
end
