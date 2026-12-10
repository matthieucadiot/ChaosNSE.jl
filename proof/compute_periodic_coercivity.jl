using SHA
if !isdefined(@__MODULE__, :spatial_modes)
    include("list_functions.jl")
end


############ Schur–Rump cover of the reference half-period ############

# Certify the Schur complement of Lemma 2.8, saving each completed cell when requested.
function periodic_coercivity(data, c; left = 0.0, right = sup(interval(Float64, π)), output = nothing)

    prepared = periodic_energy_data(data, c)
    if isnothing(output)
        return cover_periodic_energy(prepared, c; left, right)
    end

    # Keep the previous full cover available while this run writes its cells.
    checkpoint = tempname(dirname(output); cleanup = false) * ".jld2"
    println("Periodic coercivity checkpoint: ", checkpoint)
    energy = cover_periodic_energy(prepared, c; left, right, output = checkpoint)
    Base.Filesystem.rename(checkpoint, output)

    return energy
end


# Prepare the reference orbit and observations for the spatial Schur complement.
function periodic_energy_data(data, c)

    check_input_symmetries(data)
    Γ = positive_coefficients(data["Gamma"], data["M"])
    ψ = [positive_coefficients(v, data["observation_M"]) for v in data["observations"]]

    return prepare_energy(Γ, data["K"], ψ; target = sup(c))
end


# Save each completed interval so independent ranges can be checked and joined.
function cover_periodic_energy(prepared, c; left = 0.0, right = sup(interval(Float64, π)), output = nothing, resume = false)

    signature = periodic_energy_signature(prepared, c)
    intervals = Tuple{Interval{Float64}, Interval{Float64}, Interval{Float64}}[]
    certificates = NamedTuple[]
    start = left
    endpoint = right
    step = 0.001
    if !(0 <= start < endpoint <= sup(interval(Float64, π)))
        throw(ArgumentError("The requested periodic cover [$start,$endpoint] must lie in the reference half-period."))
    end

    energy = nothing

    if resume && output !== nothing && isfile(output)
        energy = load(output, "energy")
        check_periodic_energy_input(energy, prepared, c, signature)
        if !(inf(energy.start) == start && inf(energy.endpoint) == endpoint)
            error("Requested cover [$start,$endpoint]. Checkpoint covers [$(inf(energy.start)),$(inf(energy.endpoint))].")
        end
        intervals = energy.intervals
        certificates = energy.certificates
        left = inf(last(intervals)[2])
        step = 0.8 * inf(last(certificates).width)
    end

    while left < endpoint
        step = min(step, (endpoint - left) / 2)
        center = left + step
        values = energy_at_time(prepared, center)
        # First choose a width numerically. Only the two interval Rump tests certify the cell.
        if !periodic_energy_trial(prepared, values, 0.0, c)
            bounds = periodic_energy_bounds(prepared, values, 0.0, c)
            error("Periodic test failed at τ = $center. c + loss = $(bounds.bound), tail budget = $(prepared.tail_budget), " *
                  "required finite eigenvalue bound = $(bounds.nonlinear).")
        end
        lower = 0.0
        upper = 0.02

        for _ in 1:12
            width = (lower + upper) / 2

            if periodic_energy_trial(prepared, values, width, c)
                lower = width
            else
                upper = width
            end
        end

        width = 0.95 * lower
        certificate = periodic_energy_check(prepared, values, width, c)

        # Halve the trial width until both endpoints pass the rigorous test.
        while !certificate.proved
            width /= 2
            if !(width > 1e-8)
                error("Periodic coercivity at τ = $center failed at width $(2width) and c = $c ($(certificate.reason)).")
            end
            certificate = periodic_energy_check(prepared, values, width, c)
        end

        if !(sup(abs(interval(center) - interval(left))) <= width)
            step = width / 2
            if !(step > 1e-8)
                error("The certified cell of width $width about $center does not reach $left.")
            end
            continue
        end

        # Use the lower endpoint of center + width so the next cell starts inside the certified interval.
        right = min(endpoint, inf(interval(center) + interval(width)))
        if !(right > left)
            error("The certified cell has endpoints $left and $right. The cover cannot advance.")
        end
        push!(intervals, (interval(left), interval(right), c))
        push!(certificates, (; center = interval(center), width = interval(width), certificate))
        left = right
        step = 0.8 * width

        energy = (; c, intervals, certificates, signature, method = :schur_rump,
                  N = prepared.N, K = prepared.K, M = prepared.M, Nplus = prepared.Nplus,
                  tail_budget = prepared.tail_budget, near_diagonal = prepared.nu .- prepared.raw_columns,
                  far_diagonal = prepared.nu - prepared.far_columns, schur_loss = prepared.schur_loss,
                  truncation_loss = prepared.remainder, source_K = prepared.source_K, source_M = prepared.source_M,
                  start = interval(start), endpoint = interval(endpoint), complete = left >= endpoint)

        if output !== nothing
            save_periodic_energy(output, energy)
        end
        println("Periodic Schur–Rump cells: ", length(intervals), "; endpoint: ", left, " / ", endpoint)
        flush(stdout)
    end

    check_periodic_energy_cover(energy)
    if !energy.complete
        error("The periodic cover stopped at $(inf(last(intervals)[2])). Required endpoint = $endpoint.")
    end

    return energy
end


############ Spatial estimates for one time cell ############

# Prepare the finite energy block, observation profiles, and omitted-mode bounds.
# The retained and outside modes are treated separately in the coercivity estimate.
function prepare_energy(C, source_K, fields; N = 32, K = 48, M = 96, target)

    ν = I"19" / I"500"
    full = interval.(Float64, C)
    Γ = truncate_coefficients(full, source_K, K, M)
    observations = [interval.(Float64, field) for field in fields]
    retained = spatial_modes(N)
    if !all(size(field, 2) == length(retained) for field in observations)
        throw(DimensionMismatch("Each periodic observation needs one column per retained spatial mode at N = $N."))
    end
    geometry = energy_geometry(retained, K)
    (; Nplus, tail_matrix, raw_columns, far_columns) = spatial_energy_tail(Γ, N, K, ν, target)

    # The Schur calculation uses the (K,M) projection. The discarded Hessian contributes to the spatial loss.
    remainder = I"0"

    for (j, (kx, ky)) in enumerate(spatial_modes(source_K))
        kk = interval(kx^2 + ky^2)

        for n in 0:size(full, 1) - 1
            if max(abs(kx), abs(ky)) > K || n > M
                multiplicity = n == 0 ? I"1" : I"2"
                remainder += kk * multiplicity * abs(full[n + 1, j]) / I"4"
            end
        end
    end

    # The cubic remainder for Γ̄ and the fifth-order remainder for ψ bound time variation.
    third = coefficient_envelope(Γ, 3)
    time_remainder = sum(interval(kx^2 + ky^2) * third[j] / I"4"
                         for (j, (kx, ky)) in enumerate(spatial_modes(K)))

    observation_remainder = Matrix{Interval{Float64}}(undef, length(retained), length(fields))

    for j in eachindex(fields)
        values = coefficient_envelope(observations[j], 5)

        for (i, (kx, ky)) in enumerate(retained)
            observation_remainder[i, j] = sqrt(I"2" / interval(kx^2 + ky^2)) * values[i]
        end
    end

    tail_margin = min(minimum(inf, ν .- raw_columns), inf(ν - far_columns))
    tail_budget = interval(target) + I"0.001"
    # Divide by the positive tail diagonal to bound the Schur complement on |k|∞ ≤ N.
    denominators = ν .- raw_columns .- tail_budget
    if !(sup(tail_budget) < tail_margin && minimum(inf, denominators) > 0)
        error("Schur tail bound = $tail_margin, budget = $tail_budget. " *
              "The minimum denominator must be positive and equals $(minimum(inf, denominators)).")
    end
    # Each row corresponds to an exterior mode h. Its squared coupling is bounded using d_h − tail_budget.
    tail_rows = vec(sum(tail_matrix; dims = 2))
    schur_loss = coefficients(LinearOperator(transpose(tail_matrix)) * Sequence(tail_rows ./ denominators))

    return (; Gamma = Γ, observations, retained, geometry, nu = ν, N, K, M, Nplus,
            raw_columns, far_columns, remainder, tail_margin, tail_budget, schur_loss,
            source_K, source_M = size(C, 1) - 1,
            time_remainder, observation_remainder, target)
end


# Evaluate the local Taylor data for the energy matrix at a chosen time.
function energy_at_time(data, t)

    Γ = data.Gamma
    observations = data.observations
    retained = data.retained
    K = data.K
    # B uses orders 0 through 2 for Γ̄. Each column of V uses orders 0 through 4 for ψ̄ⱼ.
    rows = maximum(field -> size(field, 1), observations; init = size(Γ, 1))
    factors = fourier_evaluation_factors(rows - 1, t, 4)
    gamma_taylor = fourier_values(Γ, view(factors, 1:size(Γ, 1), 1:3))
    all(isguaranteed, gamma_taylor) || error("The orbit Taylor coefficients at τ = $t have no guarantee.")
    B = [convection_from_geometry(spatial_table(gamma_taylor[:, r], K), data.geometry) for r in 1:3]
    all(b -> all(isguaranteed, b), B) || error("The convection matrix coefficients at τ = $t have no guarantee.")
    V = [Matrix{Interval{Float64}}(undef, length(retained), length(observations)) for r in 0:4]

    for j in eachindex(observations)
        field = observations[j]
        values = fourier_values(field, view(factors, 1:size(field, 1), :))

        for (i, (kx, ky)) in enumerate(retained)
            weight = sqrt(I"2" / interval(kx^2 + ky^2))

            for r in 1:5
                V[r][i, j] = weight * values[i, r]
            end
        end
    end

    # Subtract the spatial Schur loss, then choose P for the finite Rump test (Lemma 2.8).
    center = mid.(B[1]) + mid.(V[1]) * transpose(mid.(V[1]))
    center += Diagonal(fill(mid(data.nu) - data.target - sup(data.remainder), length(data.retained)))
    center -= Diagonal(mid.(data.schur_loss))
    # The midpoint Cholesky factor only supplies the change of coordinates for Rump’s test.
    factor = cholesky(Symmetric(center))
    P = interval.(inv(factor.U))
    energy = energy_coefficients(B, V, P, data.nu, data.schur_loss)
    observation_remainder = sqrt(sum(abs2, transpose(abs.(P)) * data.observation_remainder))

    return (; energy..., observation_remainder)
end


# Bounds for every time in the cell: affine terms stay in the finite matrix,
# and the remaining Taylor coefficients and profile truncation are bounded in norm.
function periodic_energy_bounds(data, center, width, c)

    h = interval(width)
    if !(isguaranteed(h) && isthin(h) && inf(h) >= 0)
        throw(ArgumentError("The periodic cell needs a guaranteed nonnegative point half-width. Received $h."))
    end
    # The loss in the original spatial energy is the truncation of Γ̄ plus its cubic time remainder.
    loss = data.remainder + h^3 * data.time_remainder
    bound = c + loss
    nonlinear = energy_taylor_remainder(center, h, bound)

    return (; h, loss, bound, nonlinear)
end


# Width selection is numerical only; periodic_energy_check certifies the chosen cell.
function periodic_energy_trial(data, center, width, c)

    bounds = periodic_energy_bounds(data, center, width, c)

    if !(iscommon(bounds.bound) && iscommon(data.tail_budget) && sup(bounds.bound) < inf(data.tail_budget))
        return false
    end

    (; A, derivative, metric) = center.numerical

    for sign in (-1, 1)
        matrix = A + sign * width * derivative - sup(bounds.bound) * metric
        matrix -= Diagonal(fill(sup(bounds.nonlinear), size(matrix, 1)))
        factor = cholesky(Symmetric(matrix); check = false)

        if !issuccess(factor)
            return false
        end
    end

    return true
end


# Rump positivity at both affine endpoints and convexity prove the whole time cell.
# The near-tail denominators use tail_budget, which must exceed c plus every loss.
function periodic_energy_check(data, center, width, c)

    (; h, loss, bound, nonlinear) = periodic_energy_bounds(data, center, width, c)

    if !(iscommon(bound) && iscommon(data.tail_budget) && sup(bound) < inf(data.tail_budget))
        return (; proved = false, reason = :spatial_tail)
    end

    certificates = NamedTuple[]

    for sign in (-1, 1)
        A = center.coefficients[1] + interval(sign) * h * center.coefficients[2]
        A -= bound * center.metric
        certificate = positive_definite(A; lower_bound = nonlinear)
        push!(certificates, certificate)

        if !certificate.proved
            return (; proved = false, reason = :finite_matrix)
        end
    end

    if !(isguaranteed(loss) && isguaranteed(nonlinear))
        error("The spatial loss and nonlinear Taylor remainder need guaranteed bounds at half-width $h.")
    end

    return (; proved = true, loss, nonlinear, certificates,
            coefficient_errors = center.coefficient_errors, metric_error = center.metric_error)
end


############ Verification and storage of the time cover ############

# Bind a checkpoint to the interval coefficients and all scalar and tail bounds it uses.
function periodic_energy_signature(data, c)

    buffer = IOBuffer()
    write(buffer, Int64[data.N, data.K, data.M, data.Nplus, data.source_K, data.source_M])
    arrays = (data.Gamma, data.observations..., data.geometry.factors,
        data.raw_columns, data.schur_loss, data.observation_remainder)

    for values in arrays
        write(buffer, Int64(ndims(values)))
        write(buffer, Int64[size(values)...])

        for value in values, part in (real(value), imag(value))
            isguaranteed(part) || error("A periodic input coefficient has no guarantee in the checkpoint signature.")
            write(buffer, inf(part), sup(part))
        end
    end

    for value in (c, data.nu, data.far_columns, data.remainder,
                  data.tail_budget, data.time_remainder, interval(data.target))
        isguaranteed(value) || error("The periodic target and tail bounds in the checkpoint signature must be guaranteed.")
        write(buffer, inf(value), sup(value))
    end

    return bytes2hex(sha256(take!(buffer)))
end


# Match a worker's cover to the orbit, observations and Schur bounds used to prepare it.
function check_periodic_energy_input(energy, prepared, c, signature)

    # Bind the worker to its orbit, observations, target and Fourier orders.
    if !(energy.signature == signature && isequal_interval(energy.c, c))
        error("The periodic cover uses different coefficient data or a different target c.")
    end
    orders = (:N, :K, :M, :Nplus, :source_K, :source_M)
    if !all(getproperty(energy, k) == getproperty(prepared, k) for k in orders)
        error("The Fourier orders of the worker differ from the prepared orders.")
    end

    # Reuse only tests with the same retained block and spatial tail estimates.
    if !(isequal_interval(energy.truncation_loss, prepared.remainder) &&
         isequal_interval(energy.tail_budget, prepared.tail_budget) &&
         isequal_interval(energy.schur_loss, prepared.schur_loss) &&
         isequal_interval(energy.near_diagonal, prepared.nu .- prepared.raw_columns) &&
         isequal_interval(energy.far_diagonal, prepared.nu - prepared.far_columns))
        error("The saved spatial Schur estimates differ from those of the current calculation.")
    end
    check_periodic_energy_cover(energy)

    return nothing
end


# Each saved Rump test must cover its stated interval, with no gaps between cells.
function check_periodic_energy_cover(energy)

    (; c, intervals, certificates, tail_budget) = energy

    # The Schur complement separates the retained modes, the finite tail and the far tail.
    if !(energy.method == :schur_rump && inf(c) > 0 && energy.Nplus >= energy.N + energy.K &&
         energy.source_K >= energy.K && energy.source_M >= energy.M)
        error("Invalid periodic Schur–Rump data at c = $c and orders (N,K,M) = $((energy.N, energy.K, energy.M)).")
    end
    tail_diagonal = min(minimum(inf, energy.near_diagonal), inf(energy.far_diagonal))
    if !(sup(tail_budget) < tail_diagonal)
        error("The tail diagonal must exceed $tail_budget. Its lower bound is $tail_diagonal.")
    end
    if isempty(intervals) || length(intervals) != length(certificates)
        error("Each periodic coercivity cell requires one pair of Rump tests.")
    end

    # The first cell starts at energy.start. Each subsequent cell starts where the preceding one ends.
    previous = energy.start
    for ((left, right, c_cell), entry) in zip(intervals, certificates)
        center, h, proof = entry.center, entry.width, entry.certificate
        if !(all(isthin, (left, right, center, h)) && inf(left) < inf(right) && inf(h) > 0 &&
             isequal_interval(left, previous) && isequal_interval(c_cell, c))
            error("Invalid periodic cell [$(inf(left)),$(sup(right))] at c = $c. Expected left endpoint $(inf(previous)).")
        end

        # The two affine endpoint matrices must dominate the same Taylor remainder.
        if !(proof.proved && length(proof.certificates) == 2 &&
             all(test.proved && isequal_interval(test.lower_bound, proof.nonlinear) for test in proof.certificates))
            error("The Rump tests on [$left,$right] do not certify the Taylor bound $(proof.nonlinear).")
        end
        if !(sup(c + proof.loss) < inf(tail_budget))
            error("The cell [$left,$right] requires c + loss = $(c + proof.loss) < $tail_budget.")
        end
        width = max(sup(abs(left - center)), sup(abs(right - center)))
        if !(width <= inf(h))
            error("The cell [$left,$right] requires width $width about $center. Certified width = $h.")
        end
        previous = right
    end
    if !(inf(previous) <= inf(energy.endpoint) && energy.complete == isequal_interval(previous, energy.endpoint))
        error("The last certified cell ends at $previous. Requested endpoint = $(energy.endpoint).")
    end

    return nothing
end


# Keep the last complete certificate until the replacement has been written.
function save_periodic_energy(output, energy)

    destination = abspath(output)
    temporary, stream = mktemp(dirname(destination))
    close(stream)

    try
        jldsave(temporary; energy)
        Base.Filesystem.rename(temporary, destination)
    finally
        if isfile(temporary)
            rm(temporary)
        end
    end

    return nothing
end


############ Check the reference Fourier data ############

# Check the stored reality, spatial symmetry, temporal character, and equation parameters.
function check_input_symmetries(input)

    # The observations consist of five scalar rows and five conjugate pairs of order (32,64).
    rates, blocks = input["rates"], input["blocks"]
    Ω, ξ, ν = input["Omega"], input["xi"], input["nu"]
    if !((input["observation_K"], input["observation_M"]) == (32, 64) &&
         length(input["observations"]) == 15 && length(rates) == 5 && size(blocks) == (5, 2))
        error("Expected 15 observation profiles of order (32,64), five real rates and five conjugate pairs.")
    end

    # Midpoint products below require exact numerical rates. The first row is the neutral one.
    if !(all(isthin, rates) && all(isguaranteed, rates) && all(isthin, blocks) &&
         all(isguaranteed, blocks) && iszero(rates[1]))
        error("The Floquet rates must be guaranteed point intervals with λ̄₀ = 0. λ̄₀ = $(rates[1]).")
    end
    if !(isthin(Ω) && isguaranteed(Ω) && inf(Ω) > 0 && input["precision_bits"] == 128)
        error("The periodic orbit requires 128-bit data and a positive point frequency. Ω̄ = $Ω.")
    end
    if !(isequal_interval(ξ, I"9/500") && isequal_interval(ν, interval(big(19))/interval(big(500))))
        error("Expected ξ = 9/500 and ν = 19/500. Received ξ = $ξ and ν = $ν.")
    end

    sequences = vcat([input["Gamma"]], input["observations"])
    orders = vcat([input["K"]], fill(input["observation_K"], length(input["observations"])))
    temporal_orders = vcat([input["M"]], fill(input["observation_M"], length(input["observations"])))
    characters = vcat([0], input["characters"])

    # Check the declared Fourier supports, temporal character and conjugate symmetry.
    for j in eachindex(sequences)
        real_profile_coefficients(sequences[j], orders[j], temporal_orders[j], characters[j])
    end

    return nothing
end


############ Independent parts of the time cover ############

# Prepare Γ̄, the 15 observations and the spatial Schur bound shared by all time cells.
function periodic_energy_data()

    data_directory = joinpath(@__DIR__, "..", "data")
    data = load(joinpath(data_directory, "periodic_reference.jld2"))
    parameters = load(joinpath(data_directory, "parameters.jld2"), "periodic_orbit")

    return (; prepared = periodic_energy_data(data, parameters.c), c = parameters.c)
end


# All workers read the same reference orbit, observations and Schur bounds from this file.
function prepare_periodic_coercivity(directory)

    (; prepared, c) = periodic_energy_data()
    mkpath(directory)
    jldsave(joinpath(directory, "prepared.jld2"); prepared, c)
    println("Saved common periodic Schur bounds; truncation loss: ", prepared.remainder)

    return nothing
end


# Check a prescribed portion of the symmetry half-period using one BLAS thread.
function compute_periodic_coercivity(directory, worker, workers)

    if !(1 <= worker <= workers)
        throw(ArgumentError("Worker $worker must be between 1 and $workers."))
    end
    input = load(joinpath(directory, "prepared.jld2"))
    endpoint = sup(interval(Float64, π))
    # The partition is in periodic phase τ. Neighboring workers use exactly the same endpoint.
    grid = collect(range(0.0, endpoint; length = workers + 1))
    output = joinpath(directory, "worker_$(worker).jld2")
    energy = cover_periodic_energy(input["prepared"], input["c"];
        left = grid[worker], right = grid[worker + 1], output, resume = true)
    println("Completed worker ", worker, "; certified cells: ", length(energy.intervals))

    return energy
end


# Verify that all certified pieces form one gap-free cover before publishing the certificate.
function join_periodic_coercivity(directory, workers)

    parts = [load(joinpath(directory, "worker_$(j).jld2"), "energy") for j in 1:workers]
    reference = first(parts)
    # The published cover must match the current reference and target even if the worker directory predates them.
    (; prepared, c) = periodic_energy_data()
    signature = periodic_energy_signature(prepared, c)

    # Each worker must have completed the same Schur test on its assigned interval.
    for part in parts
        check_periodic_energy_input(part, prepared, c, signature)
        if !part.complete
            error("The cover of [$(part.start),$(part.endpoint)] is incomplete.")
        end
    end

    intervals = vcat([part.intervals for part in parts]...)
    certificates = vcat([part.certificates for part in parts]...)
    # Advancing τ by π translates x by π. Each adjoint keeps its squared observation under this symmetry.
    left = first(intervals)[1]
    right = last(intervals)[2]
    if !(iszero(left) && inf(right) >= sup(interval(Float64, π)))
        error("The joined cover [$left,$right] must contain [0,π].")
    end
    energy = merge(reference, (; intervals, certificates,
        start = first(intervals)[1], endpoint = last(intervals)[2], complete = true))
    check_periodic_energy_cover(energy)
    output = joinpath(directory, "periodic_coercivity.jld2")
    save_periodic_energy(output, energy)
    canonical = joinpath(@__DIR__, "..", "data", "periodic_coercivity.jld2")
    save_periodic_energy(canonical, energy)
    println("Full reference half-period certified at c = ", energy.c,
        " on ", length(intervals), " cells; saved ", output)

    return energy
end


if abspath(PROGRAM_FILE) == @__FILE__
    directory = abspath(ARGS[2])

    if ARGS[1] == "prepare"
        prepare_periodic_coercivity(directory)
    elseif ARGS[1] == "worker"
        compute_periodic_coercivity(directory, parse(Int, ARGS[3]), parse(Int, ARGS[4]))
    elseif ARGS[1] == "join"
        join_periodic_coercivity(directory, parse(Int, ARGS[3]))
    else
        error("Choose prepare, worker, or join")
    end
end
