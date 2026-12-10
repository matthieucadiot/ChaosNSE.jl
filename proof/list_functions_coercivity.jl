############ The observation matrix Q and its Taylor coefficients ############

# Choose Q by scaling the singular directions of the observation matrix.
# Return Qᵀ with ‖Q‖₂ ≤ amplitude.
function connection_observation_matrix(values; cap = 30.0, amplitude = I"1")

    if !(cap > 0 && size(values, 1) >= size(values, 2))
        error("The SVD cap must be positive and the matrix must have at least as many rows as columns.")
    end
    if !(isguaranteed(amplitude) && 0 < inf(amplitude) <= sup(amplitude) < Inf)
        error("The prescribed observation amplitude must be a positive finite interval.")
    end

    # Use the singular vectors of the observations at the center of the cell.
    factorization = svd(values; full = false)
    basis = interval.(factorization.V)
    # Bound ‖VᵀV−I‖₂ by its row and column norms.
    gram = transpose(basis) * basis
    orthogonality_bound = spectral_norm_bound(gram - one(gram))
    divisor = interval(sup(sqrt(I"1" + orthogonality_bound)))
    # The gain min(amplitude,cap/σⱼ) gives the largest gains to weakly observed directions.
    gains = interval.(min.(inf(amplitude), cap ./ factorization.S))
    if !(all(g -> inf(g) >= 0 && sup(g) <= inf(amplitude), gains))
        error("A singular-direction gain lies outside the prescribed amplitude.")
    end
    transform = (basis .* transpose(gains)) / divisor
    all(isguaranteed, transform) || error("The chosen observation matrix has no guaranteed enclosure.")

    # The divisor bounds the norm of the numerical basis, so ‖Q‖₂ ≤ max(gains).
    return transform
end


# Taylor coefficients of a Chebyshev polynomial about a local time coordinate.
function chebyshev_taylor(C, point, degree)

    if !(degree >= 0 && inf(point) >= -1 && sup(point) <= 1)
        error("The Taylor center must lie in [-1,1] and the degree must be nonnegative.")
    end
    order = size(C, 1) - 1
    space = Chebyshev(order)
    expansion = zeros(Interval{Float64}, space, Taylor(degree))

    # Evaluation already includes the factor 2 for Chebyshev modes n ≥ 1.
    evaluation = project(Evaluation(point), space, Chebyshev(0), Interval{Float64})
    expansion[0, :] = vec(coefficients(evaluation))

    # Row r is evaluation composed with the rth derivative, divided by r!.
    if min(order, degree) > 0
        D = project(Derivative(1), space, space, Interval{Float64})
        for r in 1:min(order, degree)
            evaluation = (evaluation * D) / interval(r)
            expansion[r, :] = vec(coefficients(evaluation))
        end
    end
    fields = LinearOperator(space, ScalarSpace()^size(C, 2), transpose(C))
    values = coefficients(fields * transpose(expansion))
    all(isguaranteed, values) || error("The Taylor coefficients lost their interval guarantee.")

    return values
end


# Each row of C is a polynomial. The projected evaluation bounds each basis
# function over x separately, including even Taylor powers when x contains zero.
function polynomial_ranges(C, space, x)

    at_x = Evaluation(x)
    evaluation = project(at_x, space, codomain(at_x, space), promote_type(eltype(C), typeof(x)))
    fields = LinearOperator(space, ScalarSpace()^size(C, 1), C)
    return vec(coefficients(fields * transpose(evaluation)))
end


############ Schur complement for the finite spatial test ############

# Precompute spatial indices and multipliers for the finite energy matrix.
function energy_geometry(modes, K)

    d = length(modes)
    factors = Matrix{Interval{Float64}}(undef, d, d)
    differences = zeros(Int32, d, d)
    additions = zeros(Int32, d, d)

    # In H¹-normalized coordinates the convection entry uses Γ̄_{k−h} − Γ̄_{k+h}. Store both Fourier indices.
    for (j, (kx, ky)) in enumerate(modes), (i, (hx, hy)) in enumerate(modes)
        hh = interval(hx^2 + hy^2)
        kk = interval(kx^2 + ky^2)
        factors[i, j] = interval(hx * ky - hy * kx) * (inv(hh) - inv(kk)) /
                        (I"2" * sqrt(hh) * sqrt(kk))

        if max(abs(kx - hx), abs(ky - hy)) <= K
            differences[i, j] = K + 1 + kx - hx + (2K + 1) * (K + ky - hy)
        end

        if max(abs(kx + hx), abs(ky + hy)) <= K
            additions[i, j] = K + 1 + kx + hx + (2K + 1) * (K + ky + hy)
        end
    end

    return (; factors, differences, additions)
end


# Form the convection block from spatial coefficients and the precomputed geometry.
function convection_from_geometry(table, geometry)

    B = similar(geometry.factors)

    for j in eachindex(B)
        # A zero index means that k−h or k+h lies outside the Fourier support of Γ̄.
        minus = geometry.differences[j]
        plus = geometry.additions[j]
        value = I"0"

        if minus != 0
            value += table[minus]
        end

        if plus != 0
            value -= table[plus]
        end

        B[j] = geometry.factors[j] * value
    end

    return B
end


# Bound the spatial convection columns using nonnegative coefficient envelopes.
function spatial_column_envelope(table, columns)

    K = (size(table, 1) - 1) ÷ 2
    modes = spatial_modes(K)
    result = fill(I"0", length(columns))

    for (j, (kx, ky)) in enumerate(columns)
        kk = interval(kx^2 + ky^2)
        total = I"0"

        for (px, py) in modes
            pp = interval(px^2 + py^2)
            value = coefficient_at(table, px, py)

            for sign in (-1, 1)
                denominator = (kx - sign * px)^2 + (ky - sign * py)^2
                denominator == 0 && continue
                total += pp * value / (I"2" * kk * interval(denominator))
            end
        end

        result[j] = total
    end

    return result
end


# The spatial Schur test uses the same near and far columns on the orbit and on the connection.
function spatial_energy_tail(Γ, N, K, ν, target)

    Nplus = N + K
    outside = filter(k -> max(abs(k[1]), abs(k[2])) > N, spatial_modes(Nplus))
    envelope = coefficient_envelope(Γ)
    all(isguaranteed, envelope) || error("The spatial coefficient envelope must be guaranteed.")
    table = spatial_table(envelope, K)

    # The rows N < |h|∞ ≤ N+K couple to the retained modes. Larger modes only need the far-column bound.
    tail_matrix = convection_energy(table, outside, spatial_modes(N))
    raw_columns = spatial_column_envelope(table, outside)
    CH = sum(interval(kx^2 + ky^2) * envelope[j] for (j, (kx, ky)) in enumerate(spatial_modes(K)))
    support_radius = sqrt(interval(2K^2))
    kappa = sqrt(interval((Nplus + 1)^2 + isodd(Nplus + 1)))
    if !(inf(kappa - support_radius) > 0)
        error("The far tail requires κ > √2 K. κ = $kappa, √2 K = $support_radius.")
    end
    far_columns = CH / (kappa^2 * (kappa - support_radius)^2)
    if !(isguaranteed(far_columns) && sup(far_columns) < inf(ν - interval(target)))
        error("The far column bound $far_columns must be smaller than ν − c = $(ν - interval(target)).")
    end

    return (; Nplus, tail_matrix, raw_columns, far_columns)
end


# Prepare the finite completed-energy polynomial and its spatial-tail bounds.
function prepare_connection_energy(C, source_K, observations, observation_K;
                                   N = 32, K = 48, target = 0.0025,
                                   remainder = I"0")

    if !(N <= observation_K && K <= source_K &&
         size(C, 2) == length(spatial_modes(source_K)) &&
         size(observations, 2) == length(spatial_modes(observation_K)))
        error("The source and observation arrays must contain the prescribed spatial cutoffs.")
    end
    C = interval.(Float64, C)
    observations = interval.(Float64, observations)
    if !(all(isguaranteed, C) && all(isguaranteed, observations))
        error("The source and observation profiles require guaranteed Chebyshev coefficients.")
    end
    z_core = truncate_coefficients(C, source_K, K, size(C, 1) - 1)
    retained = spatial_modes(N)
    geometry = energy_geometry(retained, K)
    ν = I"19" / I"500"
    (; tail_matrix, raw_columns, far_columns) = spatial_energy_tail(z_core, N, K, ν, target)

    # Charge all source coefficients beyond the chosen cutoff K.
    full_envelope = coefficient_envelope(C)

    for (j, (kx, ky)) in enumerate(spatial_modes(source_K))
        if max(abs(kx), abs(ky)) > K
            remainder += interval(kx^2 + ky^2) * full_envelope[j] / I"4"
        end
    end

    # Each stored k represents ±k, hence the H⁻¹ weight √2/|k| on retained and omitted columns.
    observation_positions = Dict(k => j for (j, k) in enumerate(spatial_modes(observation_K)))
    observation_columns = [observation_positions[k] for k in retained]
    observation_tail = [j for (j, k) in enumerate(spatial_modes(observation_K))
                        if max(abs(k[1]), abs(k[2])) > N]
    observation_weights = [sqrt(I"2" / interval(kx^2 + ky^2))
                           for (kx, ky) in spatial_modes(observation_K)]

    return (; Gamma = z_core, observations, geometry, nu = ν, K,
            tail_matrix, raw_columns, far_columns, remainder,
            observation_columns, observation_tail, observation_weights, target)
end


# ‖A‖₂ ≤ √(‖A‖₁ ‖A‖∞), using the interval matrix norms.
function spectral_norm_bound(A)

    bound = sqrt(opnorm(A, 1) * opnorm(A, Inf))
    isguaranteed(bound) || error("The matrix norm requires guaranteed interval entries.")
    return interval(sup(bound))
end


############ Rump test on a time cell ############

# Choose the finite congruence basis and prepare the energy matrix at one time.
function connection_energy_rump_at_time(data, point; cap = 10.0, amplitude = I"4",
                                        epsilon = I"0.1", remainder_width = 1 / 16)

    width = interval(remainder_width)
    if !(isthin(width) && inf(width) > 0 && inf(epsilon) > 0)
        error("The remainder width must be a positive point interval and ε must be strictly positive.")
    end

    # Quadratic time expansion of the convection matrix.
    gamma = chebyshev_taylor(data.Gamma, point, max(2, size(data.Gamma, 1) - 1))
    B = [convection_from_geometry(spatial_table(gamma[:, r], data.K), data.geometry)
         for r in 1:3]
    # Factor h³ out of the terms of order r ≥ 3. Here h is the cell half-width, with h ≤ width.
    remainder = zeros(eltype(gamma), size(gamma, 1))
    if size(gamma, 2) > 3
        remainder = polynomial_ranges(abs.(gamma[:, 4:end]), Taylor(size(gamma, 2) - 4), width)
    end
    time_remainder = sum(interval(kx^2 + ky^2) * remainder[j] / I"4"
                         for (j, (kx, ky)) in enumerate(spatial_modes(data.K)))

    # Expand the weighted observations through degree four.
    dimension = size(data.observations, 2)
    count = size(data.observations, 3)
    degree = max(4, size(data.observations, 1) - 1)
    values = chebyshev_taylor(reshape(data.observations, size(data.observations, 1), :), point, degree)
    values = reshape(values, dimension, count, degree + 1)
    weights = data.observation_weights
    columns = data.observation_columns
    tail = data.observation_tail
    transform = connection_observation_matrix(mid.(weights[columns] .* values[columns, :, 1]); cap, amplitude)
    changed = [weights .* (values[:, :, r] * transform) for r in 1:5]
    fifth = zeros(Interval{Float64}, dimension, count)

    if degree >= 5
        higher = Matrix{Interval{Float64}}(undef, dimension * count, degree - 4)
        for r in 5:degree
            higher[:, r - 4] = vec(abs.(weights .* (values[:, :, r + 1] * transform)))
        end
        fifth = reshape(polynomial_ranges(higher, Taylor(degree - 5), width), dimension, count)
    end

    # Young's inequality keeps VVᵀ in the finite energy and costs ‖omitted observations‖²/ε.
    V = [changed[r][columns, :] / sqrt(I"1" + epsilon) for r in 1:5]
    tail_coefficients = [sqrt(sum(abs2, changed[r][tail, :])) for r in 1:5]
    tail_remainder = sqrt(sum(abs2, fifth[tail, :]))
    # Reserve half the lower bound for the spatial tail. The remaining diagonal absorbs its coupling to |k|∞ ≤ N.
    tail_rows = vec(sum(data.tail_matrix; dims = 2))
    tail_margin = min(minimum(inf, data.nu .- data.raw_columns), inf(data.nu - data.far_columns))
    tail_budget = interval(tail_margin) / I"2"
    if !(inf(tail_budget) > data.target)
        error("The spatial tail bound $tail_budget must exceed the target $(data.target).")
    end
    denominators = data.nu .- data.raw_columns .- tail_budget
    coupling = LinearOperator(transpose(data.tail_matrix))
    schur_loss = coefficients(coupling * Sequence(tail_rows ./ denominators))

    # P = U⁻¹ from the midpoint Cholesky factor preconditions the finite matrix. Rump certifies PᵀAP.
    base_loss = interval(data.target) + data.remainder + abs2(tail_coefficients[1]) / epsilon
    center = mid.(B[1]) + mid.(V[1]) * transpose(mid.(V[1]))
    center += Diagonal(fill(mid(data.nu) - mid(base_loss), length(columns))) - Diagonal(mid.(schur_loss))
    factor = cholesky(Symmetric(center); check = false)
    if !issuccess(factor)
        error("The numerical energy at $point has no positive Cholesky factor for target $(data.target).")
    end
    P = interval.(inv(factor.U))

    # Coefficients of the finite energy after the numerical change of basis.
    observation_remainder = sqrt(sum(abs2, transpose(abs.(P)) * fifth[columns, :])) / sqrt(I"1" + epsilon)

    energy = energy_coefficients(B, V, P, data.nu, schur_loss)
    return (; data, point, transform, energy..., observation_remainder, tail_coefficients,
            tail_remainder, time_remainder, epsilon, remainder_width = width, tail_budget, schur_loss)
end


# Enclose the finite matrix and the Schur-complement loss over a time cell.
function connection_energy_rump_bounds(local_data, width; target = I"0.0025")

    (; data, point) = local_data
    target = interval(Float64, target)
    if !(isguaranteed(target) && 0 <= inf(target) <= sup(target) < Inf)
        error("The target coercivity must be a guaranteed nonnegative interval.")
    end
    h = interval(width)
    if !(inf(h) >= 0 && sup(h) <= inf(local_data.remainder_width) &&
         inf(point - h) >= -1 && sup(point + h) <= 1)
        error("The time cell must lie inside [-1,1] and inside the prepared Taylor radius.")
    end

    # The Schur estimate subtracts a finite positive tail budget.
    budget = local_data.tail_budget
    if !(isguaranteed(budget) && 0 < inf(budget) <= sup(budget) < Inf)
        error("The spatial tail requires a positive finite Schur budget, got $budget.")
    end

    # Charge the observation tail and the cubic convection remainder.
    tail_bound = Sequence(Taylor(5), [local_data.tail_coefficients; local_data.tail_remainder])(h)
    projection_loss = abs2(tail_bound) / local_data.epsilon
    loss = data.remainder + h^3 * local_data.time_remainder + projection_loss
    bound = target + loss
    nonlinear = energy_taylor_remainder(local_data, h, bound)

    return (; h, target, loss, bound, nonlinear, projection_loss)
end


# Certify positivity on the whole cell using Rump's finite test and the spatial-tail margin.
function connection_energy_rump_check(local_data, width; target = I"0.0025")

    (; h, target, loss, bound, nonlinear, projection_loss) =
        connection_energy_rump_bounds(local_data, width; target)

    if !(isfinite(sup(bound)) && sup(bound) <= inf(local_data.tail_budget))
        return (; proved = false, target, projection_loss, reason = :spatial_tail)
    end

    coefficients = local_data.coefficients
    certificates = NamedTuple[]

    # The affine matrix at any intermediate time is a convex combination
    # of its endpoint values. The higher Taylor terms are bounded in norm.
    for sign in (-1, 1)
        A = coefficients[1] + interval(sign) * h * coefficients[2]
        A -= bound * local_data.metric
        certificate = positive_definite(A; lower_bound = nonlinear)
        push!(certificates, certificate)

        if !certificate.proved
            return (; proved = false, target, projection_loss, reason = :finite_matrix)
        end
    end

    if !(isguaranteed(loss) && isguaranteed(nonlinear) && all(isguaranteed, local_data.schur_loss))
        error("The finite time remainder or spatial Schur loss has no guaranteed enclosure.")
    end

    return (; proved = true, target, projection_loss, loss, nonlinear,
            schur_loss = interval(maximum(sup, local_data.schur_loss)), certificates,
            coefficient_errors = local_data.coefficient_errors, metric_error = local_data.metric_error)
end


# Test a proposed cell width against the rigorous coercivity criterion.
function connection_energy_rump_trial(local_data, width; target = I"0.0025")

    # This is only a numerical choice of width. The returned width must still
    # pass connection_energy_rump_check before any interval is certified.
    bounds = connection_energy_rump_bounds(local_data, width; target)

    if !(isfinite(sup(bounds.bound)) && sup(bounds.bound) <= inf(local_data.tail_budget))
        return false
    end

    (; A, derivative, metric) = local_data.numerical

    for sign in (-1, 1)
        matrix = A + sign * width * derivative - sup(bounds.bound) * metric

        for j in axes(matrix, 1)
            matrix[j, j] -= sup(bounds.nonlinear)
        end

        factor = cholesky(Symmetric(matrix); check = false)

        if !issuccess(factor)
            return false
        end
    end

    return true
end


# Bisect with midpoint Cholesky, then return a width whose two endpoints pass Rump's test.
function connection_energy_rump_width(local_data; target = I"0.0025")

    lower = 0.0
    upper = min(inf(local_data.remainder_width), inf(I"1" - local_data.point), inf(I"1" + local_data.point))

    if connection_energy_rump_trial(local_data, upper; target)
        certificate = connection_energy_rump_check(local_data, upper; target)
        certificate.proved && return (; width = upper, certificate)
    end

    for _ in 1:16
        width = (lower + upper) / 2

        if connection_energy_rump_trial(local_data, width; target)
            lower = width
        else
            upper = width
        end
    end

    width = 0.98 * lower

    while width > 1e-10
        certificate = connection_energy_rump_check(local_data, width; target)

        if certificate.proved
            return (; width, certificate)
        end

        width /= 2
    end

    error("Rump verification did not certify a usable time interval")
end


############ Cover of the finite excursion ############

# Each right endpoint must coincide with the left endpoint of the following cell.
function check_connection_cover(intervals, left, right)

    for cell in intervals
        if !(cell[1] == left && cell[1] < cell[2])
            error("The connection cover has a gap or an empty cell at $left.")
        end
        left = cell[2]
    end
    left == right || error("The connection cover stops at $left instead of $right.")

    return nothing
end


# Cover a complete Chebyshev piece by certified coercivity cells, without gaps.
function cover_connection_energy_rump(data, start = -1.0, stop = 1.0;
                                      cap = 10.0, amplitude = I"4", epsilon = I"0.1")

    -1 <= start < stop <= 1 || error("The spatial test needs a nonempty interval in [-1,1].")
    intervals = Tuple{Float64, Float64, Float64}[]
    contractions = NamedTuple[]
    left = start
    guess = min(1 / 256, (stop - start) / 2)

    while left < stop
        guess = min(guess, (stop - left) / 2)
        point = left + guess
        local_data = connection_energy_rump_at_time(data, interval(point); cap, amplitude, epsilon)
        result = connection_energy_rump_width(local_data; target = interval(data.target))
        (; width, certificate) = result

        if !(sup(abs(interval(point) - interval(left))) <= width)
            guess = width / 2
            continue
        end

        right = min(stop, inf(interval(point) + interval(width)))
        if !(certificate.proved && right > left)
            error("The Rump test failed to extend the certified cover beyond $left.")
        end
        push!(intervals, (left, right, data.target))
        push!(contractions, (; local_data.transform))
        left = right
        guess = 0.8 * width

        if length(intervals) % 10 == 0 || left == stop
            println("Rump certified ", length(intervals), " intervals; normalized endpoint ", left)
            flush(stdout)
        end
    end

    check_connection_cover(intervals, start, stop)

    return (; intervals, contractions)
end


############ Comparison with the periodic observations on the return ############

# Fit Qᵀ so the integrated adjoints A(x)Qᵀ(x) approximate the periodic observations B(x).
function connection_reference_taylor(values, reference, width)

    if !(size(values, 1) == size(reference, 1))
        error("The integrated and periodic observations must use the same spatial coordinates.")
    end
    degree = size(reference, 3) - 1
    A = mid.(values[:, :, 1:degree + 1])
    B = mid.(reference)
    factorization = qr(A[:, :, 1])
    approximation = zeros(Float64, size(A, 2), size(B, 2), degree + 1)

    for r in 0:degree
        # Match degree r by solving A₀Xᵣ ≈ Bᵣ − Σ_{i=1}^r AᵢX_{r−i} in least squares.
        right = B[:, :, r + 1]

        for i in 1:r
            right -= A[:, :, i + 1] * approximation[:, :, r - i + 1]
        end

        approximation[:, :, r + 1] = factorization \ right
    end

    all(isfinite, approximation) || error("The fitted observation matrix contains a nonfinite coefficient.")
    # Bound ‖X₀‖₂² by the column sum of X₀ᵀX₀, then add the weighted higher coefficients.
    basis = interval.(approximation)
    gram = transpose(basis[:, :, 1]) * basis[:, :, 1]
    norms = zeros(Interval{Float64}, Taylor(degree))
    norms[0] = sqrt(interval(sup(opnorm(gram, 1))))
    for r in 1:degree
        norms[r] = sqrt(sum(abs2, basis[:, :, r + 1]))
    end
    bound = norms(width)
    divisor = interval(max(1.0, sup(bound)))
    transform = basis / divisor
    norm_bound = bound / divisor
    if !(all(isguaranteed, transform) && sup(norm_bound) <= 1)
        error("The fitted observation matrix is not certified to have norm at most one.")
    end

    return (; transform, norm_bound)
end


# Bound the modes omitted from the comparison with the periodic observations.
function connection_comparison_tail(C, weights, columns)

    size(C, 2) == length(weights) || error("Each observation mode needs a weight in the tail comparison.")
    tail = setdiff(axes(C, 2), columns)
    envelope = abs.(C[1, tail, :])
    envelope += I"2" * dropdims(sum(abs, C[2:end, tail, :]; dims = 1); dims = 1)

    return sqrt(sum(abs2, weights[tail] .* envelope))
end


# Taylor coefficients of the periodic observations in the local Chebyshev time coordinate.
function periodic_reference_taylor(data, time)

    angle = data.frequency * (time + data.shift)
    scale = project(Scale(data.frequency * data.half_width), Taylor(4), Taylor(4), Interval{Float64})
    dimension = size(data.fields, 2)
    reference = Array{Interval{Float64}}(undef, dimension, data.reference_count, 5)
    for j in 1:data.reference_count
        values = fourier_taylor(data.profiles[j], angle, 4)
        field = LinearOperator(Taylor(4), ScalarSpace()^dimension, values)
        reference[:, j, :] = coefficients(field * scale)
    end
    return reference
end


# H⁻¹ discrepancy between the degree-eight matrix product and the periodic Taylor polynomial.
function observation_product_error(eta, transform, reference, weights, width)

    dimension, count = size(eta, 1), size(eta, 2)
    outputs = size(reference, 2)
    # The (j,i) block multiplies the polynomial of row i by the weight for observation j.
    product = zeros(Interval{Float64}, Taylor(4)^count, Taylor(8)^outputs)
    for j in 1:outputs, i in 1:count
        weight = Sequence(Taylor(4), view(transform, i, j, :))
        project!(component(product, j, i), Multiplication(weight))
    end
    # Each spatial mode supplies count polynomials. Apply the same product to all their coefficient rows.
    low = permutedims(view(eta, :, :, 1:5), (1, 3, 2))
    fields = LinearOperator(Taylor(4)^count, ScalarSpace()^dimension, reshape(low, dimension, :))
    difference = reshape(coefficients(fields * transpose(product)), dimension, 9, outputs)
    difference[:, 1:5, :] .-= PermutedDimsArray(reference, (1, 3, 2))
    norms = Sequence(Taylor(8), [sqrt(sum(abs2, weights .* view(difference, :, r, :))) for r in 1:9])
    return norms(width)
end


# Certify one return cell by comparing its energy with the periodic reference energy.
function connection_return_interval(data, left, right)

    -1 <= left < right <= 1 || error("The periodic comparison needs a nonempty time cell in [-1,1].")
    # The returned Float64 center is also used to evaluate Q. Enclose the whole cell about that point.
    point, radius = midradius(interval(left, right))
    width = interval(radius)
    count = size(data.fields, 3)
    dimension = size(data.fields, 2)
    order = max(4, size(data.fields, 1) - 1)
    eta = chebyshev_taylor(reshape(data.fields, size(data.fields, 1), :), interval(point), order)
    # Compare the integrated adjoints and the periodic adjoints at the same phase.
    eta = reshape(eta, dimension, count, order + 1)
    physical_time = data.center + data.half_width * interval(point)
    chi = periodic_reference_taylor(data, physical_time)

    # The factor √(1+ε) compensates for Young's inequality when recovering the periodic pairings.
    scale = sqrt(data.reference_weight * (I"1" + data.epsilon))
    choice = connection_reference_taylor(data.weights .* eta, scale * data.weights .* chi, width)
    δ = observation_product_error(eta, choice.transform, scale * chi, data.weights, width)
    if order >= 5
        higher = Sequence(Taylor(order - 5), [sqrt(sum(abs2, data.weights .* eta[:, :, r + 1])) for r in 5:order])
        δ += width^5 * higher(width) * choice.norm_bound
    end

    # Add the periodic fifth-order remainder and the spatial modes omitted from both families.
    δ += scale * pown(width * data.frequency * data.half_width, 5) * data.reference_fifth
    δ += data.field_remainder * choice.norm_bound + scale * data.reference_remainder
    # Transfer c to this cell. Transport costs C_*‖w‖₀ and the observation discrepancy costs δ²/ε.
    inf(data.epsilon) > 0 || error("The periodic comparison requires ε > 0.")
    margin = data.reference_margin - data.Cstar * data.w_H0 - δ^2 / data.epsilon
    isguaranteed(margin) || error("The transferred periodic coercivity has no guaranteed enclosure.")

    transform = zeros(Interval{Float64}, count, count, 5)
    transform[:, 1:data.reference_count, :] = choice.transform

    return (; margin, transform, point)
end


# Cover the return part of a piece using the periodic coercivity comparison.
function cover_connection_return(data; target = 0.0025, max_depth = 12)

    pending = [(-1.0, 1.0, 0)]
    intervals = Tuple{Float64, Float64, Float64}[]
    contractions = NamedTuple[]

    while !isempty(pending)
        left, right, depth = pop!(pending)
        result = connection_return_interval(data, left, right)
        if inf(result.margin) >= target
            push!(intervals, (left, right, inf(result.margin)))
            push!(contractions, (; result.transform, result.point))
        else
            if !(depth < max_depth)
                error("The periodic comparison on [$left,$right] gives $(result.margin) for target $target.")
            end
            point = (left + right) / 2
            push!(pending, (point, right, depth + 1))
            push!(pending, (left, point, depth + 1))
        end
    end

    check_connection_cover(intervals, -1, 1)

    return (; intervals, contractions)
end
