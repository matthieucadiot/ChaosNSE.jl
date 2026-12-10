# The first two adjoint rows are unstable (−1) and neutral (0); the remaining blocks are stable.
# Green propagation is backward for the first two rows and forward for stable rows.
# Q acts on the Green output, after the scalar equations have been solved.

############ Finite Green kernels and observations ############

# Range enclosure for a Chebyshev profile on a specified local interval.
function connection_polynomial_range(profile, count, box)

    degree = length(coefficients(profile)) ÷ count - 1
    if !(space(profile) == Chebyshev(degree)^count &&
         isguaranteed(box) && inf(box) >= -1 && sup(box) <= 1)
        error("The Chebyshev profile must have the stated dimension and the cell must lie in [-1,1].")
    end
    x = interval(Float64, box)
    # Projected evaluation encloses 2Tₙ(x) = 2cos(n acos x) over the cell, with constant basis function 1.
    C = reshape(interval.(Float64, coefficients(profile)), degree + 1, count)
    values = polynomial_ranges(transpose(C), Chebyshev(degree), x)
    all(isguaranteed, values) || error("The range of the Chebyshev profile lost its interval guarantee.")

    return values
end


# Spatial H¹ Gram matrix of the adjoint observations on one time cell.
function connection_observation_gram(fields, K)

    degree = size(fields, 1) - 1
    count = size(fields, 3)
    if !(size(fields, 2) == length(spatial_modes(K)) && all(isguaranteed, fields))
        error("The adjoint coefficients must be guaranteed and indexed by spatial_modes(K).")
    end
    result = zeros(Interval{Float64}, 2degree + 1, count, count)

    # The (i,j) coefficient column represents ⟨ηᵢ(t),ηⱼ(t)⟩ in H¹.
    for i in 1:count, j in i:count
        pairing = chebyshev_spatial_pairing(view(fields, :, :, i), K, view(fields, :, :, j), K; exponent = 1)
        result[:, i, j] = coefficients(pairing)
        result[:, j, i] = coefficients(pairing)
    end

    all(isguaranteed, result) || error("The observation Gram coefficients have no guaranteed enclosure.")

    return Sequence(Chebyshev(2degree)^(count * count), vec(result))
end


# Scalar or real-block Green propagator between two times.
# Select the stable forward or nonstable backward part through forward.
function connection_green_matrix(rates, delta, α; forward)

    if !(all(isguaranteed, rates) && isguaranteed(delta) && isguaranteed(α))
        error("The Green matrix requires interval rates, elapsed time and weight.")
    end
    if !(forward ? inf(delta) >= 0 : sup(delta) <= 0)
        error("The time increment has the wrong sign for this Green kernel.")
    end

    T = promote_type(eltype(rates), typeof(delta), typeof(α))
    matrix = zeros(T, size(rates))
    for block in tail_blocks(rates; green = true)
        j = first(block)
        (j > 2) == forward || continue

        # With Δ = t−s, weighting the kernel by e^(αt)/e^(αs) changes λ to λ+α.
        # The integral from t to infinity carries a minus sign.
        value = exp((rates[j, j] + α) * delta)
        if !forward
            value = -value
        end

        if length(block) == 1
            matrix[j, j] = value
        else
            matrix[block, block] = value * tail_rotation(rates, block, delta)
        end
    end
    all(isguaranteed, matrix) || error("The Green matrix has no guaranteed enclosure.")

    return LinearOperator(matrix)
end


# Enclose the transpose of the stored observation weight on a cell in [-1,1].
# The excursion weights are constant and the return weights are Taylor polynomials.
function connection_weight_transpose(choice, box)

    if ndims(choice.transform) == 2
        return interval.(Float64, choice.transform)
    end

    ndims(choice.transform) == 3 || error("A weight must be a matrix or a matrix-valued Taylor polynomial.")
    offset = box - interval(choice.point)
    rows, columns, terms = size(choice.transform)
    terms == 0 && return zeros(Interval{Float64}, rows, columns)
    C = reshape(interval.(Float64, choice.transform), rows * columns, terms)
    return reshape(polynomial_ranges(C, Taylor(terms - 1), offset), rows, columns)
end


# Prepare local observation transforms and the fixed Green profiles p and q.
function connection_kernel_targets(intervals, contractions, profile, left, right, rates, initial_P)

    length(intervals) == length(contractions) || error("Each Green cell needs one observation weight.")
    check_connection_cover(intervals, -1, 1)
    if !(inf(right - left) > 0 && inf(left) >= 0)
        error("Green targets need a positive time increment starting at t ≥ 0.")
    end
    count = size(rates, 1)
    duration = right - left
    initial = Sequence(initial_P)
    targets = NamedTuple[]

    # Transfer the cover of [-1,1] to physical time.
    for (item, choice) in zip(intervals, contractions)
        a, b = interval(item[1]), interval(item[2])
        box = interval(inf(a), sup(b))
        inf(b - a) > 0 || error("The Green cell [$a,$b] must have positive width.")
        physical_left = left + duration * (a + I"1") / I"2"
        physical_right = left + duration * (b + I"1") / I"2"
        time = interval(Float64, inf(physical_left), sup(physical_right))
        time = intersect_interval(time, interval(0, sup(interval(Float64, right))))
        width = interval(Float64, duration * (b - a) / I"2")

        transform = connection_weight_transpose(choice, box)
        # p propagates the stable initial pairings of ∂₁P. Read q from the saved Green polynomial.
        G = connection_green_matrix(rates, time, I"0"; forward = true)
        p = coefficients(G * initial)
        q = connection_polynomial_range(profile, count, box)
        if !(all(isguaranteed, transform) && all(isguaranteed, p))
            error("A Green column or its observation weight lost its interval guarantee.")
        end
        push!(targets, (; time, width, transform, p, q))
    end

    return targets
end


############ Stable blocks on the infinite tail ############

# Prepare the exponential rates and observation envelopes for the infinite Green tail.
function connection_tail_kernel_data(rates, α, envelope)

    if !(size(rates) == size(envelope) && all(isguaranteed, rates) &&
         all(isguaranteed, envelope) && all(x -> inf(x) >= 0, envelope))
        error("The observation envelope must bound each entry on the Floquet blocks.")
    end
    blocks = tail_blocks(rates; green = true)[3:end]

    # The signed exponents give exp(−βⱼ |t−s|) in both time directions.
    count = size(rates, 1)
    β = [j <= 2 ? rates[j, j] + α : -rates[j, j] - α for j in 1:count]
    all(x -> inf(x) > 0, β) || error("Each weighted Green exponent β must be strictly positive.")

    # On a stable block, the weighted exponential has L² norm 1/√(2βⱼ).
    columns = sqrt.(vec(sum(abs2, envelope; dims = 1)))
    block_factors = Interval{Float64}[]
    for block in blocks
        j = first(block)
        # The rotation within a conjugate block preserves its Euclidean norm.
        factor = sqrt(sum(abs2, columns[block])) / sqrt(I"2" * β[j])
        push!(block_factors, interval(Float64, factor))
    end

    return (; rates, alpha = α, beta = β, columns, blocks, block_factors)
end


# Bound the weighted observation output on the infinite tail.
function connection_tail_output_bound(block_squared, data)

    if !(length(block_squared) == length(data.blocks) &&
         all(isguaranteed, block_squared) && all(x -> inf(x) >= 0, block_squared))
        error("Each stable block needs one guaranteed nonnegative squared norm.")
    end
    # Multiply each stable norm at the join by its half-line L² factor.
    bound = sum(data.block_factors .* sqrt.(block_squared))
    isguaranteed(bound) || error("The Green output from the stable blocks has no guaranteed bound.")

    return bound
end


############ Residuals of the scalar Green approximations ############

# Residual of a fixed Chebyshev approximation to the scalar Green equation.
function green_polynomial_residual(profile, forcing, rate, half_width)

    if !(space(profile) isa Chebyshev && space(forcing) isa Chebyshev &&
         order(profile) >= order(forcing) && inf(half_width) > 0)
        error("The Green equation needs scalar Chebyshev polynomials, sufficient solution degree and positive half-width.")
    end
    u = complex(interval(Float64, profile))
    f = complex(interval(Float64, forcing))
    λ = complex(interval(Float64, rate))

    # In the local coordinate s, the physical derivative is ∂ₛu/half_width.
    residual = -λ * u + differentiate(u) / interval(Float64, half_width) - f
    all(isguaranteed, coefficients(residual)) || error("The scalar Green residual has no guaranteed enclosure.")

    return residual
end


# L² norm of a scalar Chebyshev polynomial on its physical time interval.
function scalar_chebyshev_L2(profile, half_width)

    if !(space(profile) isa Chebyshev && inf(half_width) > 0)
        error("The scalar integral requires a Chebyshev polynomial on a positive time interval.")
    end
    u = interval(Float64, profile)
    gram = LinearOperator(space(u), space(u), chebyshev_gram(order(u)))
    # The Hermitian form CᴴGC integrates |u|² in s. The factor dt/ds is the half-width of this piece.
    integral = interval(Float64, real(dot(coefficients(u), coefficients(gram * u))))
    value = sqrt(interval(Float64, half_width) * integral)
    if !(isguaranteed(value) && iscommon(value))
        error("The scalar Chebyshev norm needs a finite guaranteed Gram integral with a nonnegative value.")
    end

    return value
end


# Recover one fixed Green polynomial with the prescribed common endpoint values.
function fixed_green_piece(fields, left, right; degree = maximum(order, fields))

    count = length(fields)
    if !(length(left) == length(right) == count && degree >= 1 &&
         all(field -> space(field) isa Chebyshev, fields) &&
         all(isfinite, left) && all(isfinite, right))
        error("A fixed Green piece requires scalar Chebyshev fields, finite endpoints and degree at least one.")
    end
    interior = zeros(Interval{Float64}, Chebyshev(degree)^count)
    for (j, field) in enumerate(fields)
        if !(order(field) <= degree && all(isfinite, coefficients(field)))
            error("Green component $j exceeds the chosen degree or has nonfinite coefficients.")
        end

        # The shared endpoint values determine degrees 0 and 1. Keep the higher modes.
        f = interval(Float64, field)
        view(f, 0:min(1, order(f))) .= I"0"
        project!(component(interior, j), f)
    end
    left_node = interval.(Float64, left)
    right_node = interval.(Float64, right)
    if !(all(isthin, coefficients(interior)) && all(isthin, left_node) && all(isthin, right_node))
        error("The interior coefficients and shared nodes must define a single Green polynomial.")
    end
    profile = connection_chebyshev_piece(interior, left_node, right_node)
    if !all(isguaranteed, coefficients(profile))
        error("The reconstructed Green polynomial lost its interval guarantee.")
    end

    return (; profile, interior, left_node, right_node)
end


# Bound the Green correction generated by one polynomial residual and its source error.
function green_piece_error(profile, forcing, rate, left, right, α, forcing_error_L2)

    if !(inf(right - left) > 0 && inf(forcing_error_L2) >= 0)
        error("The interval for the Green defect must have positive length and a nonnegative forcing error.")
    end
    half_width = (interval(Float64, right) - interval(Float64, left)) / I"2"
    residual = green_polynomial_residual(profile, forcing, rate, half_width)
    polynomial_error = scalar_chebyshev_L2(residual, half_width)
    time_interval = interval(Float64, inf(left), sup(right))
    δ = exp(interval(Float64, α) * time_interval) * (polynomial_error + interval(Float64, forcing_error_L2))
    isguaranteed(δ) || error("The weighted defect on the Green piece lost its interval guarantee.")

    return (; error = δ, polynomial_error)
end


# Propagate the finite Green defects and terminal discrepancy over the whole half-line.
function green_halfline_error(finite_squared, tail_L2, initial_error, rate, α; backward = false)

    finite_squared = interval(Float64, finite_squared)
    tail_L2 = interval(Float64, tail_L2)
    initial_error = interval(Float64, initial_error)
    rate = complex(interval(Float64, rate))
    α = interval(Float64, α)
    β = backward ? real(rate) + α : -real(rate) - α
    inf(β) > 0 || error("The exponential rate for the weighted Green inverse must be positive.")
    if !(inf(finite_squared) >= 0 && inf(tail_L2) >= 0 && inf(initial_error) >= 0)
        error("The finite, tail and initial error bounds must be nonnegative.")
    end
    if backward && !iszero(initial_error)
        error("A backward Green row must have zero initial contribution.")
    end
    # The convolution with the weighted exponential has L¹ norm 1/β.
    δ = sqrt(finite_squared + abs2(tail_L2)) / β

    if !backward
        # A stable initial error contributes the L² norm of exp(−βt).
        δ += initial_error / sqrt(I"2" * β)
    end

    isguaranteed(δ) || error("The half-line Green error has no guaranteed enclosure.")

    return δ
end


############ Floquet coordinates on the adjoint tail ############

# X = (I+C)⁻¹−I solves (I+C)X = −C. The stored rate ordering makes C strictly upper triangular.
function inverse_tail_correction(C)

    n, m = size(C)
    if !(n == m && all(isguaranteed, C))
        error("The terminal mixing correction C must be a square matrix of intervals.")
    end

    if istriu(C, 1)
        return UnitUpperTriangular(C) \ (-C)
    end

    # For a nilpotent correction given in another basis, use the enclosed dense solve.
    all(iszero, C^n) || error("The finite inverse requires C^$n = 0.")
    A = eltype(C) <: Real ? ArbMatrix(C; prec = 128) : AcbMatrix(C; prec = 128)
    X = (one(A) + A) \ (-A)
    all(isfinite, X) || error("Could not enclose the inverse of I+C.")
    return interval.(numtype(real(eltype(C))), X)
end


# Identify scalar and real 2×2 blocks in the saved Floquet rate matrix.
function tail_blocks(rates; green = false)

    count = size(rates, 1)
    size(rates, 2) == count || error("The Floquet rate matrix must be square.")
    blocks = Vector{Int}[]
    j = 1

    while j <= count
        block = [j]
        if j < count && !iszero(rates[j + 1, j])
            # A conjugate pair has diagonal a and off-diagonal entries −b, b.
            if !(isequal_interval(rates[j, j], rates[j + 1, j + 1]) &&
                 isequal_interval(rates[j, j + 1], -rates[j + 1, j]))
                error("Rows $j and $(j + 1) do not represent a conjugate Floquet pair.")
            end
            push!(block, j + 1)
        end

        for k in 1:count
            if k ∉ block && any(i -> !iszero(rates[i, k]), block)
                error("Floquet block $block couples to column $k.")
            end
        end

        push!(blocks, block)
        j += length(block)
    end

    if green
        # The unstable and neutral rows propagate backward. All other rows are stable.
        if !(count >= 2 && blocks[1] == [1] && blocks[2] == [2] &&
             all(j -> inf(rates[j, j]) >= 0, 1:2) && all(j -> sup(rates[j, j]) < 0, 3:count))
            error("The Green inverse requires two nonstable scalar rows followed by stable blocks.")
        end
    end

    return blocks
end


# Enclose the rotation belonging to a real conjugate-pair block.
function tail_rotation(rates, block, elapsed)

    if length(block) == 1
        return fill(I"1", 1, 1)
    end
    angle = rates[last(block), first(block)] * elapsed
    sine, cosine = sincos(angle)

    return [cosine -sine; sine cosine]
end


# Enclose the change of adjoint coordinates at a signed time from the adjoint join.
function enclosed_tail_change(rates, correction, elapsed)

    if !(isguaranteed(elapsed) && all(isguaranteed, rates) && all(isguaranteed, correction))
        error("The elapsed time, Floquet rates and coordinate correction must be guaranteed intervals.")
    end
    count = size(rates, 1)
    if !(size(rates) == size(correction) == (count, count))
        error("The change of adjoint coordinates must have the same size as the Floquet matrix.")
    end
    blocks = tail_blocks(rates)
    result = Matrix(interval(I), count, count)
    # elapsed = t−t_*. A block (i,j) carries exp((Re λⱼ − Re λᵢ)elapsed) and the two phase rotations.
    for first_block in blocks, second_block in blocks
        C = correction[first_block, second_block]
        all(iszero, C) && continue
        gap = rates[first(second_block), first(second_block)] - rates[first(first_block), first(first_block)]
        if !(sup(gap) < 0)
            error("The active correction between blocks $first_block and $second_block must have a negative rate gap.")
        end
        left = tail_rotation(rates, first_block, elapsed)
        right = tail_rotation(rates, second_block, -elapsed)
        result[first_block, second_block] += exp(gap * elapsed) * ((left * C) * right)
    end
    all(isguaranteed, result) || error("The change of adjoint coordinates lost its interval guarantee.")

    return result
end


# Apply Q = I in analytical coordinates to all stored observation rows.
function analytical_observation_weight(coordinates, elapsed)

    inverse = enclosed_tail_change(coordinates.rates, coordinates.inverse_correction, elapsed)
    # Undo the row amplitudes and mixing, then restore the normalization of the periodic certificate.
    Q = sqrt(coordinates.weight) * transpose(inverse) * Diagonal(inv.(coordinates.scales))
    all(isguaranteed, Q) || error("The analytical observation weight has no guaranteed enclosure.")

    return Q
end


############ Exponential moments and spatial pairings ############

# Integrate a scalar Chebyshev polynomial against exp(rate*t), retaining its sign.
function integrate_exponential_chebyshev(profile, rate, center, half_width; order = 24)

    if !(space(profile) isa Chebyshev && order >= 0 && inf(half_width) > 0)
        error("The exponential integral requires a Chebyshev polynomial, order ≥ 0 and a positive half-width.")
    end
    q = interval(Float64, rate) * interval(Float64, half_width)
    if !(isguaranteed(q) && iscommon(q))
        error("The exponential weight must have a finite guaranteed enclosure.")
    end
    u = interval(Float64, profile)
    degree = RadiiPolynomial.order(u)
    N = degree + order
    x = Sequence(Chebyshev(1), [I"0", I"0.5"])

    # Start with ∫ Tₖ on [-1,1]. At step m, row[k] = ∫ xᵐ Tₖ.
    row = Sequence(Chebyshev(N), [iseven(k) ? I"2" / interval(1 - k^2) : I"0" for k in 0:N])
    moment_coefficients = Matrix{Interval{Float64}}(undef, degree + 1, order + 1)
    moment_coefficients[:, 1] = coefficients(project(row, space(u)))
    inverse_factorial = I"1"
    for m in 1:order
        # xTₖ = (Tₖ₋₁ + Tₖ₊₁)/2. Chebyshev multiplication also gives row[0] = ∫ xᵐ.
        row = project(x * row, Chebyshev(N - m))
        inverse_factorial /= interval(m)
        moment_coefficients[:, m + 1] = inverse_factorial * coefficients(project(row, space(u)))
    end
    moments = [Sequence(Taylor(order), c)(q) for c in eachrow(moment_coefficients)]

    # |Tₖ| ≤ 1 gives the same integrated Taylor remainder for every moment.
    remainder = I"2" * exp(abs(q))
    for m in 1:order + 1
        remainder *= abs(q) / interval(m)
    end
    error_bound = interval(-remainder, remainder)
    moments = moments .+ (q isa Complex ? complex(error_bound, error_bound) : error_bound)

    # u(x) = c₀ + 2Σ cₖTₖ(x) and t = center + half_width*x.
    moments[2:end] .*= I"2"
    integral = LinearOperator(space(u), ScalarSpace(), reshape(moments, 1, :))
    value = only(coefficients(integral * u))
    value *= interval(Float64, half_width) * exp(interval(Float64, rate) * interval(Float64, center))
    if !(isguaranteed(value) && iscommon(value))
        error("The weighted Chebyshev integral has no finite guaranteed enclosure.")
    end

    return value
end


# Form the spatial scalar product before taking norms or integrating in time.
function chebyshev_spatial_pairing(A, K_A, B, K_B; exponent = 0)

    if !(size(A, 2) == length(spatial_modes(K_A)) &&
         size(B, 2) == length(spatial_modes(K_B)) &&
         all(isguaranteed, A) && all(isguaranteed, B))
        error("The two Chebyshev fields must contain guaranteed coefficients on their spatial modes.")
    end
    degree_A = size(A, 1) - 1
    degree_B = size(B, 1) - 1
    K = min(K_A, K_B)
    # Only the larger field needs projection onto the common spatial modes.
    K_A > K && (A = truncate_coefficients(A, K_A, K, degree_A))
    K_B > K && (B = truncate_coefficients(B, K_B, K, degree_B))
    weights = [pown(interval(kx^2 + ky^2), exponent) for (kx, ky) in spatial_modes(K)]
    left = interval.(Float64, A) .* transpose(weights)
    products = I"2" * (left * transpose(interval.(Float64, B)))
    result = zeros(Interval{Float64}, Chebyshev(degree_A + degree_B))
    basis = zeros(Interval{Float64}, Chebyshev(degree_A))

    # Row m contains the spatial pairings with the mth coefficient of A.
    # Multiply it by the corresponding basis polynomial, 1 for m=0 and 2Tₘ otherwise.
    for m in 0:degree_A
        basis[m] = I"1"
        row = Sequence(Chebyshev(degree_B), view(products, m + 1, :))
        radd!(result, basis * row)
        basis[m] = I"0"
    end

    all(isguaranteed, coefficients(result)) || error("The spatial pairing has no guaranteed enclosure.")

    return result
end
