############ Fourier products for the small residuals (128 bits) ############

# B(A,B) has multiplier (h₁k₂−h₂k₁)/|h|². The linearized term also contains B(B,A).
function fourier_transport(A, K_A, B, K_B; character_A = 0, character_B = 0,
                           symmetric = true, retained_K = K_A + K_B,
                           retained_M = size(A, 1) + size(B, 1) - 2,
                           normwise_inverse = false)

    check_character(A, K_A, character_A)
    check_character(B, K_B, character_B)
    M_A, M_B = size(A, 1) - 1, size(B, 1) - 1
    K, M = K_A + K_B, M_A + M_B
    if !(0 <= retained_K <= K && 0 <= retained_M <= M)
        throw(ArgumentError("The retained Fourier rectangle must lie within the product support ($K,$M)."))
    end

    # The packed indices repeat after 2L in space and 2Lt in time. Keep both inputs
    # distinct and prevent any product mode from wrapping into the retained rectangle.
    L = nextprod((2, 3, 5), 1 + max(K_A, K_B, (K + retained_K) ÷ 2))
    Lt = nextprod((2, 3, 5), 1 + max(M_A, M_B, (M + retained_M) ÷ 2))
    shape = (L, L, Lt)
    even = AcbRefVector(prod(shape); prec = 128)
    odd = AcbRefVector(prod(shape); prec = 128)
    phase = product_phase_grid(shape)
    # B(A,B) contains the two determinant terms. The linearization adds B(B,A).
    orders = ((A, K_A, character_A, B, K_B, character_B),
              (B, K_B, character_B, A, K_A, character_A))
    for j in 1:(symmetric ? 2 : 1)
        U, K_U, χ_U, V, K_V, χ_V = orders[j]
        for (i, k, sign) in ((1, 2, 1), (2, 1, -1))
            println("Transport product, derivatives ", (i, k), " on ", shape)
            u_even = packed_derivative(U, K_U, shape, 0, i, true; character = χ_U)
            u_odd = packed_derivative(U, K_U, shape, 1, i, true; character = χ_U)
            for parity in 0:1
                v = packed_derivative(V, K_V, shape, parity, k, false; character = χ_V)
                add_transport_products!(even, odd, u_even, u_odd, v, parity, phase, sign)
                v = nothing
                GC.gc()
            end
            u_even = u_odd = nothing
            GC.gc()
        end
    end

    phase = nothing
    GC.gc()

    if normwise_inverse
        # Both parity blocks have disjoint support. The squared Parseval weight
        # on the stored half of the modes is at most 4/|k|² ≤ 2.
        even_error = inverse_transform_norm!(even, shape)
        odd_error = inverse_transform_norm!(odd, shape)
        transform_error = sqrt(I"2") * hypot(even_error, odd_error)
    else
        inverse_transform!(even, shape)
        inverse_transform!(odd, shape)
        transform_error = I"0"
    end

    return (; even, odd, shape, transform_error, K = retained_K, M = retained_M,
            complete = retained_K == K && retained_M == M, character = character_A + character_B)
end


# Negative roots of unity for the phase shift when two odd modes are added.
function arb_fourier_roots(shape)

    roots = [AcbRefVector(n; prec = 128) for n in shape]
    for (row, n) in zip(roots, shape)
        Arblib.unit_roots!(row, -n, n)
    end

    return roots
end


# Tensor product of the phase factors in the two spatial axes and in time.
function product_phase_grid(shape)

    roots = arb_fourier_roots(shape)
    phase = AcbRefVector(prod(shape); prec = 128)

    for c in 1:shape[3], b in 1:shape[2], a in 1:shape[1]
        j = a + shape[1] * (b - 1 + shape[2] * (c - 1))
        Arblib.mul!(phase[j], roots[1][a], roots[2][b])
        Arblib.mul!(phase[j], phase[j], roots[3][c])
    end

    return phase
end


# Equal spatial parities give an even output. Opposite parities give an odd output.
function add_transport_products!(even, odd, u_even, u_odd, v, parity, phase, sign)

    u, w = parity == 0 ? (u_even, u_odd) : (u_odd, u_even)
    term = Acb(prec = 128)
    for j in eachindex(v)
        Arblib.mul!(term, u[j], v[j])
        if parity == 1
            # The odd–odd term shifts one packed index. The Chebyshev phase repeats in time.
            Arblib.mul!(term, term, phase[mod1(j, length(phase))])
        end
        if sign == 1
            Arblib.add!(even[j], even[j], term)
            Arblib.addmul!(odd[j], w[j], v[j])
        else
            Arblib.sub!(even[j], even[j], term)
            Arblib.submul!(odd[j], w[j], v[j])
        end
    end

    return nothing
end


# Index a signed Fourier mode in the transform's periodic array layout.
function packed_index(kx, ky, n, shape, character = 0)

    # A mode has (kₓ,kᵧ,n) = (2a+p,2b+p,2c+p+χ), where p∈{0,1} and χ is the temporal character.
    parity = mod(kx, 2)
    a = (kx - parity) ÷ 2
    b = (ky - parity) ÷ 2
    c = (n - parity - character) ÷ 2
    index = 1 + mod(a, shape[1]) + shape[1] * (mod(b, shape[2]) + shape[2] * mod(c, shape[3]))

    # Block 1 holds p=0 and block 2 holds p=1.
    return parity + 1, index
end


# Diagonal of a spatial Fourier derivative or Laplacian on the stored modes.
function spatial_fourier_diagonal(op, K)

    # These operators are diagonal on the unit-frequency torus. Only the stored modes are needed.
    S = Fourier(K, 1) ⊗ Fourier(K, 1)
    return [RadiiPolynomial.getcoefficient(op, (S, k), (S, k), Complex{Int}) for k in spatial_modes(K)]
end


# The two factors of i in the transport determinant are already included in its sign.
function spatial_transport_factors(K, coordinate, inverse_laplacian)

    derivative = (Derivative(1, 0), Derivative(0, 1))[coordinate]
    gradient = imag.(spatial_fourier_diagonal(derivative, K))
    inverse_laplacian || return gradient

    return gradient .// (-real.(spatial_fourier_diagonal(Laplacian(), K)))
end


# Pack the differentiated Fourier coefficients on the transform grid, restoring their symmetries.
function packed_derivative(C, K, shape, parity, coordinate, inverse_laplacian;
                           character = 0)

    values = AcbRefVector(prod(shape); prec = 128)
    temporary = Acb(prec = 128)
    factors = spatial_transport_factors(K, coordinate, inverse_laplacian)

    for (j, k) in enumerate(spatial_modes(K))
        mod(k[1], 2) == parity || continue
        factor = factors[j]

        for n in 0:size(C, 1) - 1
            mod(n - k[1] - character, 2) == 0 || continue

            # Recover ±k by spatial symmetry and ±n by conjugation.
            for sign_space in (-1, 1)
                kx = sign_space * k[1]
                ky = sign_space * k[2]
                multiplier = sign_space * numerator(factor)

                for sign_time in (-1, 1)
                    n == 0 && sign_time == -1 && continue
                    coefficient = C[n + 1, j]

                    if sign_time == -1
                        coefficient = conj(coefficient)
                    end

                    _, index = packed_index(kx, ky, sign_time * n, shape, character)

                    Arblib.set!(temporary, coefficient)
                    Arblib.mul!(temporary, temporary, multiplier)

                    if inverse_laplacian
                        Arblib.div!(temporary, temporary, denominator(factor))
                    end

                    Arblib.set!(values[index], temporary)
                end
            end
        end
    end

    return tensor_dft!(values, shape)
end


# Arblib takes the tensor dimensions in the reverse of Julia storage order.
function tensor_dft!(values, shape)

    Arblib.dft_prod!(values, values, reverse(collect(shape)), 3)
    return values
end


# Transform grid values back to Fourier coefficients with the package normalization.
function inverse_transform!(values, shape)

    # Arblib supplies the forward product DFT. Its inverse is conj(F(conj(v)))/length(v).
    for z in values
        Arblib.conj!(z, z)
    end
    tensor_dft!(values, shape)
    for z in values
        Arblib.conj!(z, z)
    end
    Arblib.div!(values, values, UInt(length(values)))

    return values
end


# Replace the complex balls by their midpoints. Sum the squared radii of
# the real and imaginary parts to bound the error in the Euclidean norm.
function center_fourier_balls!(values)

    squared = Mag(0)
    for z in values
        re = Arblib.radref(Arblib.realref(z))
        im = Arblib.radref(Arblib.imagref(z))
        Arblib.addmul!(squared, re, re)
        Arblib.addmul!(squared, im, im)
        Arblib.get_mid!(z, z)
    end

    return upper_bound(sqrt(interval(Float64, Arb(squared))))
end


# In the corrected periodic residual we need a single error in L²H⁻¹.
# An inverse DFT of length n divides Euclidean errors by √n (Parseval).
function inverse_transform_norm!(values, shape)

    error = center_fourier_balls!(values)
    for z in values
        Arblib.conj!(z, z)
    end

    stride = 1
    for n in shape
        line = AcbRefVector(n; prec = 128)
        block = stride * n
        for first in 1:block:length(values), offset in 0:stride-1
            start = first + offset
            for j in 1:n
                line[j] = values[start + (j - 1) * stride]
            end
            Arblib.dft!(line, line)
            Arblib.div!(line, line, UInt(n))
            for j in 1:n
                values[start + (j - 1) * stride] = line[j]
            end
        end
        # The new radii enclose the arithmetic on the preceding midpoints.
        error = error / sqrt(interval(n)) + center_fourier_balls!(values)
        stride = block
    end

    for z in values
        Arblib.conj!(z, z)
    end
    return error
end


# Add the linear term (inΩ + ν|k|² + shift)C to the full transport product.
# For the orbit, forcing adds the Fourier coefficient of 4cos(4y).
function fourier_residual(C, K, Ω, product; retained_K, retained_M, shift = 0, forcing = false)

    # The full residual uses a separate enclosure for each Fourier coefficient.
    if !iszero(product.transform_error)
        throw(ArgumentError("The full residual requires coefficientwise transport enclosures."))
    end
    # norm_outside includes every omitted coefficient of the full transport product.
    if !product.complete || K > product.K || size(C, 1) - 1 > product.M
        throw(ArgumentError("The residual norm requires the full product and the support of the linear profile."))
    end
    if retained_K < 0 || retained_M < 0
        throw(ArgumentError("The retained Fourier orders must be nonnegative."))
    end
    check_character(C, K, product.character)
    if !all(x -> isguaranteed(interval(x)), (Ω, shift))
        throw(ArgumentError("The frequency and the shift must have guaranteed enclosures."))
    end
    if forcing && isodd(product.character)
        throw(ArgumentError("The steady forcing belongs to temporal character zero."))
    end
    M = size(C, 1) - 1
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(K)))
    retained = spatial_modes(retained_K)
    retained_positions = Dict(k => j for (j, k) in enumerate(retained))
    residual = zeros(Complex{Interval{Float64}}, retained_M + 1, length(retained))

    ν = Arb(19) / 500
    dt = fourier_derivative_factors(M, 1, interval(BigFloat, Ω))
    all(isguaranteed, dt) || error("The temporal Fourier derivative lost its interval guarantee.")
    time_frequencies = Arb.(imag.(dt))
    laplacian = real.(spatial_fourier_diagonal(Laplacian(), product.K))
    rate = Arb(shift)
    total, outside, term = Arb(0), Arb(0), Arb(0)
    value, coefficient = Acb(0), Acb(0)

    for (j, (kx, ky)) in enumerate(spatial_modes(product.K))
        kk = -laplacian[j]
        column = get(positions, (kx, ky), 0)
        retained_column = get(retained_positions, (kx, ky), 0)

        for n in 0:product.M
            iseven(n - kx - product.character) || continue
            parity, index = packed_index(kx, ky, n, product.shape, product.character)
            Arblib.set!(value, parity == 1 ? product.even[index] : product.odd[index])

            if column != 0 && n <= M
                Arblib.set!(coefficient, C[n + 1, column])
                multiplier = Acb(ν * kk + rate, time_frequencies[n + 1])
                Arblib.addmul!(value, multiplier, coefficient)
            end
            if forcing && (kx, ky, n) == (0, 4, 0)
                Arblib.add!(value, value, 2)
            end

            # H⁻¹ counts both spatial signs and, for n > 0, both time signs.
            Arblib.sqr!(term, Arblib.realref(value))
            Arblib.addmul!(term, Arblib.imagref(value), Arblib.imagref(value))
            Arblib.mul!(term, term, n == 0 ? 2 : 4)
            Arblib.div!(term, term, kk)
            Arblib.add!(total, total, term)
            if retained_column != 0 && n <= retained_M
                residual[n + 1, retained_column] = interval(Float64, value)
            else
                Arblib.add!(outside, outside, term)
            end
        end
    end

    # On small grids the forcing can lie beyond the entire transport support.
    if forcing && product.K < 4
        term = Arb(1) / 2              # the two modes (0,±4) contribute 2 × 2²/4²
        Arblib.add!(total, total, term)
        if retained_K >= 4
            residual[1, retained_positions[(0, 4)]] = I"2"
        else
            Arblib.add!(outside, outside, term)
        end
    end

    norm_residual = interval(BigFloat, sqrt(total))
    norm_outside = interval(BigFloat, sqrt(outside))
    if !(all(isguaranteed, residual) && isguaranteed(norm_residual) && isguaranteed(norm_outside))
        error("The Fourier residual and its H⁻¹ norms must have guaranteed enclosures.")
    end

    return (; residual, norm_residual, norm_outside)
end


############ Residuals of the periodic adjoints ############

# Prepare the orbit transforms shared by the adjoint residual computations.
function prepare_adjoint_products(Γ, K, N, M)

    check_character(Γ, K, 0)
    L = nextprod((2, 3, 5), K + N + 1)
    Lt = nextprod((2, 3, 5), size(Γ, 1) + M)
    shape = (L, L, Lt)
    transforms = AcbRefVector[]

    # For each parity, store ∇(−Δ)⁻¹Γ̄ followed by ∇Γ̄.
    for parity in 0:1
        for (coordinate, inverse_laplacian) in ((1, true), (2, true), (1, false), (2, false))
            values = packed_derivative(Γ, K, shape, parity, coordinate, inverse_laplacian)
            push!(transforms, values)
        end
    end

    roots = arb_fourier_roots(shape)

    return (; transforms, roots, shape, K, M = size(Γ, 1) - 1)
end


# Compute the complete residual of one real adjoint row.
# other supplies the companion row when the Floquet exponent is represented by a real 2×2 block.
function adjoint_polynomial_residual(field, other, a, b, N, Ω, character, prepared)

    if !all(x -> isguaranteed(interval(x)), (a, b, Ω))
        throw(ArgumentError("The Floquet rates and frequency must have guaranteed enclosures."))
    end
    check_character(field, N, character)

    M = size(field, 1) - 1
    if prepared.K + N >= prepared.shape[1] || prepared.M + M >= prepared.shape[3]
        throw(DimensionMismatch("The prepared adjoint transform cannot contain the full product at orders $(prepared.K + N), $(prepared.M + M)."))
    end
    if b != 0
        size(other) == size(field) || throw(DimensionMismatch("Coupled adjoint rows must have the same space-time orders."))
        check_character(other, N, character)
    end
    transforms = AcbRefVector[]

    for parity in 0:1, coordinate in 1:2
        values = packed_derivative(field, N, prepared.shape, parity, coordinate, false;
                                   character)
        push!(transforms, values)
    end

    # For Γ̄, form the same determinant with ∇(−Δ)⁻¹Γ̄ and with ∇Γ̄.
    ax, ay, bx, by, cx, cy, dx, dy = prepared.transforms
    ex, ey, fx, fy = transforms                 # even and odd parts of ∇ψ
    output = [Acb(prec = 128) for i in 1:4]
    factors = ((ax, ay, cx, cy, output[1], output[2]),
               (bx, by, dx, dy, output[3], output[4]))
    phase = Acb(prec = 128)
    temporary = Acb(prec = 128)
    Lx, Ly, Lt = prepared.shape
    roots = prepared.roots

    for t in 1:Lt, y in 1:Ly, x in 1:Lx
        j = x + Lx * (y - 1 + Ly * (t - 1))
        Arblib.mul!(phase, roots[1][x], roots[2][y])
        Arblib.mul!(phase, phase, roots[3][t])

        for (ux, uy, vx, vy, even, odd) in factors
            # u and v are the even and odd factors. An odd–odd product carries the phase shift.
            Arblib.mul!(temporary, vx[j], fy[j])
            Arblib.submul!(temporary, vy[j], fx[j])
            Arblib.mul!(even, phase, temporary)
            Arblib.addmul!(even, ux[j], ey[j])
            Arblib.submul!(even, uy[j], ex[j])

            Arblib.mul!(odd, ux[j], fy[j])
            Arblib.submul!(odd, uy[j], fx[j])
            Arblib.addmul!(odd, vx[j], ey[j])
            Arblib.submul!(odd, vy[j], ex[j])
        end

        # Both determinants use ∇ψ. Overwrite its four entries after evaluating both.
        for i in eachindex(output)
            Arblib.set!(transforms[i][j], output[i])
        end
    end

    for values in transforms
        inverse_transform!(values, prepared.shape)
    end

    # The product support is the sum of the two Fourier supports.
    output_K = prepared.K + N
    output_M = prepared.M + M
    R = zeros(Complex{Interval{Float64}}, output_M + 1, length(spatial_modes(output_K)))
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(N)))
    value = Acb(0)
    coefficient = Acb(0)
    ν = Arb(19) / 500
    dt = fourier_derivative_factors(M, 1, interval(BigFloat, Ω))
    all(isguaranteed, dt) || error("The temporal Fourier derivative lost its interval guarantee.")
    time_frequencies = Arb.(imag.(dt))
    laplacian = real.(spatial_fourier_diagonal(Laplacian(), output_K))
    rate, coupling = Arb(a), Arb(b)

    for (j, (kx, ky)) in enumerate(spatial_modes(output_K))
        kk = -laplacian[j]
        column = get(positions, (kx, ky), 0)

        for n in 0:output_M
            iseven(n - kx - character) || continue
            parity, index = packed_index(kx, ky, n, prepared.shape, character)
            Arblib.set!(value, transforms[parity][index])
            Arblib.div!(temporary, transforms[parity + 2][index], kk)
            Arblib.sub!(value, value, temporary)

            # Add (inΩ̄ − ν|k|² − a)ψ and the companion row bψ when present.
            if column != 0 && n <= M
                Arblib.set!(coefficient, field[n + 1, column])
                multiplier = Acb(-ν * kk - rate, time_frequencies[n + 1])
                Arblib.addmul!(value, multiplier, coefficient)

                if b != 0
                    Arblib.set!(coefficient, other[n + 1, column])
                    Arblib.addmul!(value, coefficient, coupling)
                end
            end

            R[n + 1, j] = interval(Float64, value)
        end
    end

    return R, output_K
end


############ Float64 tensor DFT and its Frobenius error bound ############

# Enclose the normalized one-dimensional DFT matrix and its global rounding error.
function floating_dft_matrix(n)

    if n <= 0
        throw(ArgumentError("The DFT length must be positive."))
    end

    # Arblib's unitary DFT matrix has entries exp(−2πijk/n)/√n.
    F = interval.(Float64, Arblib.dft!(AcbRefMatrix(n, n; prec = 64), 0))

    # Real block representation acting on [Re(x); Im(x)].
    U, V = real.(F), imag.(F)
    real_matrix = [U -V; V U]

    return floating_matrix(real_matrix)
end


# Apply the unitary tensor DFT, one coordinate at a time.
function floating_dft(A, matrices; inverse = false)

    dimensions = size(A.value)
    for coordinate in eachindex(dimensions)
        matrix = matrices[coordinate]
        # Put all transforms along this axis into the columns of X.
        permutation = [coordinate; [j for j in 1:ndims(A.value) if j != coordinate]]
        values = reshape(permutedims(A.value, permutation), dimensions[coordinate], :)
        if inverse
            # The transpose of the real block matrix represents the adjoint, hence the inverse DFT.
            matrix = (; value = transpose(matrix.value), error = matrix.error)
        end

        n = dimensions[coordinate]

        # A real midpoint needs only the first n columns. A.error still covers both complex components.
        if all(isreal, values)
            X = (; value = real.(values), error = I"0")
            matrix = (; value = matrix.value[:, 1:n], error = matrix.error)
        else
            X = (; value = [real.(values); imag.(values)], error = I"0")
        end

        # One real matrix product computes all the columns. Restore their tensor order.
        result = floating_product(matrix, X)
        transformed = complex.(result.value[1:n, :], result.value[n + 1:2n, :])
        transformed = reshape(transformed, Tuple(dimensions[j] for j in permutation))
        value = permutedims(transformed, invperm(permutation))

        # The exact DFT is unitary, so the input error enters with coefficient one.
        error = A.error + result.error
        A = (; value, error = interval(sup(error)))
    end

    return A
end


# Bound the rounding error of a complex Float64 array operation from interval evaluation.
function floating_complex_rounding(value, operation, A, B)

    if !(size(value) == size(A) == size(B))
        throw(DimensionMismatch("The pointwise product or sum requires arrays of the same shape."))
    end
    if !all(isfinite, value)
        error("The pointwise operation has a nonfinite midpoint.")
    end
    errors = Array{Float64}(undef, size(value))

    for j in eachindex(value)
        # Enclose the operation on the exact stored Float64 midpoints.
        a = interval(A[j])
        b = interval(B[j])
        c = interval(value[j])
        errors[j] = mag(operation(a, b) - c)
    end

    return frobenius_bound(errors)
end


# Add complex midpoint arrays, including input and addition errors.
function floating_complex_sum(A, B; subtract = false)

    operation = subtract ? (-) : (+)
    value = operation.(A.value, B.value)
    error = floating_complex_rounding(value, operation, A.value, B.value)
    error += A.error + B.error

    return (; value, error = interval(sup(error)))
end


# Bound the largest absolute entry of a complex midpoint array.
function floating_complex_maximum(A)

    # Absolute values of real Float64 numbers are exact.
    real_bound = interval(maximum(abs ∘ real, A))
    imag_bound = interval(maximum(abs ∘ imag, A))

    return hypot(real_bound, imag_bound)
end


# Multiply arrays pointwise and propagate their global ℓ² errors.
function floating_pointwise_product(A, B)

    value = A.value .* B.value
    error = floating_complex_rounding(value, (*), A.value, B.value)
    # For a pointwise product, ‖a .* e‖₂ ≤ ‖a‖∞ ‖e‖₂.
    error += floating_complex_maximum(A.value) * B.error
    error += floating_complex_maximum(B.value) * A.error + A.error * B.error

    return (; value, error = interval(sup(error)))
end


# Subtract two pointwise products while retaining cancellation in the midpoint arrays.
function floating_cross_product(ax, ay, bx, by)

    first = floating_pointwise_product(ax, by)
    second = floating_pointwise_product(ay, bx)

    return floating_complex_sum(first, second; subtract = true)
end


# Evaluate a Fourier derivative on the DFT grid and propagate its global error.
function floating_fourier_derivative(C, K, shape, matrices, parity, coordinate,
    inverse_laplacian; character = 0)

    modes = spatial_modes(K)
    if !(eltype(C) == Complex{Interval{Float64}} && all(isguaranteed, C) && size(C, 2) == length(modes))
        throw(ArgumentError("Expected guaranteed complex Float64 interval coefficients at order $K."))
    end
    values = zeros(ComplexF64, shape)
    errors = zeros(Float64, shape)
    factors = spatial_transport_factors(K, coordinate, inverse_laplacian)

    # The real factors in the transport determinant are kᵢ and kᵢ/|k|².
    for (j, (kx, ky)) in enumerate(modes)
        mod(kx, 2) == parity || continue
        multiplier = interval(factors[j])
        for n in 0:size(C, 1) - 1
            iseven(n - kx - character) || continue
            value = multiplier * C[n + 1, j]
            center = mid(value)
            error = mag(value - interval(center))

            # Fill both signs with the same coefficient error.
            for sign_space in (-1, 1), sign_time in (-1, 1)
                n == 0 && sign_time == -1 && continue
                _, index = packed_index(sign_space * kx, sign_space * ky,
                    sign_time * n, shape, character)
                values[index] = sign_space * (sign_time == 1 ? center : conj(center))
                errors[index] = error
            end
        end
    end
    data = (; value = values, error = frobenius_bound(errors))

    return floating_dft(data, matrices)
end


# Enclose the space-time phase factors combining the even and odd Fourier blocks.
function floating_fourier_phase(shape)

    roots = [[cispi(-I"2" * interval(j) / interval(n)) for j in 0:n - 1] for n in shape]
    values = Array{ComplexF64}(undef, shape)
    errors = Array{Float64}(undef, shape)
    for k in CartesianIndices(values)
        value = roots[1][k[1]] * roots[2][k[2]] * roots[3][k[3]]
        center = mid(value)
        values[k] = center
        errors[k] = mag(value - interval(center))
    end

    return (; value = values, error = frobenius_bound(errors))
end


# Compute the full transport product by Float64 tensor DFTs.
# coefficients encloses the scaled computed centers. error_L2 bounds the remaining error in L²H⁻¹.
function floating_fourier_transport(A, K_A, B, K_B;
    character_A = 0, character_B = 0, symmetric = true)

    check_character(A, K_A, character_A)
    check_character(B, K_B, character_B)
    if !(all(isreal, view(A, 1, :)) && all(isreal, view(B, 1, :)))
        throw(ArgumentError("The temporal mean of each vorticity field must be real."))
    end
    K = K_A + K_B
    M = size(A, 1) + size(B, 1) - 2
    shape = (K + 1, K + 1, M + 1)
    matrix = floating_dft_matrix(shape[1])
    matrices = [matrix, matrix, floating_dft_matrix(shape[3])]
    phase = floating_fourier_phase(shape)
    even = (; value = zeros(ComplexF64, shape), error = I"0")
    odd = (; value = zeros(ComplexF64, shape), error = I"0")
    # Compute B(A,B) and, for the linearization, B(B,A).
    orders = ((A, K_A, character_A, B, K_B, character_B),
              (B, K_B, character_B, A, K_A, character_A))
    for j in 1:(symmetric ? 2 : 1)
        U, K_U, χ_U, V, K_V, χ_V = orders[j]

        # The determinant uses the coordinate pairs (1,2) and (2,1) with opposite signs.
        for (i, k, subtract) in ((1, 2, false), (2, 1, true))
            U_even = floating_fourier_derivative(U, K_U, shape, matrices, 0, i, true; character = χ_U)
            U_odd = floating_fourier_derivative(U, K_U, shape, matrices, 1, i, true; character = χ_U)

            for parity in 0:1
                D = floating_fourier_derivative(V, K_V, shape, matrices, parity, k, false; character = χ_V)
                if parity == 0
                    E = floating_pointwise_product(U_even, D)
                    O = floating_pointwise_product(U_odd, D)
                else
                    # Two odd indices carry a shift of one in the packed array.
                    E = floating_pointwise_product(phase, floating_pointwise_product(U_odd, D))
                    O = floating_pointwise_product(U_even, D)
                end
                even = floating_complex_sum(even, E; subtract)
                odd = floating_complex_sum(odd, O; subtract)
            end
            GC.gc()
        end
    end

    # The two forward DFTs and one inverse DFT leave the convolution divided by √prod(shape).
    even = floating_dft(even, matrices; inverse = true)
    odd = floating_dft(odd, matrices; inverse = true)
    scale = sqrt(interval(prod(shape)))
    C = zeros(Complex{Interval{Float64}}, M + 1, length(spatial_modes(K)))
    character = character_A + character_B
    for (j, (kx, ky)) in enumerate(spatial_modes(K)), n in 0:M
        iseven(n - kx - character) || continue
        parity, index = packed_index(kx, ky, n, shape, character)
        value = parity == 1 ? even.value[index] : odd.value[index]
        C[n + 1, j] = scale * interval(value)
    end
    # Project the temporal mean onto the real axis. This preserves the error bound.
    C[1, :] = real.(C[1, :])

    # The parity blocks have disjoint Fourier support, so their squared errors add.
    error = scale * hypot(even.error, odd.error)
    # In the stored symmetries the Parseval weight in L²H⁻¹ is at most 4/|k|² ≤ 2.
    error_L2 = sqrt(I"2") * error
    if !(all(isguaranteed, C) && isguaranteed(error_L2))
        throw(ArgumentError("Could not enclose the Fourier product and its L²(H⁻¹) error."))
    end

    return (; coefficients = C, K, M, character, error, error_L2)
end
