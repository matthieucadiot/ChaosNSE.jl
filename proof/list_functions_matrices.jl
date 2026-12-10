############ Matrix products with a priori rounding-error bounds ############

# A.value is the numerical matrix A₀ and A.error bounds ‖A−A₀‖_F.
# γ = nu/(1−nu) bounds relative rounding. δ bounds accumulated underflow in n operations.
function float64_roundoff(n)

    u = I"2"^(-53)
    η = interval(nextfloat(0.0))
    d = I"1" - n * u
    if !(inf(d) > 0)
        error("The roundoff estimate requires n⋅u < 1, with n = $n.")
    end

    γ = n * u / d
    δ = n * η / d

    return γ, δ
end


# Rigorous Frobenius-norm upper bound, including rounding of the sum of squares.
function frobenius_bound(A::AbstractArray{Float64})

    check_cholesky_arithmetic()
    # One square and at most one addition per entry.
    S = sum(abs2, A)
    if !isfinite(S)
        error("The numerical sum of squares must be finite to enclose ‖A‖_F.")
    end
    γ, δ = float64_roundoff(I"2" * interval(length(A)))

    # Solve (1−γ)‖A‖_F² ≤ S+δ.
    if !(sup(γ) < 1)
        error("Cannot enclose the Frobenius norm with γ = $γ.")
    end
    bound = sqrt((interval(S) + δ) / (I"1" - γ))

    return interval(sup(bound))
end


# Represent an interval matrix by its Float64 midpoint and one Frobenius error bound.
function floating_matrix(A::AbstractMatrix{Interval{Float64}})

    A₀ = mid.(A)
    if !all(isfinite, A₀) || !all(isguaranteed, A)
        error("A must have guaranteed entries and a finite midpoint.")
    end

    # This single radius includes the uncertainty of every matrix entry.
    δ = frobenius_bound(IntervalArithmetic.radius.(A))

    return (; value = A₀, error = δ)
end


# The parallel driver can distribute the columns of this same midpoint product.
function midpoint_product(A, B)

    return A * B
end


# Multiply Float64 midpoint matrices and enclose all input and rounding errors.
# The returned error bounds the Frobenius norm of the entire matrix error.
function floating_product(A, B)

    check_cholesky_arithmetic()
    if BLAS.get_num_threads() != 1 || !occursin("openblas", lowercase(sprint(show, BLAS.get_config())))
        error("The matrix-product bound uses OpenBLAS with one thread.")
    end

    A₀, B₀ = A.value, B.value
    δA, δB = A.error, B.error
    if !(eltype(A₀) == eltype(B₀) == Float64)
        error("The midpoint product requires two Float64 matrices.")
    end
    for δ in (δA, δB)
        if !(isguaranteed(δ) && 0 <= inf(δ) <= sup(δ) < Inf)
            error("The input Frobenius error bound must be nonnegative and finite, got $δ.")
        end
    end

    # A dot product of length n uses at most 2n rounded operations.
    m, n = size(A₀)
    p = size(B₀, 2)
    C₀ = midpoint_product(A₀, B₀)
    if !all(isfinite, C₀)
        error("The midpoint product has a nonfinite entry.")
    end
    γ, δ = float64_roundoff(I"2" * interval(n))
    NA = frobenius_bound(A₀)
    NB = frobenius_bound(B₀)

    # The underflow term δ bounds one entry, hence δ√(mp) bounds its Frobenius contribution.
    ε = γ * NA * NB + δ * sqrt(interval(m) * interval(p))

    # Expand AB − A₀B₀ as A₀(B−B₀) + (A−A₀)B₀ + (A−A₀)(B−B₀).
    ε += NA * δB + δA * NB + δA * δB
    if !(isguaranteed(ε) && 0 <= inf(ε) <= sup(ε) < Inf)
        error("Could not bound the error in the product, ε = $ε.")
    end

    return (; value = C₀, error = interval(sup(ε)))
end


############ Taylor coefficients of the spatial energy ############

# Enclose Pᵀ(νI + B(h) + V(h)V(h)ᵀ − diag(schur_loss))P through degree four.
function energy_coefficients(B, V, P, ν, schur_loss)

    # Interval matrix products include the rounding and coefficient errors entry by entry.
    Pt = transpose(P)
    metric = floating_matrix(Matrix(Symmetric(Pt * P)))
    B₀ = B[1] + Diagonal(ν .- schur_loss)
    B = [Pt * (b * P) for b in (B₀, B[2], B[3])]
    V = [Pt * v for v in V]

    terms = map(0:4) do r
        # The block product sums Vₐ Vᵀ_{r−a} for a = 0,…,r.
        left = hcat(V[1:r + 1]...)
        right = hcat(V[r + 1:-1:1]...)
        A = left * transpose(right)
        if r <= 2
            A += B[r + 1]
        end

        # The exact coefficient is symmetric. Keep its midpoint and one Frobenius error for the cell test.
        return floating_matrix(Matrix(Symmetric(A)))
    end

    coefficients = [interval.(a.value) for a in terms]
    coefficient_errors = [a.error for a in terms]
    higher_norms = [spectral_norm_bound(coefficients[r]) + coefficient_errors[r] for r in 3:5]
    V_norms = [sqrt(sum(abs2, v)) for v in V]
    # PᵀP is the metric for the target c. Its midpoint also enters the numerical width search.
    numerical = (; A = terms[1].value, derivative = terms[2].value, metric = metric.value)

    return (; coefficients, coefficient_errors, higher_norms, V_norms, numerical,
            metric = interval.(metric.value), metric_error = metric.error)
end


# Bound the part of the energy left after the affine endpoint matrices are removed.
function energy_taylor_remainder(center, h, bound)

    # Degrees two through four are enclosed in norm. The error in PᵀP multiplies the target plus loss.
    error = center.coefficient_errors[1] + h * center.coefficient_errors[2] + bound * center.metric_error
    higher = Sequence(Taylor(2), center.higher_norms)
    error += h^2 * higher(h)

    # Coefficients 5 through 8 of the square bound the corresponding terms of V(h)V(h)ᵀ.
    norms = Sequence(Taylor(4), center.V_norms)
    square = norms^2
    tail = Sequence(Taylor(3), square[5:8])
    error += h^5 * tail(h)
    δ = h^5 * center.observation_remainder
    error += δ * (I"2" * norms(h) + δ)

    return error
end


############ Symmetric positivity test of Rump ############

# Arithmetic assumptions for the Cholesky and matrix-product bounds.
function check_cholesky_arithmetic()

    if rounding(Float64) != RoundNearest || get_zero_subnormals() || Base.JLOptions().fast_math != 0
        error("Use Float64 round-to-nearest, gradual underflow and the default math mode.")
    end
    if !(IntervalArithmetic.default_rounding() isa IntervalArithmetic.IntervalRounding{:correct})
        error("The proof requires IntervalArithmetic rounding = :correct.")
    end

    return nothing
end


# Scalar Cholesky factorization used by the positivity certificate.
# A nonpositive or nonfinite pivot rejects the matrix.
function cholesky_completed!(A::Matrix{Float64})

    # Rump's rounding bound uses binary64 products and sums rounded separately.
    n = size(A, 1)
    if size(A, 2) != n
        throw(DimensionMismatch("Cholesky requires a square matrix."))
    end

    @inbounds for j in 1:n
        # Entries above the j-th pivot of the upper Cholesky factor.
        for i in 1:j - 1
            value = A[i, j]

            for k in 1:i - 1
                product = A[k, i] * A[k, j]
                value = value - product
            end

            A[i, j] = value / A[i, i]

            if !isfinite(A[i, j])
                return false
            end
        end

        # Complete the pivot only when its computed square is positive.
        value = A[j, j]

        for k in 1:j - 1
            product = A[k, j] * A[k, j]
            value = value - product
        end

        if !isfinite(value) || value <= 0
            return false
        end

        A[j, j] = sqrt(value)
    end

    return true
end


# Certify positive definiteness of a symmetric interval matrix by Rump's test.
# Subtract the input radii and Cholesky rounding bound before testing the pivots.
function positive_definite(A::AbstractMatrix{Interval{Float64}}; lower_bound = I"0")

    check_cholesky_arithmetic()
    n = size(A, 1)
    if size(A, 2) != n || n == 0
        throw(DimensionMismatch("The positivity test requires a nonempty square matrix."))
    end
    if !(isguaranteed(lower_bound) && 0 <= inf(lower_bound) <= sup(lower_bound) < Inf)
        error("The proposed eigenvalue lower bound must be nonnegative and finite.")
    end
    lower_bound = interval(Float64, lower_bound)

    # Each entry of the symmetric target must have finite, guaranteed endpoints.
    if !all(a -> isguaranteed(a) && iscommon(a), A)
        error("The positivity test requires bounded matrix entries.")
    end

    midpoint = Matrix{Float64}(undef, n, n)
    radius_sums = fill(I"0", n)

    for j in 1:n, i in 1:j
        # Enclose Aᵢⱼ and Aⱼᵢ about the same midpoint.
        value, upper_radius = midradius(A[i, j])
        radius = max(upper_radius, mag(A[j, i] - interval(value)))
        midpoint[i, j] = value
        midpoint[j, i] = value
        radius_sums[i] += interval(radius)

        if i != j
            radius_sums[j] += interval(radius)
        end
    end

    # Symmetry gives ‖A−midpoint‖₂ ≤ maxᵢ Σⱼ radiusᵢⱼ.
    radius_bound = interval(maximum(sup, radius_sums))
    diagonal = [interval(midpoint[j, j]) for j in 1:n]

    # A positive definite midpoint must be positive on each coordinate vector.
    if any(a -> inf(a) <= 0, diagonal)
        return (; proved = false, lower_bound, radius_bound, rounding_bound = I"0")
    end

    u = I"2"^(-53)
    eta = interval(nextfloat(0.0))
    dimension = interval(n)
    # Rump's rounding bound uses γₙ₊₁, the trace of the midpoint, and a term for underflow.
    t = (dimension + I"1") * u
    if !(sup(t) < 1)
        error("Rump's bound requires (n+1)u < 1, got $t.")
    end
    γ = t / (I"1" - t)
    if !(sup(γ) < 1)
        error("Rump's bound requires γ < 1, got $γ.")
    end
    underflow = I"3" * dimension * (I"2" * dimension + interval(maximum(sup, diagonal))) * eta
    rounding_bound = γ / (I"1" - γ) * sum(diagonal) + underflow
    if !isguaranteed(rounding_bound)
        error("The Cholesky rounding bound could not be enclosed.")
    end

    # Test the midpoint after subtracting the requested lower bound and both error bounds.
    shift = lower_bound + radius_bound + rounding_bound

    for j in 1:n
        # Taking inf rounds the shifted diagonal down, so positivity implies the required inequality.
        midpoint[j, j] = inf(interval(Float64, interval(midpoint[j, j]) - shift))
    end

    # Successful pivots give λ_min(A) > sup(lower_bound).
    proved = all(isfinite, midpoint) && cholesky_completed!(midpoint)

    return (; proved, lower_bound, radius_bound, rounding_bound)
end
