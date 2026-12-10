using IntervalArithmetic, RadiiPolynomial, Arblib, LinearAlgebra, JLD2, SHA

# Compute the small residuals with 128-bit Fourier coefficients.
setprecision(BigFloat, 128)
setprecision(Arb, 128)
# Use one BLAS thread per proof worker for the Float64 matrix products.
BLAS.set_num_threads(1)
IntervalArithmetic.configure(nthreads = 1)


# Keep the upper endpoint of a norm bound. Conversion to T rounds it outwards.
function upper_bound(value, T = numtype(value))

    if !(isguaranteed(value) && iscommon(value) && sup(value) >= 0)
        error("Expected a finite guaranteed nonnegative upper bound. Received $value.")
    end
    return interval(T, sup(value))
end


############ Floquet exponents of the numerical orbit ############

# The stored 128-bit point interval defines the numerical exponent λ̄₋₁.
function unstable_rate(λ)

    if !(λ isa Interval{BigFloat} && isguaranteed(λ) && isthin(λ) && 0 < inf(λ) <= sup(λ) < Inf)
        error("The candidate λ̄₋₁ must be a positive BigFloat point interval. Got $λ.")
    end

    return λ
end


# The periodic data store the neutral rate first and λ̄₋₁ second.
function rates_at_unstable_center(rates::AbstractVector, λ)

    unstable = findall(r -> inf(r) > 0, rates)
    if !(iszero(rates[1]) && unstable == [2])
        error("The periodic data must have the neutral row first and the unstable row second.")
    end

    result = interval.(BigFloat, rates)
    result[2] = unstable_rate(λ)

    return result
end


# The connection data put λ̄₋₁ first, then the neutral rate. Each nonreal pair occupies a real 2×2 block.
function rates_at_unstable_center(rates::AbstractMatrix, λ)

    n, m = size(rates)
    unstable = findall(r -> inf(r) > 0, diag(rates))
    if !(n == m && n >= 2 && unstable == [1] && iszero(rates[2, 2]))
        error("The connection rate matrix must have the unstable row first and the neutral row second.")
    end

    result = interval.(BigFloat, rates)
    result[1, 1] = unstable_rate(λ)

    return result
end


# Every proof uses the exponent stored in the Floquet candidate.
function check_unstable_center(certificate, λ)

    λ̄ = unstable_rate(λ)
    if !haskey(certificate, "unstable_rate") || !isequal_interval(certificate["unstable_rate"], λ̄)
        error("Recompute the preceding proof with the stored Floquet exponent λ̄₋₁ = $λ̄.")
    end

    return nothing
end


# Each stage uses the preceding centers and adds its own. Bind cached bounds to these files.
function check_proof_centers(directory, certificates...; include_next = false)

    files = ("periodic_orbit.jld2", "floquet_pair.jld2", "parameterization.jld2")
    count = length(certificates) + include_next
    1 <= count <= length(files) || throw(ArgumentError("Expected one to three proof centers."))
    hashes = Dict{String,String}()
    for i in 1:count
        name = files[i]
        hashes[name] = bytes2hex(open(sha256, joinpath(directory, name)))
        if i <= length(certificates) && get(certificates[i], "center_sha256", nothing) != hashes
            error("The certificate for $name must be recomputed with the current center files.")
        end
    end
    return hashes
end


############ Fourier coefficients in the symmetry space ############

# Column j of a Fourier table corresponds to spatial_modes(K)[j]. Row n+1 is the temporal mode n ≥ 0.
# Spatial symmetry identifies k and −k. The chosen representative has k₂ > 0 or k₂ = 0 < k₁.
function spatial_modes(K)

    modes = Tuple{Int, Int}[]

    # Translation by (π,π) multiplies mode k by (−1)^(k₁+k₂), hence k₁+k₂ must be even.
    for kx in -K:K
        for ky in 0:K
            if (ky > 0 || kx > 0) && iseven(kx + ky)
                push!(modes, (kx, ky))
            end
        end
    end

    return modes
end


# Find the temporal character c ∈ {0,1}, for which n - kx - c is even.
# Fail if the coefficients mix the two symmetry classes.
function coefficient_character(C, K)

    present = falses(2)

    for (j, (kx, _)) in enumerate(spatial_modes(K)), n in 0:size(C, 1) - 1
        if !iszero(C[n + 1, j])
            c = mod(n - kx, 2)
            present[c + 1] = true
        end
    end

    if all(present)
        error("The Fourier coefficients contain both temporal characters.")
    end

    # The zero polynomial has character 0 by convention.
    return present[2] ? 1 : 0
end


# Verify that every coefficient outside the prescribed temporal character vanishes.
function check_character(C, K, character)

    modes = spatial_modes(K)
    if !(K >= 0 && size(C, 1) >= 1 && size(C, 2) == length(modes))
        throw(DimensionMismatch("Expected a temporal mean and one column per spatial mode of order $K."))
    end
    # Conversion to Arb retains interval endpoints. Check the guarantee before this conversion.
    if eltype(C) <: Union{Interval, Complex{<:Interval}} && !all(isguaranteed, C)
        error("The Fourier coefficients must be guaranteed intervals.")
    end
    for (j, (kx, _)) in enumerate(modes), n in 0:size(C, 1) - 1
        if isodd(n - kx - character) && !iszero(C[n + 1, j])
            error("Nonzero Fourier coefficient at temporal mode $n, spatial column $j, outside character $character.")
        end
    end

    return nothing
end


# Restrict a coefficient table from spatial cutoff K to L and temporal order M.
function truncate_coefficients(C, K, L, M)

    # Match spatial modes by (k₁,k₂). Their column indices change with the cutoff.
    positions = Dict(k => j for (j, k) in enumerate(spatial_modes(K)))
    columns = [positions[k] for k in spatial_modes(L)]

    return C[1:M + 1, columns]
end


# Restore both signs of the spatial modes in a centered square coefficient array.
function spatial_table(values, K)

    table = zeros(eltype(values), 2K + 1, 2K + 1)

    for (j, (kx, ky)) in enumerate(spatial_modes(K))
        table[K + 1 + kx, K + 1 + ky] = values[j]
        table[K + 1 - kx, K + 1 - ky] = values[j]
    end

    return table
end


# Read a spatial coefficient, with zero extension outside the stored cutoff.
function coefficient_at(table, kx, ky)

    K = (size(table, 1) - 1) ÷ 2

    return get(table, (K + 1 + kx, K + 1 + ky), zero(eltype(table)))
end


# Upper bounds bₕₖ for coupling an omitted mode h to a retained mode k in Lemma 2.8.
# The table bounds the absolute Fourier coefficients of the orbit.
function convection_energy(table::AbstractMatrix{<:Interval}, rows, columns)

    B = Matrix{eltype(table)}(undef, length(rows), length(columns))

    # With H¹-normalized modes h,k the denominator contributes |h||k|.
    for (j, (kx, ky)) in enumerate(columns)
        kk = interval(kx^2 + ky^2)

        for (i, (hx, hy)) in enumerate(rows)
            hh = interval(hx^2 + hy^2)
            factor = interval(hx * ky - hy * kx) * (inv(hh) - inv(kk))
            factor /= I"2" * sqrt(hh) * sqrt(kk)

            # The two spatial representatives give the coefficients at k−h and k+h.
            B[i, j] = abs(factor) * (coefficient_at(table, kx - hx, ky - hy) +
                                     coefficient_at(table, kx + hx, ky + hy))
        end
    end

    return B
end


# Extract temporal modes n ≥ 0 from a vector-valued Fourier Sequence of order M.
function positive_coefficients(profile, M = nothing)

    S = space(profile)
    if !(S isa CartesianPower{<:Fourier})
        throw(DimensionMismatch("Expected one Fourier series per spatial component."))
    end
    N = order(space(S))
    ω = interval(frequency(space(S)))
    if !(isguaranteed(ω) && isthinone(ω) && (isnothing(M) || M == N))
        throw(DimensionMismatch("Expected unit frequency and temporal order $(isnothing(M) ? N : M). Stored space: $S."))
    end

    # Each component occupies rows −N:N, with the time average in row N+1.
    return reshape(coefficients(profile), 2N + 1, nspaces(S))[N + 1:end, :]
end


# Positive modes determine a real profile only when its stored negative modes are their conjugates.
function real_profile_coefficients(profile, K, M = nothing, character = nothing)

    C = positive_coefficients(profile, M)
    M = size(C, 1) - 1
    full = reshape(coefficients(profile), 2M + 1, :)
    if !(all(isthin, C) && all(isreal, view(C, 1, :)))
        error("Expected a real time mean and point coefficients for the numerical profile.")
    end
    if isnothing(character)
        character = coefficient_character(C, K)
    end
    check_character(C, K, character)
    for j in axes(C, 2), n in 1:M
        minus = full[M + 1 - n, j]
        if !(isguaranteed(minus) && isequal_interval(minus, conj(C[n + 1, j])))
            error("Conjugate symmetry fails at temporal frequency $n, spatial column $j.")
        end
    end
    return C
end


# Convert positive temporal coefficients into a vector-valued Fourier Sequence.
# Negative temporal modes are filled by conjugate symmetry.
function polynomial_sequence(C, K)

    M = size(C, 1) - 1
    d = length(spatial_modes(K))
    if size(C, 2) != d
        throw(DimensionMismatch("Spatial order $K requires $d Fourier columns."))
    end
    values = vcat(conj.(reverse(C[2:end, :], dims = 1)), C)

    # Each component is the temporal Fourier series of a canonical spatial mode.
    return Sequence(Fourier(M, 1)^d, vec(values))
end


############ Fourier envelopes, Sobolev norms and pairings ############

# The time trace from the graph norm to H⁰ has constant C_t = √((π/ξ)coth(2π/ξ)).
function time_trace_constant(ξ)

    if !(isguaranteed(ξ) && iscommon(ξ) && inf(ξ) > 0)
        error("The time trace requires a positive, finite weight ξ.")
    end
    a = interval(Float64, π) / ξ

    return sqrt(a * coth(I"2" * a))
end


# On a unit-coefficient Fourier sequence, differentiation returns the diagonal of ∂ₜʳ.
function fourier_derivative_factors(M, order = 1, ω = I"1")

    frequency = interval(ω)
    series = ones(Complex{typeof(frequency)}, Fourier(M, one(frequency)))
    return differentiate(series, order)[0:M] .* pown(frequency, order)
end


# Spatial coefficient envelope for the d-th temporal Taylor coefficient.
# The multiplier includes 1/d!, so this is not the unscaled derivative when d > 1.
function coefficient_envelope(C, derivative = 0)

    # The 128-bit profiles use positive column sums directly.
    if derivative == 0 && eltype(C) <: Union{Interval{BigFloat}, Complex{Interval{BigFloat}}}
        return [abs(c[1]) + I"2" * sum(abs, view(c, 2:length(c)); init = I"0")
                for c in eachcol(C)]
    end
    M = size(C, 1) - 1
    # (in)ʳ is real for even r and purely imaginary for odd r. Its modulus is the absolute value on that axis.
    axis = iseven(derivative) ? real : imag
    diagonal = fourier_derivative_factors(M, derivative)
    weights = I"2" .* abs.(axis.(diagonal)) ./ interval(Float64, factorial(big(derivative)))
    weights[1] /= I"2"

    return coefficients(LinearOperator(transpose(abs.(C))) * Sequence(weights))
end


# Fourier coefficients of the evaluation row, indexed by n = −M:M.
function fourier_evaluation_row(M, t)

    angle = interval(t)
    # The unit frequency has the same interval type and precision as the phase.
    F = Fourier(M, one(angle))
    row = project(Evaluation(angle), F, Fourier(0, one(angle)), Complex{typeof(angle)})
    return Sequence(F, vec(coefficients(row)))
end


# Row n+1, column r+1 gives the nth Fourier evaluation weight for ∂ₜʳ/r!.
# Positive modes have multiplicity two because the negative coefficients are their conjugates.
function fourier_evaluation_factors(M, t, degree)

    series = fourier_evaluation_row(M, t)
    factors = Matrix{eltype(series)}(undef, M + 1, degree + 1)
    for r in 0:degree
        factors[:, r + 1] = differentiate(series, r)[0:M] ./ interval(numtype(eltype(series)), factorial(big(r)))
    end
    factors[2:end, :] .*= I"2"
    return factors
end


# Apply the same evaluation rows to all spatial components, retaining only the real part.
function fourier_values(C, factors)

    real_values = LinearOperator(transpose(real.(C))) * LinearOperator(real.(factors))
    imaginary_values = LinearOperator(transpose(imag.(C))) * LinearOperator(imag.(factors))
    return coefficients(real_values) - coefficients(imaginary_values)
end


# Evaluate the temporal Taylor coefficients at t, through the requested degree.
function fourier_taylor(C, t, degree)

    return fourier_values(C, fourier_evaluation_factors(size(C, 1) - 1, t, degree))
end


# Normalized L² in time and H^s in space from positive temporal coefficients.
# Include both spatial signs and the conjugate negative temporal modes.
function rigorous_time_space_norm(C, K, exponent)

    result = I"0"

    for (j, (kx, ky)) in enumerate(spatial_modes(K))
        spatial_weight = pown(interval(kx^2 + ky^2), exponent)
        # The time mean represents ±k (factor 2). For n > 0 the two time signs give a factor 4.
        column = I"2" * abs2(C[1, j]) + I"4" * sum(abs2, view(C, 2:size(C, 1), j))
        result += spatial_weight * column
    end

    return sqrt(result)
end


# Both paired Fourier modes and c₀ + 2Σ cₙTₙ have envelope |c₀| + 2Σ|cₙ|.
function rigorous_supremum_norm(C, K, exponent)

    modes = spatial_modes(K)
    if size(C, 2) != length(modes)
        throw(DimensionMismatch("The spatial norm requires one coefficient column per spatial mode."))
    end
    envelope = coefficient_envelope(C)
    result = I"0"

    # Sum both spatial representatives ±k with the H^s weight.
    for (j, (kx, ky)) in enumerate(modes)
        result += I"2" * pown(interval(kx^2 + ky^2), exponent) * abs2(envelope[j])
    end

    bound = sqrt(result)
    isguaranteed(bound) || error("The uniform spatial norm lost its interval guarantee.")
    return bound
end


# Fourier coefficients of the spatial pairings between the adjoints and a profile.
function temporal_pairings(fields, forcing, forcing_K)

    M = size(forcing, 1) - 1
    N = size(first(fields), 1) - 1
    cropped = truncate_coefficients(forcing, forcing_K, 32, M)
    if !all(isguaranteed, cropped)
        error("The retained forcing coefficients must have guaranteed enclosures.")
    end

    # Shift the signed modes −M:M to polynomial powers 0:2M.
    signed = vcat(conj.(reverse(cropped[2:end, :]; dims = 1)), cropped)
    f = [AcbPoly(column; prec = 64) for column in eachcol(signed)]
    result = zeros(Complex{Interval{Float64}}, 2(M + N) + 1, length(fields))

    for j in eachindex(fields)
        ψ = fields[j]
        if size(ψ) != (N + 1, length(f)) || !all(isguaranteed, ψ)
            error("Observation $j requires guaranteed coefficients at the prescribed Fourier orders.")
        end
        signed = vcat(conj.(reverse(ψ[2:end, :]; dims = 1)), ψ)

        # Each polynomial product convolves the time modes. The factor 2 restores ±k.
        pairing = 2 * sum(AcbPoly(column; prec = 64) * f[k] for (k, column) in enumerate(eachcol(signed)))
        for n in 0:2(M + N)
            result[n + 1, j] = interval(Float64, pairing[n])
        end
    end

    return result
end


############ Auxiliary functions for the four proofs ############

# Enclosed matrix products and Fourier convolutions.
include("list_functions_matrices.jl")
include("fourier_transport.jl")

# Periodic inverse, shifted Floquet equations and Taylor recursion.
include("list_functions_floquet.jl")
include("list_functions_parameterization.jl")

# Half-line connection in Fourier–Chebyshev coefficients.
include("list_functions_connection.jl")
include("list_functions_coercivity.jl")
include("list_functions_residual.jl")
include("list_functions_green.jl")
