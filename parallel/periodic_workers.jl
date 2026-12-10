############ Float64 rounding errors on the Fourier grid ############

# Enclose a complex midpoint operation entry by entry, then sum the errors in the original order.
function floating_complex_rounding(value::Array{ComplexF64}, operation, A::Array{ComplexF64}, B::Array{ComplexF64})

    workers = min(parallel_worker_count(), length(value) ÷ 32768)
    if workers <= 1
        return invoke(floating_complex_rounding, Tuple{Any,Any,Any,Any}, value, operation, A, B)
    end
    size(value) == size(A) == size(B) || throw(DimensionMismatch("The midpoint arrays must have the same shape."))
    all(isfinite, value) || error("The pointwise operation has a nonfinite midpoint.")
    errors = Array{Float64}(undef, size(value))

    # errors[j] bounds the modulus of the error in the jth complex entry.
    Threads.@threads :dynamic for k in 1:workers
        first = fld((k - 1) * length(value), workers) + 1
        last = fld(k * length(value), workers)
        for j in first:last
            product = operation(interval(A[j]), interval(B[j]))
            errors[j] = mag(product - interval(value[j]))
        end
    end
    return frobenius_bound(errors)
end


############ Transport products at 128 bits ############

# Add the even and odd parts of the transport on disjoint portions of the Fourier grid.
function add_transport_products!(even::AcbRefVector, odd::AcbRefVector, u_even::AcbRefVector,
    u_odd::AcbRefVector, v::AcbRefVector, parity, phase::AcbRefVector, sign)

    n = length(v)
    # During a Chebyshev transform the spatial phase repeats. Begin each chunk at a full spatial plane.
    repeated_phase = 0 < length(phase) < n
    stride = repeated_phase ? length(phase) : 1
    planes = cld(n, stride)
    workers = isempty(phase) ? 1 : min(parallel_worker_count(), n ÷ 32768, planes)
    if workers <= 1
        return invoke(add_transport_products!, NTuple{8,Any}, even, odd, u_even, u_odd, v, parity, phase, sign)
    end

    Threads.@threads :dynamic for k in 1:workers
        first = fld((k - 1) * planes, workers) * stride + 1
        last = min(fld(k * planes, workers) * stride, n)
        cells = first:last
        local_phase = repeated_phase ? phase : view(phase, cells)
        # The serial routine owns its Acb temporary and updates the two output views in place.
        add_transport_products!(view(even, cells), view(odd, cells), view(u_even, cells),
            view(u_odd, cells), view(v, cells), parity, local_phase, sign)
    end
    return nothing
end


############ Fourier transforms at 128 bits ############

# Write the space-time DFT as the product of a spatial DFT and a time DFT.
function tensor_dft!(values::AcbRefVector, shape::NTuple{3,Int})

    nx, ny, nt = shape
    plane_size = nx * ny
    length(values) == plane_size * nt || throw(DimensionMismatch("The Fourier grid has the wrong size."))
    workers = min(parallel_worker_count(), length(values) ÷ 4096, nt, plane_size)
    if workers <= 1
        return invoke(tensor_dft!, Tuple{Any,Any}, values, shape)
    end

    # Transform the first two coordinates on each time slice.
    dimensions = [ny, nx]
    Threads.@threads :dynamic for w in 1:workers
        plane = AcbRefVector(plane_size; prec = precision(values))
        for t in fld((w - 1) * nt, workers) + 1:fld(w * nt, workers)
            first = (t - 1) * plane_size + 1
            copyto!(plane, 1, values, first, plane_size)
            Arblib.dft_prod!(plane, plane, dimensions, 2)
            copyto!(values, first, plane, 1, plane_size)
        end
    end

    # At each spatial point, transform the remaining time coordinate.
    Threads.@threads :dynamic for w in 1:workers
        line = AcbRefVector(nt; prec = precision(values))
        for j in fld((w - 1) * plane_size, workers) + 1:fld(w * plane_size, workers)
            for t in 1:nt
                line[t] = values[j + (t - 1) * plane_size]
            end
            Arblib.dft!(line, line)
            for t in 1:nt
                values[j + (t - 1) * plane_size] = line[t]
            end
        end
    end
    return values
end
