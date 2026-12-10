# Split a Float64 midpoint product by columns, keeping one BLAS thread per task.
# Each entry still uses one dot product of length n, so floating_product keeps its error bound.
function midpoint_product(A::Union{Matrix{Float64},Transpose{Float64,Matrix{Float64}}}, B::Matrix{Float64})

    m, n = size(A)
    p = size(B, 2)
    n == size(B, 1) || throw(DimensionMismatch("The inner matrix dimensions must agree."))

    # Small products and products inside a parallel batch use the ordinary BLAS call.
    workers = min(parallel_worker_count(), p ÷ 16)
    if workers <= 1 || m * n * p < 8_000_000
        return A * B
    end

    C = Matrix{Float64}(undef, m, p)
    @sync for j in 1:workers
        columns = (fld((j - 1) * p, workers) + 1):fld(j * p, workers)
        Threads.@spawn begin
            check_cholesky_arithmetic()
            # The views are contiguous column blocks. Each task has its own part of C.
            mul!(view(C, :, columns), A, view(B, :, columns))
        end
    end
    return C
end
