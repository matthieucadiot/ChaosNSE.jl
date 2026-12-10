include("../proof/proof_periodic.jl")
include("../proof/proof_floquet.jl")
include("../proof/proof_parameterization.jl")
include("workers.jl")
include("products.jl")
include("periodic_workers.jl")
include("proof_periodic.jl")
include("proof_floquet.jl")
include("proof_parameterization.jl")


# One Julia process per existence problem releases its Fourier workspaces before the next stage.
function run_stage(stage, inputs, directory, signature, cover)

    proof_run_id[] = signature
    proof_progress("Starting $stage with $(Threads.nthreads(:default)) Julia threads, " *
        "one BLAS thread, $(round(Sys.free_memory()/2.0^30; digits=1)) GiB free.")
    if stage == "periodic"
        result = parallel_periodic_orbit(inputs, directory; cover = isempty(cover) ? nothing : cover)
    elseif stage == "floquet"
        orbit = read_proof_result(directory, "bounds_periodic")
        result = parallel_floquet_pair(inputs, directory, orbit)
    elseif stage == "parameterization"
        orbit = read_proof_result(directory, "bounds_periodic")
        bundle = read_proof_result(directory, "bounds_floquet")
        result = parallel_parameterization(inputs, directory, orbit, bundle)
    else
        error("Unknown proof stage $stage.")
    end
    result["existence_proved"] || error("The $stage proof did not close.")
    proof_progress("Finished $stage. Peak resident memory $(round(Sys.maxrss()/2.0^30; digits=2)) GiB.")
end


if abspath(PROGRAM_FILE) == @__FILE__
    run_stage(ARGS...)
end
