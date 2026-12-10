using Dates, SHA, TOML, JLD2
using FileWatching.Pidfile: mkpidlock

# These seven files are the inputs of the periodic, Floquet and Taylor proofs.
const inputs = ["parameters", "periodic_reference", "periodic_orbit", "periodic_correction",
    "floquet_pair", "floquet_count", "parameterization"]
const stages = ["periodic", "floquet", "parameterization"]


# On macOS, a sequential digest of the input files need not fill the filesystem cache.
function input_digest(path)

    return open(path, "r") do io
        if Sys.isapple()
            ccall(:fcntl, Cint, (Cint, Cint, Cint...), fd(io), 48, 1)  # F_NOCACHE
        end
        bytes2hex(sha256(io))
    end
end


# Store the small sources in the run directory. The JLD2 inputs are read in place.
function prepare_run(directory, input_dir, project)

    signature_file = joinpath(directory, "inputs.toml")
    snapshot = joinpath(directory, "source")
    fresh = !isfile(signature_file)
    if fresh
        mkpath(snapshot)
        for folder in ("parallel", "proof")
            mkpath(joinpath(snapshot, folder))
            for file in readdir(joinpath(project, folder))
                endswith(file, ".jl") || continue
                cp(joinpath(project, folder, file), joinpath(snapshot, folder, file); force = true)
            end
        end
        for file in ("Project.toml", "Manifest.toml")
            cp(joinpath(project, file), joinpath(snapshot, file); force = true)
        end
    end

    files = Dict{String,String}()
    for (root, _, names) in walkdir(snapshot), name in names
        path = joinpath(root, name)
        files["source/" * relpath(path, snapshot)] = bytes2hex(open(sha256, path))
    end
    println("Checking the seven input files for this run."); flush(stdout)
    for name in inputs
        file = name * ".jld2"
        files["data/" * file] = input_digest(joinpath(input_dir, file))
    end
    if fresh
        temporary = tempname(directory)
        open(temporary, "w") do io
            TOML.print(io, files; sorted = true)
        end
        Base.Filesystem.rename(temporary, signature_file)
    elseif files != TOML.parsefile(signature_file)
        error("The input data or frozen proof files have changed. Choose a new run directory.")
    end
    return bytes2hex(open(sha256, signature_file))
end


# Record each attempt separately. Wall seconds include Julia startup, compilation and checkpoint I/O.
function record_time(directory, stage, state, seconds)

    path = joinpath(directory, "timings.tsv")
    fresh = !isfile(path)
    open(path, "a") do io
        fresh && println(io, "local_time\tstage\tevent\twall_seconds")
        println(io, Dates.now(), '\t', stage, '\t', state, '\t', round(seconds; digits=3))
    end
end


# Use three fresh processes in dependency order. The job queue inside each process runs in parallel.
function run_first_three(directory, cover)

    project = dirname(@__DIR__)
    input_dir = abspath(get(ENV, "NSE_DATA_DIR", joinpath(project, "data")))
    mkpath(directory)
    mkpidlock(joinpath(directory, "run.pid"); wait = false, stale_age = 120) do
        before = time_ns()
        signature = prepare_run(directory, input_dir, project)
        record_time(directory, "inputs", "verified", (time_ns()-before)/1e9)
        frozen = joinpath(directory, "source")
        data = joinpath(directory, "data")
        mkpath(data)

        for stage in stages
            if isfile(joinpath(data, "bounds_$stage.jld2"))
                # The stage file was atomically saved after its checks. Verify its identity on resume.
                valid = jldopen(joinpath(data, "bounds_$stage.jld2"), "r") do file
                    file["run_id"] == signature && file["key"] == "bounds_$stage" && file["existence_proved"]
                end
                valid || error("The saved $stage certificate belongs to a different calculation.")
                println("Using the completed $stage certificate.")
                continue
            end
            before = time_ns()
            record_time(directory, stage, "started", 0)
            log = joinpath(directory, stage * ".log")
            println("Running $stage. Log: $log"); flush(stdout)
            command = `$(Base.julia_cmd()) --startup-file=no --project=$frozen --threads=$(Threads.nthreads(:default)),0 --gcthreads=2 --heap-size-hint=20G $(joinpath(frozen,"parallel","stage.jl")) $stage $input_dir $data $signature $cover`
            process = open(log, "a") do io
                run(pipeline(ignorestatus(command); stdout = io, stderr = io))
            end
            seconds = (time_ns() - before) / 1e9
            record_time(directory, stage, success(process) ? "verified" : "stopped", seconds)
            success(process) || error("$stage stopped after $(round(seconds)) s. See $log.")
            println("Verified $stage in $(round(seconds; digits=1)) s."); flush(stdout)
        end
    end
end


if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) <= 2 || error("Usage: run.jl [run-directory] [saved-periodic-cover.jld2]")
    directory = abspath(isempty(ARGS) ? joinpath(@__DIR__, "results") : ARGS[1])
    cover = length(ARGS) == 2 ? abspath(ARGS[2]) : ""
    run_first_three(directory, cover)
end
