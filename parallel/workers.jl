using Dates, JLD2

const proof_file_lock = ReentrantLock()
const proof_run_id = Ref("")

# Nested products share the same CPU budget as the surrounding proof jobs.
function parallel_worker_count()

    return get(task_local_storage(), :nse_proof_threads, Threads.nthreads(:default))
end


# Both calendars and elapsed times go into the log; the latter use a monotonic clock.
function proof_progress(message)

    println(Dates.now(), "  ", message)
    flush(stdout)
end


# macOS keeps recently read JLD2 pages in its filesystem cache. Credit only part of the
# inactive file-backed pages, leaving another 3 GiB outside the worker budget.
function available_scratch()

    free = Sys.free_memory() / 2.0^30
    if Sys.isapple()
        stats = read(`/usr/bin/vm_stat`, String)
        page_size = match(r"page size of (\d+) bytes", stats)
        pages = Dict(m[1] => parse(Int, m[2]) for m in eachmatch(r"(?m)^([\w -]+):\s*(\d+)\.", stats))
        names = ("Pages inactive", "File-backed pages", "Pages active", "Pages speculative", "Pages throttled")
        if !isnothing(page_size) && all(n -> haskey(pages, n), names)
            inactive, files, active, speculative, throttled = (pages[n] for n in names)
            cached = clamp(files - active - speculative - throttled, 0, inactive)
            free += min(4.0, cached * parse(Int, page_size[1]) / 2.0^31)
        end
    end
    return max(0.0, free - min(3.0, Sys.total_memory() / 2.0^32))
end


# Each worker takes the next job that fits the estimated free RAM. Return results in proof order.
function parallel_map(f, items; gib, label)

    inputs = collect(items)
    isempty(inputs) && return []
    costs = [Float64(gib isa Real ? gib : gib(item)) for item in inputs]
    all(c -> isfinite(c) && c > 0, costs) || error("Each job needs a positive scratch estimate in GiB.")
    limit = parallel_worker_count()
    isempty(proof_run_id[]) || proof_progress("$label: $(length(inputs)) jobs, up to $limit workers.")

    # The inputs are already resident. Leave room for the OS and share the remaining scratch.
    GC.gc()
    budget = available_scratch()
    exclusive = Sys.total_memory() / 2.0^31
    remaining = sortperm(costs; rev = true)
    active = Dict{Int,Task}()
    finished = Channel{Int}(length(inputs))
    results = Vector{Any}(undef, length(inputs))
    failure = nothing

    while !isempty(remaining) || !isempty(active)
        while isnothing(failure) && !isempty(remaining) && length(active) < limit
            used = sum(i -> costs[i], keys(active); init = 0.0)
            free = available_scratch()
            budget = isempty(active) ? free : max(budget, free)
            room = min(budget - used, free)
            index = findfirst(i -> costs[i] <= room &&
                (isempty(active) || (costs[i] < exclusive && all(j -> costs[j] < exclusive, keys(active)))), remaining)
            if isnothing(index)
                isempty(active) || break
                # A large transform must run alone. The OS can reclaim cached file pages.
                GC.gc()
                index = 1
            end
            i = splice!(remaining, index)
            # While a large transform runs alone, its internal matrix products may use every thread.
            inner_threads = isempty(active) && (costs[i] >= exclusive || isempty(remaining)) ? limit : 1
            proof_progress("$label: start $(inputs[i]), $(length(active) + 1) active, " *
                "$(round(free; digits=1)) GiB available for scratch, $(costs[i]) GiB estimated for this job.")
            active[i] = let i = i, inner_threads = inner_threads
                Threads.@spawn begin
                    task_local_storage(:nse_proof_threads, inner_threads)
                    try
                        f(inputs[i])
                    finally
                        put!(finished, i)
                    end
                end
            end
        end
        isempty(active) && break

        # A long job can release its Fourier grids before it finishes. Recheck the available RAM
        # while another job can share its workers. A full-grid transform keeps the machine to itself.
        if isnothing(failure) && length(active) < limit && any(i -> costs[i] < exclusive, remaining) &&
           all(i -> costs[i] < exclusive, keys(active))
            timedwait(() -> isready(finished), 5; pollint = 0.25) == :timed_out && continue
        end
        i = take!(finished)
        task = pop!(active, i)
        try
            results[i] = fetch(task)
            proof_progress("$label: finished $(inputs[i]).")
        catch err
            isnothing(failure) && (failure = err)
        end
    end
    isnothing(failure) || throw(failure)

    T = reduce(typejoin, typeof.(results))
    return Vector{T}(results)
end


############ Checkpoints for a single set of proof inputs ############

# First close the complete JLD2 file, then replace its destination on the same volume.
function save_proof_result(directory, key, result)

    path = joinpath(directory, key * ".jld2")
    mkpath(dirname(path))
    lock(proof_file_lock) do
        temporary = tempname(dirname(path))
        try
            existence_proved = result isa AbstractDict && get(result, "existence_proved", false)
            jldsave(temporary; result, key, run_id = proof_run_id[], existence_proved)
            Base.Filesystem.rename(temporary, path)
        finally
            isfile(temporary) && rm(temporary)
        end
    end
    return result
end


# Every resumed result belongs to the same frozen source, input files and named calculation.
function read_proof_result(directory, key)

    return lock(proof_file_lock) do
        jldopen(joinpath(directory, key * ".jld2"), "r") do file
            if isempty(proof_run_id[]) || file["run_id"] != proof_run_id[] || file["key"] != key
                error("The checkpoint for $key belongs to a different run.")
            end
            return file["result"]
        end
    end
end


# Only completed jobs are reused. The Julia calculation itself runs outside the I/O lock.
function proof_checkpoint(f, directory, key)

    if isfile(joinpath(directory, key * ".jld2"))
        proof_progress("Resume $key.")
        return read_proof_result(directory, key)
    end
    started = time_ns()
    proof_progress("Computing $key.")
    result = f()
    save_proof_result(directory, key, result)
    proof_progress("Saved $key after $(round((time_ns()-started)/1e9; digits=1)) s.")
    return result
end
