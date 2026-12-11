# A computer-assisted proof of a transverse homoclinic orbit in the Navier–Stokes equations

Table of contents

- [Introduction](#introduction)
- [The two-dimensional Navier–Stokes equations](#the-two-dimensional-navierstokes-equations)
  - [The periodic orbit](#the-periodic-orbit)
  - [The unstable Floquet direction](#the-unstable-floquet-direction)
  - [The local unstable manifold](#the-local-unstable-manifold)
  - [The homoclinic connection](#the-homoclinic-connection)
- [Utilisation and References](#utilisation-and-references)
  - [Proof data](#proof-data)
  - [Running the proofs](#running-the-proofs)
  - [Parallel computation](#parallel-computation)
- [License and Citation](#license-and-citation)
- [Contact](#contact)

## Introduction

This repository contains the Julia code associated with the article

**[1]** M. Cadiot, [*The Navier–Stokes equations are chaotic*](https://arxiv.org/abs/2612.09214).

In Theorem 1.3 of [1], we prove the existence of a periodic orbit with a transverse homoclinic connection for the two-dimensional Navier–Stokes equations. As a consequence, an iterate of the return map on a compact invariant set is conjugate to the full shift on two symbols. The four proof files compute the rigorous bounds used to establish the transverse connection.

## The two-dimensional Navier–Stokes equations

We consider a fluid on the torus $\mathbb T^2$ with viscosity $\nu=0.038$ and forcing $f=(\sin(4y),0)$. In terms of the mean-zero vorticity $\omega$, the equation reads

$$
\partial_t\omega+u\cdot\nabla\omega=\nu\Delta\omega-4\cos(4y),\qquad
u=(\partial_y,-\partial_x)(-\Delta)^{-1}\omega.
$$

In the symmetry class of Theorem 1.3, we look for a nonperiodic solution which approaches the same periodic orbit as $t\to-\infty$ and as $t\to+\infty$.

### The periodic orbit

The file `periodic_orbit.jld2` contains the approximate frequency and Fourier coefficients of the periodic orbit. Using the correction in `periodic_correction.jld2`, we enclose the frequency and bound the distance from the approximate orbit to a periodic solution (Proposition 2.12). [proof_periodic.jl](proof/proof_periodic.jl)

### The unstable Floquet direction

Starting from the exponent and periodic profile in `floquet_pair.jld2`, we prove the existence of an unstable Floquet pair along the periodic orbit (Proposition 2.15). The same script verifies that there is exactly one unstable direction in the symmetry class and that the neutral multiplier is simple (Proposition 2.16). [proof_floquet.jl](proof/proof_floquet.jl)

### The local unstable manifold

The periodic orbit and its unstable Floquet profile give the first two terms of the Taylor series for the unstable manifold. Using the approximate coefficients in `parameterization.jld2`, we enclose the coefficients through order 64 and bound the remaining series (Proposition 3.2). [proof_parameterization.jl](proof/proof_parameterization.jl)

### The homoclinic connection

We look for a trajectory which leaves the periodic orbit along its unstable manifold and returns to it with a phase shift. Using the approximate trajectory in `connection.jld2` and the adjoint profiles, we verify the bounds for the homoclinic orbit in Proposition 4.10. Corollary 4.11 gives the transversality of the connection. [proof_connection.jl](proof/proof_connection.jl)

## Utilisation and References

The `proof/` folder contains the four main scripts and their associated functions. We use [RadiiPolynomial.jl](https://github.com/OlivierHnt/RadiiPolynomial.jl) for sequences and linear operators, [IntervalArithmetic.jl](https://github.com/JuliaIntervals/IntervalArithmetic.jl) for interval bounds, [Arblib.jl](https://github.com/kalmarek/Arblib.jl) for computations in extended precision, and [JLD2.jl](https://github.com/JuliaIO/JLD2.jl) for the proof data. The package versions for Julia 1.12.3 are given in the [Manifest.toml](Manifest.toml).

### Proof data

Download the 18 compressed files into a folder named `data/` at the root of the repository. They contain the approximate solutions, the adjoint profiles and the parameters of the proofs. The download is 14.74 GB and the 13 extracted JLD2 files occupy 45.87 GB. [Download the proof data](https://github.com/matthieucadiot/ChaosNSE.jl/releases/tag/data-v1)

Alternatively, from the repository root, download the files with the GitHub CLI.

```sh
gh release download data-v1 --repo matthieucadiot/ChaosNSE.jl --pattern '*.zst*' --dir data
```

Extract the files with `zstd`. The trajectory and the adjoint profiles are each split into several parts.

```sh
zstd -d data/*.jld2.zst
cat data/connection.jld2.zst.part-* | zstd -d -o data/connection.jld2
cat data/connection_adjoints.jld2.zst.part-* | zstd -d -o data/connection_adjoints.jld2
```

### Running the proofs

From the repository root, install the Julia packages once, then run the four proofs in order.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. proof/run_all.jl
```

Each proof can also be run separately once the preceding bounds are available in `data/`. The last column gives the file written by each script.

| Proof | Command | Saved bounds |
| --- | --- | --- |
| Periodic orbit | `julia --project=. proof/proof_periodic.jl` | `bounds_periodic.jld2` |
| Unstable Floquet pair | `julia --project=. proof/proof_floquet.jl` | `bounds_floquet.jld2` |
| Local unstable manifold | `julia --project=. proof/proof_parameterization.jl` | `bounds_parameterization.jld2` |
| Homoclinic connection | `julia --project=. proof/proof_connection.jl` | `bounds_connection.jld2` |

### Parallel computation

The `parallel/` folder contains a threaded version of the first three proofs. For example, to run them with 10 Julia threads, use

```sh
julia --project=. --threads=10,0 parallel/run.jl parallel/results
```

The bounds are saved in `parallel/results/data/` and the computation time for each proof is recorded in `parallel/results/timings.tsv`. Repeating the command resumes the calculation with the sources saved in that directory. To use the time cover computed by the serial periodic-orbit proof, append `data/periodic_coercivity.jld2` to the command.

To use these bounds for the homoclinic connection, start `julia --project=.` at the repository root and run

```julia
include("proof/proof_connection.jl")
directory = "parallel/results/data"
periodic = load(joinpath(directory, "bounds_periodic.jld2"), "result")
floquet = load(joinpath(directory, "bounds_floquet.jld2"), "result")
chart = load(joinpath(directory, "bounds_parameterization.jld2"), "result")
proof_connection(periodic, floquet, chart)
```

The connection script saves its bounds in `data/bounds_connection.jld2`.

## License and Citation

This code is distributed under the [MIT license](LICENSE). To cite the article and the code, use the following BibTeX entries.

```bibtex
@misc{cadiot2026chaos,
  author        = {Matthieu Cadiot},
  title         = {The {Navier--Stokes} equations are chaotic},
  year          = {2026},
  eprint        = {2612.09214},
  archivePrefix = {arXiv},
  primaryClass  = {math.AP},
  url           = {https://arxiv.org/abs/2612.09214}
}

@software{ChaosNSE.jl,
  author = {Matthieu Cadiot},
  title  = {{ChaosNSE.jl}},
  url    = {https://github.com/matthieucadiot/ChaosNSE.jl},
  year   = {2026}
}
```

## Contact

[matthieu.cadiot@polytechnique.edu](mailto:matthieu.cadiot@polytechnique.edu)
