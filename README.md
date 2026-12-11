# A computer-assisted proof of a transverse homoclinic orbit in the Navier–Stokes equations

Table of contents

- [Introduction](#introduction)
- [The two-dimensional Navier–Stokes equations](#the-two-dimensional-navierstokes-equations)
  - [The periodic orbit](#the-periodic-orbit)
  - [The unstable Floquet direction](#the-unstable-floquet-direction)
  - [The local unstable manifold](#the-local-unstable-manifold)
  - [The homoclinic connection](#the-homoclinic-connection)
- [Utilisation and References](#utilisation-and-references)
  - [Running one proof](#running-one-proof)
  - [Parallel computation](#parallel-computation)
  - [Julia packages](#julia-packages)
- [License and Citation](#license-and-citation)
- [Contact](#contact)

## Introduction

This Julia code accompanies the manuscript

**[1]** M. Cadiot, [*The Navier–Stokes equations are chaotic*](https://arxiv.org/abs/2612.09214).

In Theorem 1.3 of [1], we prove that the two-dimensional Navier–Stokes equations possess a periodic orbit with a transverse homoclinic connection. The files below compute the bounds needed for this theorem. Section 6 then shows that, on a compact invariant set, an iterate of the return map is conjugate to the full two-sided shift on two symbols.

We use RadiiPolynomial.jl for the Fourier and Chebyshev sequences and IntervalArithmetic.jl for the interval bounds. The approximate solutions and adjoint profiles are supplied as JLD2 files.

## The two-dimensional Navier–Stokes equations

We consider the equations on the torus $\mathbb T^2$ with forcing $f=(\sin(4y),0)$ and viscosity $\nu=0.038$. In terms of the mean-zero vorticity $\omega$, the equation reads

$$
\partial_t\omega+u\cdot\nabla\omega=\nu\Delta\omega-4\cos(4y),\qquad
u=(\partial_y,-\partial_x)(-\Delta)^{-1}\omega.
$$

We look for a periodic solution in the invariant symmetry space of Theorem 1.3. To construct the homoclinic orbit, we need its unstable Floquet direction and a local parameterization of its unstable manifold.

### The periodic orbit

The file `periodic_orbit.jld2` contains the approximate frequency and the Fourier coefficients of the orbit. In Proposition 2.12 we bound the distance from this approximation to a periodic solution. We verify spatial coercivity, bound the inverse and apply the correction stored in `periodic_correction.jld2`.

We recompute the corrected residual for $|k|_\infty\leq 32$ and $|n|\leq 128$ to preserve cancellation. In each direction of the inverse Fourier transform, we retain the midpoints and use Parseval’s identity to bound the discarded radii. This gives one error in $L^2 H^{-1}$ for the projection. The code displays the radius after correction and the uniform error on the orbit. [proof_periodic.jl](proof/proof_periodic.jl)

### The unstable Floquet direction

Once the orbit is validated, we use the exponent and the periodic profile in `floquet_pair.jld2` to prove the existence of an unstable Floquet pair (Proposition 2.15). To show that there is exactly one unstable direction in the chosen symmetry space and that the neutral multiplier is simple, we also verify the index count of Proposition 2.16 in [proof_floquet.jl](proof/proof_floquet.jl).

### The local unstable manifold

The periodic orbit and its unstable Floquet profile give the terms of orders zero and one in the unstable chart. Starting from the approximate profiles in `parameterization.jld2`, we use the homological equations to enclose the successive Taylor coefficients through order 64. The bound on the remaining series at scale $\mu=1/20000$ (Proposition 3.2) and the error for the full parameterization are computed in [proof_parameterization.jl](proof/proof_parameterization.jl).

### The homoclinic connection

We look for a trajectory starting on the unstable manifold chart and converging in forward time to the same orbit with a phase shift. From the candidate in `connection.jld2` and the approximate adjoints, we bound the norm of the inverse by $K_F$ and the norm of the Newton correction by $Y$. If $C_F$ bounds the second derivative of the connection map on the ball under consideration, we take $Z_2=K_F C_F$. At $r=6.851\times10^{-14}$ the code checks

$$
Y+\tfrac12 Z_2r^2-r<0,\qquad Z_2r<1.
$$

Together with the bounds on the departure coordinate, these inequalities give the homoclinic orbit of Proposition 4.10. Corollary 4.11 gives its transversality. If the proof succeeds, the code displays $K_F$, $Y$, the value of the radii polynomial and the contraction constant. [proof_connection.jl](proof/proof_connection.jl)

## Utilisation and References

The 13 JLD2 files contain the approximate solutions, the adjoint profiles and the proof parameters. Download the 18 compressed files (14.74 GB in total) into a folder named `data/` at the root of the repository. [Proof data, release data-v1](https://github.com/matthieucadiot/ChaosNSE.jl/releases/tag/data-v1)

With the GitHub CLI, the same files can be downloaded from the repository root with

```sh
gh release download data-v1 --repo matthieucadiot/ChaosNSE.jl --pattern '*.zst*' --dir data
```

From the repository root, use `zstd` to extract the 11 individual files and join the parts of the two larger files. The extracted data occupy 45.87 GB.

```sh
zstd -d data/*.jld2.zst
cat data/connection.jld2.zst.part-* | zstd -d -o data/connection.jld2
cat data/connection_adjoints.jld2.zst.part-* | zstd -d -o data/connection_adjoints.jld2
```

The [Manifest.toml](Manifest.toml) records the package versions for Julia 1.12.3. From the repository root, install the dependencies once with

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

### Running one proof

From the same directory, run the command for the proof you want. Each command reads the approximate data and any required bounds from `data/` and saves its result there.

| Proof | Command | Required bounds | Saved bounds |
| --- | --- | --- | --- |
| Periodic orbit | `julia --project=. proof/proof_periodic.jl` | None | `bounds_periodic.jld2` |
| Unstable Floquet pair | `julia --project=. proof/proof_floquet.jl` | Periodic orbit | `bounds_floquet.jld2` |
| Unstable manifold parameterization | `julia --project=. proof/proof_parameterization.jl` | Periodic orbit and Floquet pair | `bounds_parameterization.jld2` |
| Homoclinic connection | `julia --project=. proof/proof_connection.jl` | Periodic orbit, Floquet pair and parameterization | `bounds_connection.jld2` |

To run all four proofs in this order, use

```sh
julia --project=. proof/run_all.jl
```

The first three certificates record the SHA-256 digests of the orbit, Floquet and chart files used as centers. If a center changes, rerun its stage and the subsequent stages. All four proofs use the unstable exponent stored in `floquet_pair.jld2`, so changing this exponent requires starting again with the periodic orbit.

### Parallel computation

The `proof/` folder contains the four proofs. The `parallel/` folder provides a threaded version of the first three. It runs the periodic orbit, Floquet pair and parameterization in order and distributes independent calculations within each stage according to the available memory. From the repository root, run

```sh
julia --project=. --threads=10,0 parallel/run.jl parallel/results
```

The [parallel driver](parallel/run.jl) writes the three certificates in `parallel/results/data/` and the wall time of each proof in `parallel/results/timings.tsv`. Repeat the command with the same directory to resume with its saved sources. Choose a new results directory after updating the code. A fresh run recomputes the periodic Schur–Rump cover. To reuse the cover saved by the serial periodic proof, append `data/periodic_coercivity.jld2` to the command. The driver checks the reference orbit, observations, target and full time interval before using it.

To run the connection from these three certificates, start `julia --project=.` at the repository root and enter

```julia
include("proof/proof_connection.jl")
directory = "parallel/results/data"
periodic = load(joinpath(directory, "bounds_periodic.jld2"), "result")
floquet = load(joinpath(directory, "bounds_floquet.jld2"), "result")
chart = load(joinpath(directory, "bounds_parameterization.jld2"), "result")
proof_connection(periodic, floquet, chart)
```

This reads the connection data from `data/` and saves `bounds_connection.jld2` there. In the run preceding the sharper periodic projection, the periodic orbit took 44 min 58 s with 10 threads, the Floquet pair 51 min 7 s and the parameterization 1 h 20 min 13 s. We timed each stage after preparing its run directory. For the periodic orbit we supplied a previously computed cover of 1,610 cells. Its verification is included in the 44 min 58 s.

The periodic orbit, Floquet pair and parameterization were verified in that run. We then recomputed the corrected periodic projection from the released data with 8 threads (2 min 31 s). With the verified inverse and the bound on the complementary modes, the corrected radius is at most $5.582\times10^{-26}$ and the uniform orbit error is at most $1.785\times10^{-26}$. The end-to-end verification and timing of the connection with these scripts are still pending.

### Julia packages

The computations use the following packages.

- [RadiiPolynomial.jl](https://github.com/OlivierHnt/RadiiPolynomial.jl) represents the Fourier, Chebyshev and Taylor sequences and applies differentiation, evaluation and linear operators to them.
- [IntervalArithmetic.jl](https://github.com/JuliaIntervals/IntervalArithmetic.jl) encloses the proof bounds.
- [Arblib.jl](https://github.com/kalmarek/Arblib.jl) computes the 128-bit Fourier transforms used in the residuals and the Bessel coefficients for restricting a Fourier series to a Chebyshev time interval.
- [JLD2.jl](https://github.com/JuliaIO/JLD2.jl) reads the proof data and saves the bounds from each stage.

Two numerical routines are implemented in [list_functions_matrices.jl](proof/list_functions_matrices.jl). `floating_product` computes a Float64 matrix product with an a priori bound on the rounding error and propagates the input errors in the Frobenius norm. `positive_definite` uses Rump’s test on the finite symmetric matrix in the coercivity estimates.

## License and Citation

This code is distributed under the [MIT license](LICENSE). If you use these computations, please cite the paper and the code.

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

@misc{proof_cadiot,
  author = {Matthieu Cadiot},
  title  = {{ChaosNSE.jl}},
  url    = {https://github.com/matthieucadiot/ChaosNSE.jl},
  year   = {2026}
}
```

## Contact

You can reach me at [matthieu.cadiot@polytechnique.edu](mailto:matthieu.cadiot@polytechnique.edu).
