# Code associated with “The Navier–Stokes equations are chaotic” by Matthieu Cadiot.
# Recompute the four certificates for Theorem 1.3 from the saved interval approximations.

include("proof_periodic.jl")
include("proof_floquet.jl")
include("proof_parameterization.jl")
include("proof_connection.jl")

############ Periodic orbit and Floquet pair ############

# Enclose γ(t) = Γ(Ωt) and its frequency. The same spatial coercivity estimate enters the Floquet inverse.
periodic = proof_periodic_orbit()

# Enclose (λ₋₁,V) and count the unstable directions in the symmetry space.
floquet = proof_floquet_pair(periodic)

############ Local unstable manifold and homoclinic orbit ############

# The first two Taylor profiles are Γ and V. Bound the remaining coefficients of the chart P.
chart = proof_parameterization(periodic, floquet)

# The connection leaves at P(θ₁,0) and converges to γ(t+θ₂). The inverse determines both parameters.
proof_connection(periodic, floquet, chart)
