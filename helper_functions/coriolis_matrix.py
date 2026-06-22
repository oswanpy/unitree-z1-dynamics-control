import numpy as np
import mujoco
from helper_functions.mass_matrix import compute_mass_matrix

def compute_coriolis_matrix(model, data, joint_positions, joint_velocities, eps=1e-6):
    """
    Computes C(q, qdot) using Christoffel symbols of the first kind.
    
    Christoffel symbol: Γ_ijk = 0.5 * (∂M_ij/∂q_k + ∂M_ik/∂q_j - ∂M_jk/∂q_i)
    Coriolis matrix:    C_ij  = Σ_k  Γ_ijk * qdot_k
    
    Mass matrix derivatives are computed via central finite difference on q.
    """
    n = len(joint_positions)

    # ── Wrapper so mass_matrix_func only needs q ──────────────────────────────
    def mass_matrix_func(q):
        return compute_mass_matrix(model, data, q)

    # ── Step 1: compute ∂M/∂q_k for each k via central finite difference ─────
    dM_dq = np.zeros((n, n, n))   # shape: (k, i, j)

    for k in range(n):
        dq          = np.zeros(n)
        dq[k]       = eps
        M_plus      = mass_matrix_func(joint_positions + dq)
        M_minus     = mass_matrix_func(joint_positions - dq)
        dM_dq[k]    = (M_plus - M_minus) / (2.0 * eps)

    # ── Step 2: assemble C using Christoffel symbols ──────────────────────────
    C = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            for k in range(n):
                # Christoffel symbol Γ_ijk
                c_ijk = 0.5 * (
                    dM_dq[k, i, j]   # ∂M_ij / ∂q_k
                  + dM_dq[j, i, k]   # ∂M_ik / ∂q_j
                  - dM_dq[i, j, k]   # ∂M_jk / ∂q_i
                )
                C[i, j] += c_ijk * joint_velocities[k]

    return C