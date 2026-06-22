import numpy as np
from helper_functions.jacobian_solvers import get_jacobian

def compute_gravity_compensation(model, joint_angles):
    """
    Computes gravity compensation torque analytically.
    tau_g = -sum_i ( Jv_i^T @ [0, 0, -m_i*g] )
    The negative sign is because we want to CANCEL gravity.
    """
    g = 9.81
    tau_g = np.zeros(6)

    body_ids   = [model.body(f'link0{i}').id for i in range(1, 7)]
    link_masses = [model.body_mass[b_id] for b_id in body_ids]
    local_coms  = [model.body_ipos[b_id].copy() for b_id in body_ids]

    for i in range(6):
        J_full = get_jacobian(i + 1, local_coms[i], joint_angles)
        Jv     = J_full[0:3, :]              # 3x6 linear Jacobian

        # Gravitational force on this link (downward)
        f_g    = np.array([0.0, 0.0, -link_masses[i] * g])

        # Torque gravity exerts on the joints via this link
        tau_g += Jv.T @ f_g

    # Return the NEGATED torque to cancel gravity
    return -tau_g