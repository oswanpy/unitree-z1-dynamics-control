import numpy as np
from helper_functions.forward_kinematics import forward_kinematics
from helper_functions.quat_to_rot import quat_to_mat
from helper_functions.jacobian_solvers import get_jacobian
import mujoco

def compute_mass_matrix(model, data, joint_angles):
    """
    M(q) = sum_i [ m_i * Jv_i^T @ Jv_i  +  Jw_i^T @ I_i_world @ Jw_i ]
    """
    # Sync simulator to this configuration
    data.qpos[0:6] = joint_angles
    data.qvel[:]   = 0.0
    mujoco.mj_forward(model, data)

    nv      = model.nv
    M_total = np.zeros((6, 6))

    for i in range(6):
        b_id = model.body(f'link0{i+1}').id

        mass             = model.body_mass[b_id]
        local_com        = model.body_ipos[b_id].copy()
        inertia_diagonal = model.body_inertia[b_id].copy()
        I_local          = np.diag(inertia_diagonal)

        # COM position in world frame
        R_0B      = data.xmat[b_id].reshape(3, 3)
        com_world = data.xpos[b_id] + R_0B @ local_com

        J = get_jacobian(i+1, local_com, joint_angles)
        Jv = J[:3,:]
        Jw = J[3:,:]

        # Rotate inertia tensor to world frame
        q_BI    = model.body_iquat[b_id]
        R_BI    = quat_to_mat(q_BI)
        R_0I    = R_0B @ R_BI
        I_world = R_0I @ I_local @ R_0I.T

        M_link   = mass * (Jv.T @ Jv) + (Jw.T @ I_world @ Jw)
        M_total += M_link

    return M_total