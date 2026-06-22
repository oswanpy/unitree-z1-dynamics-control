import numpy as np
from helper_functions.forward_kinematics import forward_kinematics

def get_jacobian(link_index, local_pos, joint_angles):
    """
    Returns full 6x6 Jacobian [Jv (3x6); Jw (3x6)] for a point on link_index.
    
    For revolute joint j affecting link i (j < i):
        Jv[:,j] = z_j x (p_point - p_j)   (linear)
        Jw[:,j] = z_j                       (angular)
    where z_j is joint j's axis in world frame,
          p_j   is joint j's origin in world frame,
          p_point is the target point in world frame.
    """
    transforms = forward_kinematics(joint_angles)

    Jv = np.zeros((3, 6))
    Jw = np.zeros((3, 6))

    # Joint rotation axes in their LOCAL parent frame (from XML axis="...")
    axes_local = [
        np.array([0, 0, 1]),    # joint1 — z
        np.array([0, 1, 0]),    # joint2 — y
        np.array([0, 1, 0]),    # joint3 — y
        np.array([0, 1, 0]),    # joint4 — y
        np.array([0, 0, 1]),    # joint5 — z
        np.array([1, 0, 0]),    # joint6 — x
    ]

    # Target point position in world frame
    if link_index == 0:
        T_link = np.eye(4)
    else:
        T_link = transforms[link_index - 1]
    p_point = (T_link @ np.append(local_pos, 1))[:3]

    for j in range(6):
        if j >= link_index:
            # Joint j does not affect link_index — column stays zero
            continue

        # Transform of the frame BEFORE joint j rotates
        # Joint j is defined in transforms[j] = T_0(j+1)
        # The frame before joint j is transforms[j-1] = T_0j
        # For joint 0 (joint1), the frame before it is the base frame
        if j == 0:
            R_before = np.eye(3)
            p_before = np.zeros(3)
        else:
            T_before  = transforms[j - 1]
            R_before  = T_before[:3, :3]
            p_before  = T_before[:3, 3]

        # Joint axis expressed in world/base frame
        z_j = R_before @ axes_local[j]

        # Joint origin in world frame = translation part of T_before
        # BUT the joint origin is at the child body origin, not parent
        # For joint j+1, its origin is at transforms[j][:3,3]
        p_j = transforms[j][:3, 3]

        # Linear Jacobian column
        Jv[:, j] = np.cross(z_j, p_point - p_j)
        # Angular Jacobian column
        Jw[:, j] = z_j

    return np.vstack([Jv, Jw])