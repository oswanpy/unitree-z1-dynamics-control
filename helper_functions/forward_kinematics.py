import numpy as np

def forward_kinematics(joint_angles):
    """
    Returns list of 4x4 transforms T_0i for each link (base to link i).
    Each transform = translation_to_joint_origin @ rotation_by_joint_angle
    Offsets taken directly from XML <body pos="..."> attributes.
    """
    q1, q2, q3, q4, q5, q6 = joint_angles

    def Rz(q):
        c, s = np.cos(q), np.sin(q)
        return np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]])

    def Ry(q):
        c, s = np.cos(q), np.sin(q)
        return np.array([[c,0,s,0],[0,1,0,0],[-s,0,c,0],[0,0,0,1]])

    def Rx(q):
        c, s = np.cos(q), np.sin(q)
        return np.array([[1,0,0,0],[0,c,-s,0],[0,s,c,0],[0,0,0,1]])

    def Trans(x, y, z):
        T = np.eye(4)
        T[0,3], T[1,3], T[2,3] = x, y, z
        return T

    # Translation to joint origin (in parent frame) THEN rotate by joint angle
    # link01: parent=link00, pos="0 0 0.0585", joint axis z
    T01 = Trans(0, 0, 0.0585) @ Rz(q1)

    # link02: parent=link01, pos="0 0 0.045", joint axis y
    T12 = Trans(0, 0, 0.045)  @ Ry(q2)

    # link03: parent=link02, pos="-0.35 0 0", joint axis y
    T23 = Trans(-0.35, 0, 0)  @ Ry(q3)

    # link04: parent=link03, pos="0.218 0 0.057", joint axis y
    T34 = Trans(0.218, 0, 0.057) @ Ry(q4)

    # link05: parent=link04, pos="0.07 0 0", joint axis z
    T45 = Trans(0.07, 0, 0)   @ Rz(q5)

    # link06: parent=link05, pos="0.0492 0 0", joint axis x
    T56 = Trans(0.0492, 0, 0) @ Rx(q6)
    T6E = Trans(0.051, 0, 0)

    T02 = T01 @ T12
    T03 = T02 @ T23
    T04 = T03 @ T34
    T05 = T04 @ T45
    T06 = T05 @ T56
    TEE = T06 @ T6E
    return [T01, T02, T03, T04, T05, T06, TEE]