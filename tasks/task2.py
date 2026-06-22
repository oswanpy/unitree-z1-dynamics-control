import mujoco
import mujoco.viewer
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from helper_functions.jacobian_solvers import get_jacobian

model = mujoco.MjModel.from_xml_path("unitree_z1/scene_torque.xml")
data = mujoco.MjData(model)

body_ids = [model.body("link01").id,
    model.body("link02").id,
    model.body("link03").id,
    model.body("link04").id,
    model.body("link05").id,
    model.body("link06").id,]

masses = []
coms   = []

for bid in body_ids:
    masses.append(model.body_mass[bid])
    coms.append(model.body_ipos[bid].copy())

limits = model.jnt_range[:6]

def random_configuration():

    q = np.zeros(6)

    for i in range(6):
        q[i] = np.random.uniform(limits[i,0],limits[i,1])

    return q

eps = 1e-6

error_table = np.zeros((20,6))

for trial in range(20):

    q = random_configuration()

    joint_idx = np.random.randint(0,6)

    dq = np.zeros(6)
    dq[joint_idx] = eps

    data.qpos[:6] = q
    mujoco.mj_forward(model,data)

    pos_before = []

    for bid in body_ids:
        pos_before.append(
            data.xipos[bid].copy()
        )

    data.qpos[:6] = q + dq
    mujoco.mj_forward(model,data)

    pos_after = []

    for bid in body_ids:
        pos_after.append(
            data.xipos[bid].copy()
        )

    for link_idx in range(1,7):

        J = get_jacobian(link_index=link_idx,local_pos=coms[link_idx-1],joint_angles=q)
        Jv = J[:3,:]
        delta_est = (Jv[:,joint_idx] * eps)
        delta_true = (pos_after[link_idx-1] - pos_before[link_idx-1])
        error = np.linalg.norm(delta_true - delta_est)
        error_table[trial,link_idx-1] = error

df = pd.DataFrame(error_table,columns=["Link1","Link2","Link3","Link4","Link5","Link6"])

plt.figure(figsize=(8,5))

plt.boxplot(error_table)

plt.xlabel("Link")
plt.ylabel("Jacobian Error (m)")
plt.title("COM Jacobian Validation")

plt.grid(True)

plt.show()

