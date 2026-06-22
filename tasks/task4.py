import mujoco
import numpy as np
from helper_functions.mass_matrix import compute_mass_matrix
from helper_functions.coriolis_matrix import compute_coriolis_matrix


model = mujoco.MjModel.from_xml_path("unitree_z1/scene_torque.xml")
data  = mujoco.MjData(model)

limits = model.jnt_range[:6]

def random_configuration():

    q = np.zeros(6)

    for i in range(6):
        q[i] = np.random.uniform(limits[i,0],limits[i,1])

    return q

def random_velocity():
    return np.random.uniform(-1.0,1.0,6)

mass_errors = []
coriolis_errors = []

for sample in range(100):

    q    = random_configuration()
    qdot = random_velocity()

    M_my = compute_mass_matrix(model,data,q)

    data.qpos[:6] = q
    data.qvel[:6] = 0

    mujoco.mj_forward(model,data)

    M_mj = np.zeros((model.nv, model.nv))

    mujoco.mj_fullM(model,M_mj,data.qM)

    M_mj = M_mj[:6,:6]

    mass_error = np.linalg.norm(M_my - M_mj)

    mass_errors.append(mass_error)

    C_my = compute_coriolis_matrix(model,data,q,qdot)

    coriolis_my = C_my @ qdot

    # MuJoCo bias = Coriolis + Gravity

    data.qpos[:6] = q
    data.qvel[:6] = qdot

    mujoco.mj_forward(model,data)

    bias = data.qfrc_bias[:6].copy()

    # gravity only

    data.qvel[:6] = 0

    mujoco.mj_forward(model,data)

    gravity = data.qfrc_bias[:6].copy()

    coriolis_mj = bias - gravity

    coriolis_error = np.linalg.norm(coriolis_my - coriolis_mj)
    coriolis_errors.append(coriolis_error)

print("\n================================")
print(" MASS MATRIX VALIDATION")
print("================================")
print("Mean Error:",np.mean(mass_errors))
print("Max Error :",np.max(mass_errors))
print("Std Error :",np.std(mass_errors))


print("\n================================")
print(" CORIOLIS VALIDATION")
print("================================")
print("Mean Error:",np.mean(coriolis_errors))
print("Max Error :",np.max(coriolis_errors))
print("Std Error :",np.std(coriolis_errors))

q_example = random_configuration()
qdot_example = random_velocity()

M_example = compute_mass_matrix(model,data,q_example)

C_example = compute_coriolis_matrix(model,data,q_example,qdot_example)

np.set_printoptions(precision=3,suppress=True)

print("\n================================")
print(" EXAMPLE MASS MATRIX")
print("================================")
print(M_example)

print("\n================================")
print(" EXAMPLE CORIOLIS MATRIX")
print("================================")
print(C_example)
