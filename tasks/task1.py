import numpy as np
import mujoco
import matplotlib.pyplot as plt

from helper_functions.forward_kinematics import forward_kinematics

model = mujoco.MjModel.from_xml_path(
    "C:\\Users\\bozda\\Desktop\\503_project\\unitree_z1\\scene_pos.xml"
)

data = mujoco.MjData(model)

site_id = model.site("attachment_site").id

joint_limits = np.array([
    [-2.61799,  2.61799],
    [ 0.0,      2.96706],
    [-2.87979,  0.0],
    [-1.51844,  1.51844],
    [-1.34390,  1.34390],
    [-2.79253,  2.79253]
])

def random_joint_configuration():
    q = np.zeros(6)

    for i in range(6):
        q[i] = np.random.uniform(
            joint_limits[i,0],
            joint_limits[i,1]
        )

    return q

num_samples = 500

errors = []

for k in range(num_samples):

    q = random_joint_configuration()

    T06 = forward_kinematics(q)[-1]

    p_fk = T06[:3, 3]

    data.qpos[:6] = q
    data.qvel[:6] = 0

    mujoco.mj_forward(model, data)

    p_mj = data.site_xpos[site_id].copy()

    error = np.linalg.norm(p_fk - p_mj)

    errors.append(error)


errors = np.array(errors)

print("Mean Error:", np.mean(errors))
print("Max Error :", np.max(errors))
print("Std Error :", np.std(errors))
mean_err = np.mean(errors)
max_err  = np.max(errors)
std_err  = np.std(errors)
plt.figure(figsize=(10,5))
plt.plot(errors,
         label=f"Mean={mean_err:.4e}\nMax={max_err:.4e}\nStd={std_err:.4e}")
plt.xlabel("Sample")
plt.ylabel("Position Error (m)")
plt.title("Forward Kinematics Validation")
plt.grid(True)
plt.legend()
plt.show()
plt.show()