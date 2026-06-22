import mujoco
import mujoco.viewer
import numpy as np
import matplotlib.pyplot as plt

from jacobian_solvers import get_jacobian
from gravity_compensation import compute_gravity_compensation
from forward_kinematics import forward_kinematics

model = mujoco.MjModel.from_xml_path("unitree_z1/scene_torque.xml")
data = mujoco.MjData(model)

q0 = np.array([-1.5,2.5,-2.0,1.0,-1.0,1.0])

data.qpos[:6] = q0
data.qvel[:6] = 0.0

mujoco.mj_forward(model,data)

# Target position in cartesian coordinates
x_des = np.array([0.45,0.25,0.35])

K = np.diag([800,800,800])
B = np.diag([80,80,80])

def get_ee_position(q):
    TEE = forward_kinematics(q)[6]
    return TEE[:3,3]

time_history = []
error_history = []

ee_x = []
ee_y = []
ee_z = []

SIM_TIME = 3.0
step = 0

with mujoco.viewer.launch_passive(model,data) as viewer:
    while viewer.is_running():
        q = data.qpos[:6].copy()
        qdot = data.qvel[:6].copy()

        x = get_ee_position(q)

        J = get_jacobian(6,np.array([0.051,0.0,0.0]),q)
        Jv = J[:3,:]

        xdot = Jv @ qdot

        e = x_des - x
        edot = -xdot

        Fd = B @ edot + K @ e
        G = compute_gravity_compensation(model,q)
        tau = Jv.T @ Fd + G

        data.ctrl[:] = tau

        position_error = np.linalg.norm(e)
        time_history.append(data.time)
        error_history.append(position_error)

        ee_x.append(x[0])
        ee_y.append(x[1])
        ee_z.append(x[2])


        if step % 100 == 0:
            print("\n================================")
            print(f"Time = {data.time:.2f} sec")
            print(f"Current Position = {np.round(x,3)}")
            print(f"Target Position = {np.round(x_des,3)}")
            print(f"Position Error = {position_error:.6f} m")


        mujoco.mj_step(model,data)
        viewer.sync()

        step += 1

        if data.time >= SIM_TIME:
            break

print("\n================================")
print(f"Mean Position Error : {np.mean(error_history):.6f}")
print(f"Max Position Error : {np.max(error_history):.6f}")
print(f"Final Position Error : {error_history[-1]:.6f}")
print("================================")


fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot(111,projection="3d")
ax.plot(ee_x,ee_y,ee_z,linewidth=2,label="End Effector Path")
ax.scatter(x_des[0],x_des[1],x_des[2],s=100,label="Target")
ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_zlabel("Z (m)")
ax.legend()
plt.title("Task 7 - Impedance Control")
plt.show()


plt.figure(figsize=(10,5))
plt.plot(time_history,error_history,linewidth=2)
plt.xlabel("Time (s)")
plt.ylabel("Position Error (m)")
plt.title("Task 7 - End Effector Position Error")
plt.grid(True)
plt.show()