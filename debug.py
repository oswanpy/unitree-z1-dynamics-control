import mujoco
import mujoco.viewer
import numpy as np
import matplotlib.pyplot as plt

from mass_matrix import compute_mass_matrix
from gravity_compensation import compute_gravity_compensation
from forward_kinematics import forward_kinematics


# =====================================================
# MODEL
# =====================================================

model = mujoco.MjModel.from_xml_path(
    "unitree_z1/scene_torque.xml"
)

data = mujoco.MjData(model)


# =====================================================
# TRAJECTORY
# q_i = A_i sin(w_i t)
# =====================================================

A = np.array([
    0.8,
    0.5,
    0.6,
    0.0,
    0.0,
    0.0
])

W = np.array([
    0.30,
    0.25,
    0.35,
    0.0,
    0.0,
    0.0
])

OFFSET = np.array([
    0.0,
    0.8,
   -0.8,
    0.0,
    0.0,
    0.0
])


def trajectory(t):

    qd = OFFSET + A*np.sin(W*t)

    qd_dot = A*W*np.cos(W*t)

    qd_ddot = -A*(W**2)*np.sin(W*t)

    return qd, qd_dot, qd_ddot


# =====================================================
# CONTROLLER GAINS
# =====================================================

wn = np.array([
    100,
    100,
    100,
    80,
    80,
    80
])

zeta = np.ones(6)

Kp = np.diag(
    wn**2
)

Kd = np.diag(
    2*zeta*wn
)


# =====================================================
# FK HELPER
# =====================================================

def get_ee_position(q):

    transforms = forward_kinematics(q)

    T06 = transforms[5]

    ee_local = np.array([
        0.051,
        0.0,
        0.0,
        1.0
    ])

    ee_world = T06 @ ee_local

    return ee_world[:3]


# =====================================================
# INITIAL CONFIGURATION
# =====================================================

q0, _, _ = trajectory(0.0)

data.qpos[:6] = q0
data.qvel[:6] = 0.0

mujoco.mj_forward(model,data)


# =====================================================
# INITIAL DYNAMICS
# =====================================================

M = compute_mass_matrix(
    model,
    data,
    q0
)

G = compute_gravity_compensation(
    model,
    q0
)


# =====================================================
# LOGGING
# =====================================================

time_history = []

position_error_history = []

ee_actual_history = []

ee_target_history = []


SIM_TIME = 60.0

step = 0


# =====================================================
# SIMULATION
# =====================================================

with mujoco.viewer.launch_passive(model,data) as viewer:

    while viewer.is_running():

        q = data.qpos[:6].copy()

        qdot = data.qvel[:6].copy()

        qd, qd_dot, qd_ddot = trajectory(
            data.time
        )

        e = qd - q

        edot = qd_dot - qdot

        if step % 100 == 0:

            M = compute_mass_matrix(
                model,
                data,
                q
            )

            G = compute_gravity_compensation(
                model,
                q
            )

        a_des = (
            qd_ddot
            + Kp @ e
            + Kd @ edot
        )

        tau = (
            M @ a_des
            + G
        )

        data.ctrl[:] = tau

        mujoco.mj_step(model,data)

        viewer.sync()

        if step % 50 == 0:

            ee_actual = get_ee_position(q)

            ee_target = get_ee_position(qd)

            position_error = np.linalg.norm(
                ee_target - ee_actual
            )

            time_history.append(
                data.time
            )

            position_error_history.append(
                position_error
            )

            ee_actual_history.append(
                ee_actual
            )

            ee_target_history.append(
                ee_target
            )

        if step % 500 == 0:

            print(
                f"Time = {data.time:.2f} sec"
            )

            print(
                f"Position Error = "
                f"{position_error_history[-1]:.6f} m"
                if len(position_error_history) > 0
                else ""
            )

        if data.time >= SIM_TIME:
            break

        step += 1


# =====================================================
# ARRAYS
# =====================================================

ee_actual_history = np.array(
    ee_actual_history
)

ee_target_history = np.array(
    ee_target_history
)

time_history = np.array(
    time_history
)

position_error_history = np.array(
    position_error_history
)


# =====================================================
# PLOT 1
# TARGET VS ACTUAL PATH
# =====================================================

fig = plt.figure(figsize=(10,8))

ax = fig.add_subplot(
    111,
    projection='3d'
)

ax.plot(
    ee_target_history[:,0],
    ee_target_history[:,1],
    ee_target_history[:,2],
    label="Target Path",
    linewidth=2
)

ax.plot(
    ee_actual_history[:,0],
    ee_actual_history[:,1],
    ee_actual_history[:,2],
    label="Actual Path",
    linewidth=2
)

ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_zlabel("Z (m)")

ax.legend()

plt.title(
    "Task 6 - End Effector Path Tracking"
)

plt.show()


# =====================================================
# PLOT 2
# POSITION ERROR VS TIME
# =====================================================

plt.figure(figsize=(10,5))

plt.plot(
    time_history,
    position_error_history,
    linewidth=2
)

plt.xlabel("Time (s)")
plt.ylabel("Position Error (m)")

plt.title(
    "Task 6 - End Effector Position Error"
)

plt.grid(True)

plt.show()


# =====================================================
# METRICS
# =====================================================

print("\n================================")

print(
    f"Mean Position Error : "
    f"{np.mean(position_error_history):.6f}"
)

print(
    f"Max Position Error : "
    f"{np.max(position_error_history):.6f}"
)

print(
    f"Final Position Error : "
    f"{position_error_history[-1]:.6f}"
)

print("================================")