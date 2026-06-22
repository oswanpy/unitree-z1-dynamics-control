import mujoco
import mujoco.viewer
import numpy as np
import matplotlib.pyplot as plt
import time
from helper_functions.mass_matrix import compute_mass_matrix
from helper_functions.coriolis_matrix import compute_coriolis_matrix
from helper_functions.gravity_compensation import compute_gravity_compensation

model = mujoco.MjModel.from_xml_path("unitree_z1/scene_torque.xml")
data = mujoco.MjData(model)

CASES = [0,1,2]
MODES = ["FAST", "SMOOTH"]

Kp_fast = np.diag([6000, 6000, 6000, 6000, 15000, 30000])
Kd_fast = np.diag([100,100,100,50,20,20])

# Gains for min mean error  less P gain more D gain
Kp_smooth = np.diag([1500,1500,1500,3000,7000,30000])
Kd_smooth = np.diag([500,500,500,250,250,250])

cases = [(np.array([0.2,1.0,-0.5,0.3,0.2,-0.2]), np.array([-0.8,1.8,-1.2,0.7,-0.5,0.4])),
    (np.array([-0.5,1.5,-1.0,0.2,-0.4,0.5]), np.array([0.8,0.8,-0.3,-0.7,0.6,-0.5])),
    (np.array([1.0,2.0,-1.5,0.5,0.5,-1.0]),np.array([-1.0,1.0,-0.5,-0.5,-0.5,1.0]))]

i,j = 0,0

for i in range(len(CASES)):
    CASE_ID = i
    for j in range(len(MODES)):
        MODE = MODES[j]
        q0, q_des = cases[CASE_ID]
        if MODE == "FAST":
            Kp = Kp_fast
            Kd = Kd_fast
        else:
            Kp = Kp_smooth
            Kd = Kd_smooth

        data.qpos[:6] = q0
        data.qvel[:6] = 0.0

        mujoco.mj_forward(model,data)

        error_history = []
        time_history  = []

        dt = model.opt.timestep

        sim_time  = 10.0
        max_steps = int(sim_time / dt)

        step = 0
        # Initial Coriolis for time efficiency
        C = np.zeros((6,6))

        print("\n================================")
        print(f"CASE {CASE_ID+1}")
        print(f"MODE =",MODES[j])
        print("================================")

        print("q0:")
        print(np.round(q0,3))

        print("\nq_des:")
        print(np.round(q_des,3))

        with mujoco.viewer.launch_passive(model,data) as viewer:

            while viewer.is_running() and step < max_steps:

                q = data.qpos[:6].copy()
                qdot = data.qvel[:6].copy()

                e = q_des - q
                edot = -qdot

                M = compute_mass_matrix(model,data,q)

                if step % 10 == 0:
                    C = compute_coriolis_matrix(model,data,q,qdot)

                G = compute_gravity_compensation(model,q)

                tau = (M @ (Kp @ e + Kd @ edot) + C @ qdot + G)

                data.ctrl[:] = tau

                error_norm = np.linalg.norm(e)
                error_history.append(error_norm)
                time_history.append(step * dt)

                if step % 100 == 0:
                    print("\n================================")
                    print(f"Time : "f"{step*dt:.2f} sec")
                    print("Error:")
                    print(np.round(e,3))
                    print(f"Norm Error : "f"{error_norm:.6f}")

                mujoco.mj_step(model,data)

                viewer.sync()

                step += 1

        mean_error  = np.mean(error_history)
        max_error   = np.max(error_history)
        final_error = error_history[-1]


        print(f"Mean Error  : "f"{mean_error:.6f}")

        print(f"Max Error   : "f"{max_error:.6f}")

        print(f"Final Error : "f"{final_error:.6f}")

        plt.figure(figsize=(8,5))

        plt.plot(
            time_history,
            error_history,
            linewidth=2,
            label=
            (
                f"Mean={mean_error:.3f}\n"
                f"Max={max_error:.3f}\n"
                f"Final={final_error:.3f}"
            )
        )

        plt.xlabel("Time (s)")
        plt.ylabel(r"$||q_d-q||$")
        plt.title(f"Case {CASE_ID+1} - {MODES[j]}")
        plt.grid(True)
        plt.legend()
        plt.savefig(f"case_{CASE_ID+1}_{MODES[j]}.png", dpi=300, bbox_inches="tight")
        plt.show()
