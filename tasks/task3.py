import mujoco
import mujoco.viewer
import numpy as np
from helper_functions.gravity_compensation import compute_gravity_compensation
import time

model = mujoco.MjModel.from_xml_path("unitree_z1/scene_torque.xml")
data  = mujoco.MjData(model)

q0 = np.array([0.0,0.8,-0.3,-0.5,0.0,0.0])
data.qpos[:6] = q0
data.qvel[:6] = 0.0
mujoco.mj_forward(model, data)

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

configs = []

for _ in range(20):
    q = np.array([np.random.uniform(-2.5, 2.5),
        np.random.uniform(0.1, 2.8),
        np.random.uniform(-2.8, -0.1),
        np.random.uniform(-1.5, 1.5),
        np.random.uniform(-1.3, 1.3),
        np.random.uniform(-2.7, 2.7)])
    configs.append(q)

with mujoco.viewer.launch_passive(model, data) as viewer:

    for idx, q_target in enumerate(configs):

        print(f"Configuration {idx+1}/20")

        data.qpos[:6] = q_target
        data.qvel[:6] = 0

        mujoco.mj_forward(model, data)

        start_time = time.time()

        while viewer.is_running():
            
            q = data.qpos[:6].copy()

            tau_gc = compute_gravity_compensation(model,q)

            data.ctrl[:] = tau_gc

            mujoco.mj_step(model, data)

            viewer.sync()

            if time.time() - start_time > 3.0:
                break
