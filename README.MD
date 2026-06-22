# Unitree Z1 Dynamics and Control Project

This repository contains the implementation of a full rigid-body dynamics and control framework for the Unitree Z1 robotic manipulator using MuJoCo.

The project was developed as part of **ME 503** and includes analytical derivations and numerical validations of the robot kinematics, Jacobians, dynamics, and controllers.

## Project Structure

```text
helper_functions/
    forward_kinematics.py
    jacobian_solvers.py
    gravity_compensation.py
    mass_matrix.py
    coriolis_matrix.py
    quat_to_rot.py

tasks/
    task1.py
    task2.py
    task3.py
    task4.py
    task5.py
    task6.py
    task7.py

unitree_z1/
    MuJoCo model files and assets
```

## Implemented Tasks

### Task 1 — Forward Kinematics

* Derived the end-effector forward kinematics using homogeneous transformation matrices
* Validated against MuJoCo simulator

### Task 2 — Jacobian Derivation

* Derived translational and rotational Jacobians for arbitrary points on robot links
* Validated using finite perturbation analysis

### Task 3 — Gravity Compensation

* Implemented gravity torque computation using COM Jacobians
* Validated against MuJoCo bias forces

### Task 4 — Mass and Coriolis Matrices

* Derived generalized mass matrix using COM Jacobians
* Derived Coriolis matrix using Christoffel symbols
* Validated against MuJoCo dynamics

### Task 5 — Configuration Space Position Control

* Implemented computed torque controller
* Compared fast and smooth tuning strategies

### Task 6 — Cartesian Path Tracking

* Implemented task-space trajectory tracking

### Task 7 — Advanced End-Effector Motion Control

* Extended controller for dynamic path following

## Dependencies

Install requirements:

```bash
pip install -r requirements.txt
```

## Running Tasks

Run any task from the project root:

```bash
python -m tasks.task1
python -m tasks.task2
python -m tasks.task3
python -m tasks.task4
python -m tasks.task5
```

## Simulator

This project uses MuJoCo for simulation.

MuJoCo installation:

https://mujoco.org/
