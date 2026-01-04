# Physics Engine - Theory & Implementation

This document provides a comprehensive overview of the physics theory and mathematical formulas used in this engine. It is designed to help developers understand the underlying mechanics of proper physics simulation.

## Table of Contents
1. [Core Concepts](#core-concepts)
2. [Vector Mathematics](#vector-mathematics)
3. [Particles & Kinematics](#particles--kinematics)
4. [Force Generators](#force-generators)
5. [Numerical Integration](#numerical-integration)
6. [3D Rotations (Quaternions)](#3d-rotations-quaternions)
7. [Simulation Loop](#simulation-loop)

---

## Core Concepts

The engine is built on **Newtonian Physics**, where the motion of objects is determined by forces acting upon them.

### Newton's Second Law
The fundamental equation driving the simulation is:

$$ \vec{F} = m \vec{a} $$

Where:
- $\vec{F}$ is the net force vector acting on an object
- $m$ is the mass of the object
- $\vec{a}$ is the resulting acceleration vector

In our engine, we accumulate all forces acting on a particle each frame to find the net force $\vec{F}_{net}$. We then calculate acceleration as:

$$ \vec{a} = \frac{\vec{F}_{net}}{m} = \vec{F}_{net} \times \frac{1}{m} $$

For optimization, we store `inverse_mass` ($1/m$) instead of mass. This allows us to use multiplication instead of division and handle static objects (infinite mass) by setting `inverse_mass = 0`.

---

## Vector Mathematics

The engine uses `Vector2D` and `Vector3D` classes to represent position, velocity, acceleration, and forces.

### Key Operations
- **Magnitude (Length)**: $||\vec{v}|| = \sqrt{x^2 + y^2 + z^2}$
- **Normalization**: $\hat{v} = \frac{\vec{v}}{||\vec{v}||}$ (Unit vector)
- **Dot Product**: $\vec{a} \cdot \vec{b} = a_x b_x + a_y b_y + a_z b_z = ||\vec{a}|| ||\vec{b}|| \cos\theta$
- **Cross Product** (3D only): Results in a vector perpendicular to both input vectors.

---

## Particles & Kinematics

Particles are the simplest physical objects, treated as **Point Masses**. They have:
- Position ($\vec{p}$)
- Velocity ($\vec{v}$)
- Acceleration ($\vec{a}$)
- Damping ($d$) - Simulates air resistance/friction loss per frame ($0.99 \approx 1\% \text{ loss}$)

The kinematic equations for constant acceleration are:
1. $\vec{v} = \vec{v}_0 + \vec{a} t$
2. $\vec{p} = \vec{p}_0 + \vec{v}_0 t + \frac{1}{2} \vec{a} t^2$

Our integrators approximate these equations over small discrete time steps ($dt$).

---

## Force Generators

Forces are dynamic and calculated each frame based on the state of the world.

### 1. Gravity
A constant force applied globally or locally.

$$ \vec{F}_{gravity} = m \vec{g} $$

*Implementation*: `Gravity2D`, `Gravity3D`
*Formula*: `force = particle.mass * gravity_vector`

### 2. Drag (Air Resistance)
A force opposing the direction of motion. We model it using two coefficients:
- $k_1$: Linear drag (viscous drag, dominant at low speeds)
- $k_2$: Quadratic drag (aerodynamic drag, dominant at high speeds)

$$ \vec{F}_{drag} = - \hat{v} (k_1 ||\vec{v}|| + k_2 ||\vec{v}||^2) $$

*Implementation*: `Drag2D`, `Drag3D`

### 3. Spring Force (Hooke's Law)
A force proportional to the extension or compression of a spring.

$$ \vec{F}_{spring} = -k (l - l_0) \hat{d} $$

Where:
- $k$ is the spring constant (stiffness)
- $l$ is the current length
- $l_0$ is the rest length
- $\hat{d}$ is the direction vector of the spring

*Implementation*: `Spring2D`, `Spring3D`, `Anchor2D`, `Anchor3D`

### 4. Gravitational Attraction (Planetary)
Newton's Law of Universal Gravitation between two bodies.

$$ \vec{F} = G \frac{m_1 m_2}{r^2} \hat{r} $$

*Implementation*: `Attractor2D`, `Attractor3D`
*Note*: We usually bundle $G$ and masses into a single "strength" parameter for gameplay tuning.

---

## Numerical Integration

Integrators are the "engine" of the physics engine. They mathematically advance the state of the simulation by time $dt$.

### 1. Explicit Euler
The simplest method, but unstable (energy grows over time).
$$ \vec{v}_{n+1} = \vec{v}_n + \vec{a} \cdot dt $$
$$ \vec{p}_{n+1} = \vec{p}_n + \vec{v}_n \cdot dt $$

### 2. Semi-Implicit Euler (Symplectic Euler)
**Default Method**. Updates velocity *before* position. Much more stable for springs and orbits.
$$ \vec{v}_{n+1} = \vec{v}_n + \vec{a} \cdot dt $$
$$ \vec{p}_{n+1} = \vec{p}_n + \vec{v}_{n+1} \cdot dt $$

### 3. Verlet Integration
Uses previous position to determine velocity implicitly. perfectly conserves energy, ideal for cloth/constraints.
$$ \vec{p}_{n+1} = 2\vec{p}_n - \vec{p}_{n-1} + \vec{a} \cdot dt^2 $$
$$ \vec{v}_{n+1} \approx \frac{\vec{p}_{n+1} - \vec{p}_{n-1}}{2 dt} $$

### 4. Runge-Kutta 4 (RK4)
The gold standard for accuracy. Samples the state at 4 points ($k_1, k_2, k_3, k_4$) during the timestep to find a weighted average slope.
$$ \text{Error} \approx O(dt^5) $$
Very accurate but computationally expensive (4 force evaluations per particle per step).

---

## 3D Rotations (Quaternions)

In 3D, we use **Quaternions** instead of Euler angles (pitch/yaw/roll) to avoid Gimbal Lock and ensure smooth interpolation.

### Quaternion Definition
$$ q = w + xi + yj + zk $$
Where $w$ is the scalar part and $(x, y, z)$ is the vector part.

### Key Features
- **Normalization**: Rotational quaternions must be unit length ($||q|| = 1$).
- **Multiplication**: Combines rotations. $q_{total} = q_{second} \times q_{first}$.
- **Vector Rotation**: To rotate vector $\vec{v}$ by quaternion $q$: $\vec{v}' = q \vec{v} q^{-1}$.

### Interpolation
- **SLERP (Spherical Linear Interpolation)**: Smooth constant-speed rotation between two orientations.
$$ \text{Slerp}(q_1, q_2, t) = \frac{\sin((1-t)\Omega)}{\sin(\Omega)}q_1 + \frac{\sin(t\Omega)}{\sin(\Omega)}q_2 $$
- **NLERP (Normalized Linear Interpolation)**: Faster approximation, follows a chord rather than the arc.
$$ \text{Nlerp}(q_1, q_2, t) = \text{Normalize}((1-t)q_1 + t q_2) $$

---

## Simulation Loop

The `PhysicsWorld` class coordinates the simulation loop:

1. **Clear Accumulators**: Reset force vectors on all particles to zero.
2. **Apply Forces**: Iterate through `ForceRegistry` and call `apply_force()` for active generators (Gravity, Drag, etc.).
3. **Integrate**: For each particle, call the chosen Integrator:
   - Calculate acceleration $\vec{a} = \vec{F} \times \text{inverse\_mass}$
   - Update $\vec{v}$ and $\vec{p}$ using the `semi_implicit_euler` (or other) algorithm.
4. **Collision Detection** (Basic): Check boundaries and apply impulses.
5. **Constraint Satisfaction**: (If applicable) correct positions to satisfy joints/links.
