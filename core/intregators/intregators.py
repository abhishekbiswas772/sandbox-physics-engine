from typing import Callable, Union
from core.vectors.vector_2d import Vector2D
from core.vectors.vector_3d import Vector3D


class Integrator:
    """
    Numerical integration methods for equations of motion.

    This class provides various integration schemes for simulating
    physics systems over time. All methods are static and work with
    both Vector2D and Vector3D objects.

    Available Methods:
        - euler_explicit: Simple but unstable first-order method
        - euler_semi_implicit: More stable symplectic method
        - verlet: Energy-conserving method without explicit velocity
        - velocity_verlet: Verlet with explicit velocity tracking
        - rk4: Fourth-order Runge-Kutta (most accurate)
    """

    @staticmethod
    def euler_explicit(position: Union[Vector2D, Vector3D],
                      velocity: Union[Vector2D, Vector3D],
                      acceleration: Union[Vector2D, Vector3D],
                      dt: float) -> tuple[Union[Vector2D, Vector3D], Union[Vector2D, Vector3D]]:
        """
        Explicit Euler integration (first-order method).

        This is the simplest integration method but can be unstable for
        stiff systems or large time steps. Energy is not conserved.

        Integration formulas:
            v(t+dt) = v(t) + a(t) * dt
            x(t+dt) = x(t) + v(t) * dt

        Args:
            position: Current position vector
            velocity: Current velocity vector
            acceleration: Current acceleration vector
            dt: Time step size

        Returns:
            Tuple of (new_position, new_velocity)

        Example:
            >>> pos = Vector2D(0, 0)
            >>> vel = Vector2D(1, 0)
            >>> acc = Vector2D(0, -9.8)
            >>> new_pos, new_vel = Integrator.euler_explicit(pos, vel, acc, 0.01)
        """
        new_velocity = velocity + acceleration * dt
        new_position = position + velocity * dt
        return new_position, new_velocity

    @staticmethod
    def euler_semi_implicit(position: Union[Vector2D, Vector3D],
                           velocity: Union[Vector2D, Vector3D],
                           acceleration: Union[Vector2D, Vector3D],
                           dt: float) -> tuple[Union[Vector2D, Vector3D], Union[Vector2D, Vector3D]]:
        """
        Semi-implicit Euler integration (Symplectic Euler).

        More stable than explicit Euler, especially for oscillatory systems.
        This method updates velocity first, then uses the new velocity to
        update position. Better energy conservation than explicit Euler.

        Integration formulas:
            v(t+dt) = v(t) + a(t) * dt
            x(t+dt) = x(t) + v(t+dt) * dt    # Uses NEW velocity

        Args:
            position: Current position vector
            velocity: Current velocity vector
            acceleration: Current acceleration vector
            dt: Time step size

        Returns:
            Tuple of (new_position, new_velocity)

        Example:
            >>> pos = Vector2D(0, 0)
            >>> vel = Vector2D(1, 0)
            >>> acc = Vector2D(0, -9.8)
            >>> new_pos, new_vel = Integrator.euler_semi_implicit(pos, vel, acc, 0.01)
        """
        new_velocity = velocity + acceleration * dt
        new_position = position + new_velocity * dt
        return new_position, new_velocity

    @staticmethod
    def verlet(position: Union[Vector2D, Vector3D],
              old_position: Union[Vector2D, Vector3D],
              acceleration: Union[Vector2D, Vector3D],
              dt: float) -> Union[Vector2D, Vector3D]:
        """
        Verlet integration (position-based, no explicit velocity).

        Excellent energy conservation and time-reversibility. Commonly used
        in molecular dynamics and constraint-based physics. Velocity is
        implicit and can be approximated as: v ≈ (x(t) - x(t-dt)) / dt

        Integration formula:
            x(t+dt) = 2*x(t) - x(t-dt) + a(t)*dt²

        Args:
            position: Current position vector
            old_position: Position from previous time step
            acceleration: Current acceleration vector
            dt: Time step size

        Returns:
            New position vector

        Note:
            Requires storing the previous position. For the first step,
            you can approximate old_position as: position - velocity * dt

        Example:
            >>> pos = Vector2D(1, 0)
            >>> old_pos = Vector2D(0.99, 0)
            >>> acc = Vector2D(0, -9.8)
            >>> new_pos = Integrator.verlet(pos, old_pos, acc, 0.01)
        """
        new_position = position * 2 - old_position + acceleration * (dt * dt)
        return new_position

    @staticmethod
    def velocity_verlet(position: Union[Vector2D, Vector3D],
                       velocity: Union[Vector2D, Vector3D],
                       acceleration: Union[Vector2D, Vector3D],
                       acceleration_func: Callable,
                       dt: float) -> tuple[Union[Vector2D, Vector3D], Union[Vector2D, Vector3D]]:
        """
        Velocity Verlet integration (explicit velocities with Verlet accuracy).

        Combines the stability and energy conservation of Verlet integration
        with explicit velocity tracking. Requires evaluating the acceleration
        function twice per step. Second-order accurate and symplectic.

        Integration formulas:
            x(t+dt) = x(t) + v(t)*dt + 0.5*a(t)*dt²
            v(t+dt) = v(t) + 0.5*(a(t) + a(t+dt))*dt

        Args:
            position: Current position vector
            velocity: Current velocity vector
            acceleration: Current acceleration vector
            acceleration_func: Function that computes acceleration given
                             (position, velocity). Should have signature:
                             f(pos, vel) -> acceleration
            dt: Time step size

        Returns:
            Tuple of (new_position, new_velocity)

        Example:
            >>> def get_accel(pos, vel):
            ...     return Vector2D(0, -9.8)  # Gravity
            >>> pos = Vector2D(0, 10)
            >>> vel = Vector2D(5, 0)
            >>> acc = Vector2D(0, -9.8)
            >>> new_pos, new_vel = Integrator.velocity_verlet(pos, vel, acc, get_accel, 0.01)
        """
        # Update position using current velocity and acceleration
        new_position = position + velocity * dt + acceleration * (0.5 * dt * dt)

        # Evaluate acceleration at new position
        new_acceleration = acceleration_func(new_position, velocity)

        # Update velocity using average of old and new acceleration
        new_velocity = velocity + (acceleration + new_acceleration) * (0.5 * dt)

        return new_position, new_velocity

    @staticmethod
    def rk4(position: Union[Vector2D, Vector3D],
           velocity: Union[Vector2D, Vector3D],
           acceleration_func: Callable,
           dt: float) -> tuple[Union[Vector2D, Vector3D], Union[Vector2D, Vector3D]]:
        """
        Fourth-order Runge-Kutta integration (RK4).

        Most accurate integration method provided, with error O(dt⁵).
        Evaluates the acceleration function 4 times per step to achieve
        high accuracy. Best for high-precision simulations where accuracy
        is more important than computational cost.

        RK4 Process:
            1. k1: Evaluate at current state
            2. k2: Evaluate at midpoint using k1
            3. k3: Evaluate at midpoint using k2
            4. k4: Evaluate at endpoint using k3
            5. Combine with weights: (k1 + 2*k2 + 2*k3 + k4) / 6

        Args:
            position: Current position vector
            velocity: Current velocity vector
            acceleration_func: Function that computes acceleration given
                             (position, velocity). Should have signature:
                             f(pos, vel) -> acceleration
            dt: Time step size

        Returns:
            Tuple of (new_position, new_velocity)

        Note:
            More expensive than other methods (4 force evaluations per step)
            but provides superior accuracy for smooth, non-stiff systems.

        Example:
            >>> def get_accel(pos, vel):
            ...     # Harmonic oscillator: F = -k*x
            ...     k = 10.0
            ...     return pos * -k
            >>> pos = Vector2D(1, 0)
            >>> vel = Vector2D(0, 0)
            >>> new_pos, new_vel = Integrator.rk4(pos, vel, get_accel, 0.01)
        """
        k1_vel = velocity
        k1_acc = acceleration_func(position, velocity)
        pos_k2 = position + k1_vel * (dt * 0.5)
        vel_k2 = velocity + k1_acc * (dt * 0.5)
        k2_vel = vel_k2
        k2_acc = acceleration_func(pos_k2, vel_k2)
        pos_k3 = position + k2_vel * (dt * 0.5)
        vel_k3 = velocity + k2_acc * (dt * 0.5)
        k3_vel = vel_k3
        k3_acc = acceleration_func(pos_k3, vel_k3)
        pos_k4 = position + k3_vel * dt
        vel_k4 = velocity + k3_acc * dt
        k4_vel = vel_k4
        k4_acc = acceleration_func(pos_k4, vel_k4)
        new_position = position + (k1_vel + k2_vel * 2 + k3_vel * 2 + k4_vel) * (dt / 6)
        new_velocity = velocity + (k1_acc + k2_acc * 2 + k3_acc * 2 + k4_acc) * (dt / 6)
        return new_position, new_velocity
