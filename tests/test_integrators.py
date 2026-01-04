import pytest
import numpy as np
from core.vectors.vector_2d import Vector2D
from core.vectors.vector_3d import Vector3D
from core.intregators.intregators import Integrator


class TestEulerExplicit:
    def test_euler_explicit_2d_constant_velocity(self):
        pos = Vector2D(0, 0)
        vel = Vector2D(1, 2)
        acc = Vector2D(0, 0)
        dt = 0.1

        new_pos, new_vel = Integrator.euler_explicit(pos, vel, acc, dt)

        assert new_pos.x == 0.1
        assert new_pos.y == 0.2
        assert new_vel.x == 1.0
        assert new_vel.y == 2.0

    def test_euler_explicit_2d_with_acceleration(self):
        pos = Vector2D(0, 0)
        vel = Vector2D(0, 0)
        acc = Vector2D(0, -10)  # Gravity
        dt = 0.1

        new_pos, new_vel = Integrator.euler_explicit(pos, vel, acc, dt)

        assert new_pos.x == 0.0
        assert new_pos.y == 0.0  # Position uses old velocity
        assert new_vel.x == 0.0
        assert new_vel.y == -1.0

    def test_euler_explicit_3d(self):
        pos = Vector3D(1, 2, 3)
        vel = Vector3D(0.5, -0.5, 1.0)
        acc = Vector3D(0, 0, -9.8)
        dt = 0.01

        new_pos, new_vel = Integrator.euler_explicit(pos, vel, acc, dt)

        assert abs(new_pos.x - 1.005) < 1e-10
        assert abs(new_pos.y - 1.995) < 1e-10
        assert abs(new_pos.z - 3.01) < 1e-10
        assert abs(new_vel.z - 0.902) < 1e-10


class TestEulerSemiImplicit:
    def test_euler_semi_implicit_2d_constant_velocity(self):
        pos = Vector2D(0, 0)
        vel = Vector2D(1, 2)
        acc = Vector2D(0, 0)
        dt = 0.1

        new_pos, new_vel = Integrator.euler_semi_implicit(pos, vel, acc, dt)

        assert new_pos.x == 0.1
        assert new_pos.y == 0.2
        assert new_vel.x == 1.0
        assert new_vel.y == 2.0

    def test_euler_semi_implicit_2d_with_acceleration(self):
        pos = Vector2D(0, 0)
        vel = Vector2D(0, 0)
        acc = Vector2D(0, -10)  # Gravity
        dt = 0.1

        new_pos, new_vel = Integrator.euler_semi_implicit(pos, vel, acc, dt)

        assert new_pos.x == 0.0
        assert new_pos.y == -0.1  # Position uses NEW velocity
        assert new_vel.x == 0.0
        assert new_vel.y == -1.0

    def test_euler_semi_implicit_vs_explicit_difference(self):
        pos = Vector2D(0, 10)
        vel = Vector2D(5, 0)
        acc = Vector2D(0, -9.8)
        dt = 0.1

        exp_pos, exp_vel = Integrator.euler_explicit(pos, vel, acc, dt)
        semi_pos, semi_vel = Integrator.euler_semi_implicit(pos, vel, acc, dt)

        # Velocities should be the same
        assert exp_vel == semi_vel

        # Positions should be different (semi-implicit uses new velocity)
        assert exp_pos.y != semi_pos.y
        assert semi_pos.y < exp_pos.y  # Semi-implicit falls faster


class TestVerlet:
    def test_verlet_2d_constant_velocity(self):
        old_pos = Vector2D(0, 0)
        pos = Vector2D(0.1, 0.2)
        acc = Vector2D(0, 0)
        dt = 0.1

        new_pos = Integrator.verlet(pos, old_pos, acc, dt)

        assert abs(new_pos.x - 0.2) < 1e-10
        assert abs(new_pos.y - 0.4) < 1e-10

    def test_verlet_2d_with_acceleration(self):
        old_pos = Vector2D(0, 0)
        pos = Vector2D(0, 0)
        acc = Vector2D(0, -10)
        dt = 0.1

        new_pos = Integrator.verlet(pos, old_pos, acc, dt)

        assert abs(new_pos.x) < 1e-10
        assert abs(new_pos.y - (-0.1)) < 1e-10

    def test_verlet_3d(self):
        old_pos = Vector3D(0, 0, 0)
        pos = Vector3D(0.1, 0, 0)
        acc = Vector3D(1, 0, 0)
        dt = 0.1

        new_pos = Integrator.verlet(pos, old_pos, acc, dt)

        # x(t+dt) = 2*0.1 - 0 + 1*0.01 = 0.21
        assert abs(new_pos.x - 0.21) < 1e-10


class TestVelocityVerlet:
    def test_velocity_verlet_constant_force(self):
        def constant_accel(pos, vel):
            return Vector2D(0, -10)

        pos = Vector2D(0, 10)
        vel = Vector2D(0, 0)
        acc = Vector2D(0, -10)
        dt = 0.1

        new_pos, new_vel = Integrator.velocity_verlet(pos, vel, acc, constant_accel, dt)

        # x(t+dt) = 0 + 0*0.1 + 0.5*(-10)*0.01 = -0.05
        assert abs(new_pos.y - 9.95) < 1e-10
        # v(t+dt) = 0 + 0.5*(-10 + -10)*0.1 = -1
        assert abs(new_vel.y - (-1.0)) < 1e-10

    def test_velocity_verlet_3d(self):
        def gravity_accel(pos, vel):
            return Vector3D(0, 0, -9.8)

        pos = Vector3D(0, 0, 10)
        vel = Vector3D(1, 0, 0)
        acc = Vector3D(0, 0, -9.8)
        dt = 0.01

        new_pos, new_vel = Integrator.velocity_verlet(pos, vel, acc, gravity_accel, dt)

        assert abs(new_pos.x - 0.01) < 1e-10
        assert abs(new_vel.z - (-0.098)) < 1e-10


class TestRK4:
    def test_rk4_constant_acceleration(self):
        def constant_accel(pos, vel):
            return Vector2D(0, -10)

        pos = Vector2D(0, 10)
        vel = Vector2D(5, 0)
        dt = 0.1

        new_pos, new_vel = Integrator.rk4(pos, vel, constant_accel, dt)

        # For constant acceleration, RK4 should give exact results
        # x = x0 + v0*t + 0.5*a*t^2
        expected_x = 0 + 5 * 0.1 + 0.5 * 0 * 0.01
        expected_y = 10 + 0 * 0.1 + 0.5 * (-10) * 0.01

        assert abs(new_pos.x - expected_x) < 1e-10
        assert abs(new_pos.y - expected_y) < 1e-6  # RK4 is very accurate

    def test_rk4_harmonic_oscillator(self):
        def harmonic_force(pos, vel):
            # F = -k*x, with k=1
            return pos * -1.0

        pos = Vector2D(1, 0)
        vel = Vector2D(0, 0)
        dt = 0.01

        new_pos, new_vel = Integrator.rk4(pos, vel, harmonic_force, dt)

        # Should oscillate smoothly
        assert new_pos.x < 1.0  # Moving towards equilibrium
        assert new_vel.x < 0.0  # Velocity is negative

    def test_rk4_3d(self):
        def accel_func(pos, vel):
            return Vector3D(0, 0, -9.8)

        pos = Vector3D(0, 0, 100)
        vel = Vector3D(10, 10, 0)
        dt = 0.1

        new_pos, new_vel = Integrator.rk4(pos, vel, accel_func, dt)

        # Position should have moved
        assert new_pos.x > 0
        assert new_pos.y > 0
        assert new_pos.z < 100  # Falling
        # Z velocity should be negative (falling)
        assert new_vel.z < 0


class TestIntegratorComparison:
    def test_free_fall_comparison(self):
        """Compare different integrators on a simple free fall problem."""
        pos0 = Vector2D(0, 100)
        vel0 = Vector2D(0, 0)
        acc = Vector2D(0, -10)
        dt = 0.1

        def accel_func(pos, vel):
            return Vector2D(0, -10)

        # Explicit Euler
        pos_exp, vel_exp = Integrator.euler_explicit(pos0, vel0, acc, dt)

        # Semi-implicit Euler
        pos_semi, vel_semi = Integrator.euler_semi_implicit(pos0, vel0, acc, dt)

        # Velocity Verlet
        pos_vv, vel_vv = Integrator.velocity_verlet(pos0, vel0, acc, accel_func, dt)

        # RK4
        pos_rk4, vel_rk4 = Integrator.rk4(pos0, vel0, accel_func, dt)

        # Explicit Euler with zero initial velocity doesn't change position on first step
        assert pos_exp.y == 100
        assert vel_exp.y == -1.0

        # Semi-implicit, Verlet, and RK4 should have moved down
        assert pos_semi.y < 100
        assert pos_vv.y < 100
        assert pos_rk4.y < 100

        # All velocities should be negative
        assert vel_semi.y < 0
        assert vel_vv.y < 0
        assert vel_rk4.y < 0

        # Semi-implicit should be more aggressive than explicit
        assert pos_semi.y < pos_exp.y


class TestEdgeCases:
    def test_zero_timestep(self):
        pos = Vector2D(1, 2)
        vel = Vector2D(3, 4)
        acc = Vector2D(5, 6)
        dt = 0.0

        new_pos, new_vel = Integrator.euler_explicit(pos, vel, acc, dt)

        assert new_pos == pos
        assert new_vel == vel

    def test_large_timestep_warning(self):
        """Large timesteps should still compute (but may be inaccurate)."""
        pos = Vector2D(0, 100)
        vel = Vector2D(0, 0)
        acc = Vector2D(0, -10)
        dt = 10.0  # Very large!

        new_pos, new_vel = Integrator.euler_explicit(pos, vel, acc, dt)

        # Should still compute something
        assert isinstance(new_pos, Vector2D)
        assert isinstance(new_vel, Vector2D)

    def test_negative_timestep(self):
        """Negative timestep should integrate backwards."""
        pos = Vector2D(10, 10)
        vel = Vector2D(1, 1)
        acc = Vector2D(0, 0)
        dt = -0.1

        new_pos, new_vel = Integrator.euler_explicit(pos, vel, acc, dt)

        # Should move backwards
        assert new_pos.x < pos.x
        assert new_pos.y < pos.y
