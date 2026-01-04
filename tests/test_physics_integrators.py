import pytest
from core.vectors.vector_2d import Vector2D
from core.vectors.vector_3d import Vector3D
from core.intregators.states import State2D, State3D
from core.intregators.physics_intregators import (
    PhysicsIntegrator2D,
    PhysicsIntegrator3D,
    compare_integrators_2d,
    compare_integrators_3d,
    simulate_2d,
    simulate_3d
)


class TestPhysicsIntegrator2DInitialization:
    def test_default_initialization(self):
        integrator = PhysicsIntegrator2D()
        assert integrator.method == 'semi_implicit_euler'
        assert len(integrator.old_positions) == 0

    def test_initialization_with_method(self):
        integrator = PhysicsIntegrator2D('euler')
        assert integrator.method == 'euler'

    def test_initialization_with_invalid_method(self):
        with pytest.raises(ValueError, match="Unknown method"):
            PhysicsIntegrator2D('invalid_method')

    def test_all_valid_methods_initialize(self):
        for method in PhysicsIntegrator2D.VALID_METHODS:
            integrator = PhysicsIntegrator2D(method)
            assert integrator.method == method


class TestPhysicsIntegrator2DIntegration:
    def test_euler_integration(self):
        integrator = PhysicsIntegrator2D('euler')
        state = State2D(Vector2D(0, 10), Vector2D(5, 0))
        acc = Vector2D(0, -9.8)

        new_state = integrator.integrate(state, acc, dt=0.1)

        assert new_state.position.x > 0
        assert new_state.velocity.y < 0

    def test_semi_implicit_euler_integration(self):
        integrator = PhysicsIntegrator2D('semi_implicit_euler')
        state = State2D(Vector2D(0, 10), Vector2D(5, 0))
        acc = Vector2D(0, -9.8)

        new_state = integrator.integrate(state, acc, dt=0.1)

        assert new_state.position.x > 0
        assert new_state.velocity.y < 0

    def test_verlet_integration_first_step(self):
        integrator = PhysicsIntegrator2D('verlet')
        state = State2D(Vector2D(0, 10), Vector2D(5, 0))
        acc = Vector2D(0, -9.8)

        # First step should use semi-implicit Euler
        new_state = integrator.integrate(state, acc, dt=0.1, obj_id=1)

        assert 1 in integrator.old_positions
        assert new_state.position.x > 0

    def test_verlet_integration_subsequent_steps(self):
        integrator = PhysicsIntegrator2D('verlet')
        state = State2D(Vector2D(0, 10), Vector2D(5, 0))
        acc = Vector2D(0, -9.8)

        # First step
        state = integrator.integrate(state, acc, dt=0.1, obj_id=1)
        # Second step should use Verlet
        new_state = integrator.integrate(state, acc, dt=0.1, obj_id=1)

        assert new_state.position.x > state.position.x

    def test_velocity_verlet_requires_acceleration_func(self):
        integrator = PhysicsIntegrator2D('velocity_verlet')
        state = State2D(Vector2D(0, 10), Vector2D(5, 0))
        acc = Vector2D(0, -9.8)

        with pytest.raises(ValueError, match="requires acceleration_func"):
            integrator.integrate(state, acc, dt=0.1)

    def test_velocity_verlet_with_acceleration_func(self):
        integrator = PhysicsIntegrator2D('velocity_verlet')
        state = State2D(Vector2D(0, 10), Vector2D(5, 0))
        acc = Vector2D(0, -9.8)

        def acc_func(state):
            return Vector2D(0, -9.8)

        new_state = integrator.integrate(state, acc, dt=0.1, acceleration_func=acc_func)

        assert new_state.position.x > 0
        assert new_state.velocity.y < 0

    def test_rk4_requires_acceleration_func(self):
        integrator = PhysicsIntegrator2D('rk4')
        state = State2D(Vector2D(0, 10), Vector2D(5, 0))
        acc = Vector2D(0, -9.8)

        with pytest.raises(ValueError, match="requires acceleration_func"):
            integrator.integrate(state, acc, dt=0.1)

    def test_rk4_with_acceleration_func(self):
        integrator = PhysicsIntegrator2D('rk4')
        state = State2D(Vector2D(0, 10), Vector2D(5, 0))

        def acc_func(state):
            return Vector2D(0, -9.8)

        new_state = integrator.integrate(state, acc_func(state),
                                         dt=0.1, acceleration_func=acc_func)

        assert new_state.position.x > 0
        assert new_state.velocity.y < 0

    def test_multiple_objects_with_verlet(self):
        integrator = PhysicsIntegrator2D('verlet')
        state1 = State2D(Vector2D(0, 10), Vector2D(5, 0))
        state2 = State2D(Vector2D(0, 20), Vector2D(3, 0))
        acc = Vector2D(0, -9.8)

        new_state1 = integrator.integrate(state1, acc, dt=0.1, obj_id=1)
        new_state2 = integrator.integrate(state2, acc, dt=0.1, obj_id=2)

        assert len(integrator.old_positions) == 2
        assert 1 in integrator.old_positions
        assert 2 in integrator.old_positions


class TestPhysicsIntegrator2DReset:
    def test_reset_all(self):
        integrator = PhysicsIntegrator2D('verlet')
        state = State2D(Vector2D(0, 10), Vector2D(5, 0))
        acc = Vector2D(0, -9.8)

        integrator.integrate(state, acc, dt=0.1, obj_id=1)
        integrator.integrate(state, acc, dt=0.1, obj_id=2)

        assert len(integrator.old_positions) == 2

        integrator.reset()

        assert len(integrator.old_positions) == 0

    def test_reset_specific_object(self):
        integrator = PhysicsIntegrator2D('verlet')
        state = State2D(Vector2D(0, 10), Vector2D(5, 0))
        acc = Vector2D(0, -9.8)

        integrator.integrate(state, acc, dt=0.1, obj_id=1)
        integrator.integrate(state, acc, dt=0.1, obj_id=2)

        integrator.reset(obj_id=1)

        assert 1 not in integrator.old_positions
        assert 2 in integrator.old_positions


class TestPhysicsIntegrator3DInitialization:
    def test_default_initialization(self):
        integrator = PhysicsIntegrator3D()
        assert integrator.method == 'semi_implicit_euler'
        assert len(integrator.old_positions) == 0

    def test_initialization_with_invalid_method(self):
        with pytest.raises(ValueError, match="Unknown method"):
            PhysicsIntegrator3D('invalid_method')


class TestPhysicsIntegrator3DIntegration:
    def test_euler_integration(self):
        integrator = PhysicsIntegrator3D('euler')
        state = State3D(Vector3D(0, 0, 10), Vector3D(5, 3, 0))
        acc = Vector3D(0, 0, -9.8)

        new_state = integrator.integrate(state, acc, dt=0.1)

        assert new_state.position.x > 0
        assert new_state.position.y > 0
        assert new_state.velocity.z < 0

    def test_verlet_integration(self):
        integrator = PhysicsIntegrator3D('verlet')
        state = State3D(Vector3D(0, 0, 10), Vector3D(5, 3, 0))
        acc = Vector3D(0, 0, -9.8)

        new_state = integrator.integrate(state, acc, dt=0.1, obj_id=1)
        assert 1 in integrator.old_positions


class TestCompareIntegrators2D:
    def test_compare_default_methods(self):
        initial = State2D(Vector2D(0, 100), Vector2D(10, 0))

        def gravity(state):
            return Vector2D(0, -9.8)

        results = compare_integrators_2d(initial, gravity, duration=1.0, dt=0.1)

        assert 'euler' in results
        assert 'semi_implicit_euler' in results
        assert 'verlet' in results

        # All should have trajectories
        for method, trajectory in results.items():
            assert len(trajectory) > 0
            # All should have fallen
            assert trajectory[-1].position.y < 100

    def test_compare_custom_methods(self):
        initial = State2D(Vector2D(0, 100), Vector2D(10, 0))

        def gravity(state):
            return Vector2D(0, -9.8)

        results = compare_integrators_2d(
            initial, gravity, duration=0.5, dt=0.1,
            methods=['euler', 'semi_implicit_euler']
        )

        assert 'euler' in results
        assert 'semi_implicit_euler' in results
        assert 'verlet' not in results

    def test_compare_trajectories_have_correct_length(self):
        initial = State2D(Vector2D(0, 100), Vector2D(10, 0))

        def gravity(state):
            return Vector2D(0, -9.8)

        duration = 1.0
        dt = 0.1
        # Expected: initial state + steps (including final step that reaches duration)
        # With duration=1.0 and dt=0.1: 0.0, 0.1, 0.2, ..., 0.9, 1.0 = 11 steps + initial = 12
        expected_steps = 12

        results = compare_integrators_2d(initial, gravity, duration, dt)

        for trajectory in results.values():
            assert len(trajectory) == expected_steps


class TestCompareIntegrators3D:
    def test_compare_default_methods(self):
        initial = State3D(Vector3D(0, 0, 100), Vector3D(10, 5, 0))

        def gravity(state):
            return Vector3D(0, 0, -9.8)

        results = compare_integrators_3d(initial, gravity, duration=1.0, dt=0.1)

        assert 'euler' in results
        assert 'semi_implicit_euler' in results
        assert 'verlet' in results

        # All should have fallen
        for method, trajectory in results.items():
            assert trajectory[-1].position.z < 100


class TestSimulate2D:
    def test_simulate_default_method(self):
        initial = State2D(Vector2D(0, 100), Vector2D(10, 0))

        def gravity(state):
            return Vector2D(0, -9.8)

        trajectory = simulate_2d(initial, gravity, duration=1.0, dt=0.1)

        assert len(trajectory) > 0
        assert trajectory[0] == initial
        assert trajectory[-1].position.y < 100

    def test_simulate_custom_method(self):
        initial = State2D(Vector2D(0, 100), Vector2D(10, 0))

        def gravity(state):
            return Vector2D(0, -9.8)

        trajectory = simulate_2d(
            initial, gravity, duration=0.5, dt=0.1, method='euler'
        )

        assert len(trajectory) > 0

    def test_simulate_with_drag(self):
        initial = State2D(Vector2D(0, 100), Vector2D(20, 0))

        def drag_and_gravity(state):
            drag = state.velocity * -0.1
            return Vector2D(drag.x, drag.y - 9.8)

        trajectory = simulate_2d(initial, drag_and_gravity, duration=2.0, dt=0.01)

        # Should slow down due to drag
        assert trajectory[-1].velocity.x < trajectory[0].velocity.x


class TestSimulate3D:
    def test_simulate_default_method(self):
        initial = State3D(Vector3D(0, 0, 100), Vector3D(10, 5, 0))

        def gravity(state):
            return Vector3D(0, 0, -9.8)

        trajectory = simulate_3d(initial, gravity, duration=1.0, dt=0.1)

        assert len(trajectory) > 0
        assert trajectory[0] == initial
        assert trajectory[-1].position.z < 100

    def test_simulate_projectile_motion(self):
        # Launch at 45 degrees
        import math
        v0 = 20.0
        angle = math.pi / 4
        initial = State3D(
            Vector3D(0, 0, 0),
            Vector3D(v0 * math.cos(angle), 0, v0 * math.sin(angle))
        )

        def gravity(state):
            return Vector3D(0, 0, -9.8)

        trajectory = simulate_3d(initial, gravity, duration=3.0, dt=0.01)

        # Should go up and come back down
        max_z = max(s.position.z for s in trajectory)
        assert max_z > 0
        assert trajectory[-1].position.z < max_z


class TestIntegrationConsistency:
    """Test that integrators produce consistent results."""

    def test_2d_integrator_consistency(self):
        """Same initial conditions should produce same results."""
        initial = State2D(Vector2D(0, 100), Vector2D(10, 0))

        def gravity(state):
            return Vector2D(0, -9.8)

        integrator = PhysicsIntegrator2D('semi_implicit_euler')

        # Run twice
        traj1 = []
        state = initial.copy()
        for _ in range(10):
            state = integrator.integrate(state, gravity(state), dt=0.1)
            traj1.append(state.copy())

        integrator.reset()

        traj2 = []
        state = initial.copy()
        for _ in range(10):
            state = integrator.integrate(state, gravity(state), dt=0.1)
            traj2.append(state.copy())

        # Should be identical
        for s1, s2 in zip(traj1, traj2):
            assert s1.position == s2.position
            assert s1.velocity == s2.velocity

    def test_3d_integrator_consistency(self):
        """Same initial conditions should produce same results."""
        initial = State3D(Vector3D(0, 0, 100), Vector3D(10, 5, 0))

        def gravity(state):
            return Vector3D(0, 0, -9.8)

        integrator = PhysicsIntegrator3D('verlet')

        # Run twice
        traj1 = []
        state = initial.copy()
        for i in range(10):
            state = integrator.integrate(state, gravity(state), dt=0.1, obj_id=1)
            traj1.append(state.copy())

        integrator.reset()

        traj2 = []
        state = initial.copy()
        for i in range(10):
            state = integrator.integrate(state, gravity(state), dt=0.1, obj_id=1)
            traj2.append(state.copy())

        # Should be very close (allowing for small floating point differences)
        for s1, s2 in zip(traj1, traj2):
            assert abs(s1.position.x - s2.position.x) < 1e-10
            assert abs(s1.position.y - s2.position.y) < 1e-10
            assert abs(s1.position.z - s2.position.z) < 1e-10
