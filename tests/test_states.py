import pytest
from core.vectors.vector_2d import Vector2D
from core.vectors.vector_3d import Vector3D
from core.intregators.states import State2D, State3D


class TestState2DInitialization:
    def test_default_initialization(self):
        state = State2D()
        assert state.position == Vector2D(0, 0)
        assert state.velocity == Vector2D(0, 0)
        assert state.acceleration == Vector2D(0, 0)

    def test_position_only_initialization(self):
        pos = Vector2D(10, 20)
        state = State2D(position=pos)
        assert state.position == pos
        assert state.velocity == Vector2D(0, 0)
        assert state.acceleration == Vector2D(0, 0)

    def test_full_initialization(self):
        pos = Vector2D(10, 20)
        vel = Vector2D(5, -3)
        acc = Vector2D(0, -9.8)
        state = State2D(position=pos, velocity=vel, acceleration=acc)
        assert state.position == pos
        assert state.velocity == vel
        assert state.acceleration == acc


class TestState2DCopy:
    def test_copy_creates_new_instance(self):
        state1 = State2D(Vector2D(1, 2), Vector2D(3, 4), Vector2D(5, 6))
        state2 = state1.copy()

        assert state1 == state2
        assert state1 is not state2

    def test_copy_is_deep_copy(self):
        state1 = State2D(Vector2D(1, 2), Vector2D(3, 4))
        state2 = state1.copy()

        # Modify copy
        state2.position.x = 100
        state2.velocity.y = 200

        # Original should be unchanged
        assert state1.position.x == 1
        assert state1.velocity.y == 4


class TestState2DKineticEnergy:
    def test_kinetic_energy_zero_velocity(self):
        state = State2D(velocity=Vector2D(0, 0))
        assert state.kinetic_energy(mass=10) == 0

    def test_kinetic_energy_calculation(self):
        # velocity = (3, 4), speed = 5
        state = State2D(velocity=Vector2D(3, 4))
        ke = state.kinetic_energy(mass=2.0)
        # KE = 0.5 * 2 * 25 = 25
        assert ke == 25.0

    def test_kinetic_energy_default_mass(self):
        state = State2D(velocity=Vector2D(10, 0))
        ke = state.kinetic_energy()
        # KE = 0.5 * 1 * 100 = 50
        assert ke == 50.0


class TestState2DMomentum:
    def test_momentum_zero_velocity(self):
        state = State2D(velocity=Vector2D(0, 0))
        p = state.momentum(mass=5)
        assert p == Vector2D(0, 0)

    def test_momentum_calculation(self):
        state = State2D(velocity=Vector2D(2, 3))
        p = state.momentum(mass=5.0)
        assert p.x == 10.0
        assert p.y == 15.0

    def test_momentum_default_mass(self):
        state = State2D(velocity=Vector2D(7, 11))
        p = state.momentum()
        assert p == Vector2D(7, 11)


class TestState2DToTuple:
    def test_to_tuple_default_state(self):
        state = State2D()
        result = state.to_tuple()
        assert result == ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0))

    def test_to_tuple_with_values(self):
        state = State2D(
            Vector2D(1, 2),
            Vector2D(3, 4),
            Vector2D(5, 6)
        )
        result = state.to_tuple()
        assert result == ((1.0, 2.0), (3.0, 4.0), (5.0, 6.0))


class TestState2DEquality:
    def test_equality_same_values(self):
        state1 = State2D(Vector2D(1, 2), Vector2D(3, 4))
        state2 = State2D(Vector2D(1, 2), Vector2D(3, 4))
        assert state1 == state2

    def test_equality_different_position(self):
        state1 = State2D(Vector2D(1, 2), Vector2D(3, 4))
        state2 = State2D(Vector2D(5, 6), Vector2D(3, 4))
        assert not (state1 == state2)

    def test_equality_different_velocity(self):
        state1 = State2D(Vector2D(1, 2), Vector2D(3, 4))
        state2 = State2D(Vector2D(1, 2), Vector2D(7, 8))
        assert not (state1 == state2)

    def test_equality_with_non_state(self):
        state = State2D(Vector2D(1, 2))
        assert not (state == "not a state")
        assert not (state == 42)


class TestState2DStringRepresentation:
    def test_repr(self):
        state = State2D(Vector2D(1, 2), Vector2D(3, 4))
        repr_str = repr(state)
        assert "State2D" in repr_str
        assert "position" in repr_str
        assert "velocity" in repr_str

    def test_str(self):
        state = State2D(Vector2D(1, 2), Vector2D(3, 4))
        str_str = str(state)
        assert "State2D" in str_str
        assert "pos=" in str_str
        assert "vel=" in str_str


class TestState3DInitialization:
    def test_default_initialization(self):
        state = State3D()
        assert state.position == Vector3D(0, 0, 0)
        assert state.velocity == Vector3D(0, 0, 0)
        assert state.acceleration == Vector3D(0, 0, 0)

    def test_position_only_initialization(self):
        pos = Vector3D(10, 20, 30)
        state = State3D(position=pos)
        assert state.position == pos
        assert state.velocity == Vector3D(0, 0, 0)
        assert state.acceleration == Vector3D(0, 0, 0)

    def test_full_initialization(self):
        pos = Vector3D(10, 20, 30)
        vel = Vector3D(5, -3, 2)
        acc = Vector3D(0, -9.8, 0)
        state = State3D(position=pos, velocity=vel, acceleration=acc)
        assert state.position == pos
        assert state.velocity == vel
        assert state.acceleration == acc


class TestState3DCopy:
    def test_copy_creates_new_instance(self):
        state1 = State3D(Vector3D(1, 2, 3), Vector3D(4, 5, 6), Vector3D(7, 8, 9))
        state2 = state1.copy()

        assert state1 == state2
        assert state1 is not state2

    def test_copy_is_deep_copy(self):
        state1 = State3D(Vector3D(1, 2, 3), Vector3D(4, 5, 6))
        state2 = state1.copy()

        # Modify copy
        state2.position.x = 100
        state2.velocity.z = 200

        # Original should be unchanged
        assert state1.position.x == 1
        assert state1.velocity.z == 6


class TestState3DKineticEnergy:
    def test_kinetic_energy_zero_velocity(self):
        state = State3D(velocity=Vector3D(0, 0, 0))
        assert state.kinetic_energy(mass=10) == 0

    def test_kinetic_energy_calculation(self):
        # velocity = (3, 4, 0), speed = 5
        state = State3D(velocity=Vector3D(3, 4, 0))
        ke = state.kinetic_energy(mass=2.0)
        # KE = 0.5 * 2 * 25 = 25
        assert ke == 25.0

    def test_kinetic_energy_3d_velocity(self):
        # velocity = (1, 2, 2), speed² = 9
        state = State3D(velocity=Vector3D(1, 2, 2))
        ke = state.kinetic_energy(mass=4.0)
        # KE = 0.5 * 4 * 9 = 18
        assert ke == 18.0


class TestState3DMomentum:
    def test_momentum_zero_velocity(self):
        state = State3D(velocity=Vector3D(0, 0, 0))
        p = state.momentum(mass=5)
        assert p == Vector3D(0, 0, 0)

    def test_momentum_calculation(self):
        state = State3D(velocity=Vector3D(2, 3, 4))
        p = state.momentum(mass=5.0)
        assert p.x == 10.0
        assert p.y == 15.0
        assert p.z == 20.0

    def test_momentum_default_mass(self):
        state = State3D(velocity=Vector3D(7, 11, 13))
        p = state.momentum()
        assert p == Vector3D(7, 11, 13)


class TestState3DAngularMomentum:
    def test_angular_momentum_collinear(self):
        # Position and velocity along same axis -> zero angular momentum
        state = State3D(Vector3D(1, 0, 0), Vector3D(2, 0, 0))
        L = state.angular_momentum(mass=1.0)
        assert abs(L.x) < 1e-10
        assert abs(L.y) < 1e-10
        assert abs(L.z) < 1e-10

    def test_angular_momentum_perpendicular(self):
        # Position along x, velocity along y
        state = State3D(Vector3D(1, 0, 0), Vector3D(0, 1, 0))
        L = state.angular_momentum(mass=2.0)
        # L = r × (m*v) = (1,0,0) × (0,2,0) = (0,0,2)
        assert abs(L.x) < 1e-10
        assert abs(L.y) < 1e-10
        assert abs(L.z - 2.0) < 1e-10

    def test_angular_momentum_general(self):
        state = State3D(Vector3D(2, 0, 0), Vector3D(0, 3, 0))
        L = state.angular_momentum(mass=5.0)
        # L = 5 * (2,0,0) × (0,3,0) = 5 * (0,0,6) = (0,0,30)
        assert abs(L.z - 30.0) < 1e-10


class TestState3DToTuple:
    def test_to_tuple_default_state(self):
        state = State3D()
        result = state.to_tuple()
        assert result == ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    def test_to_tuple_with_values(self):
        state = State3D(
            Vector3D(1, 2, 3),
            Vector3D(4, 5, 6),
            Vector3D(7, 8, 9)
        )
        result = state.to_tuple()
        assert result == ((1.0, 2.0, 3.0), (4.0, 5.0, 6.0), (7.0, 8.0, 9.0))


class TestState3DEquality:
    def test_equality_same_values(self):
        state1 = State3D(Vector3D(1, 2, 3), Vector3D(4, 5, 6))
        state2 = State3D(Vector3D(1, 2, 3), Vector3D(4, 5, 6))
        assert state1 == state2

    def test_equality_different_position(self):
        state1 = State3D(Vector3D(1, 2, 3), Vector3D(4, 5, 6))
        state2 = State3D(Vector3D(7, 8, 9), Vector3D(4, 5, 6))
        assert not (state1 == state2)

    def test_equality_different_velocity(self):
        state1 = State3D(Vector3D(1, 2, 3), Vector3D(4, 5, 6))
        state2 = State3D(Vector3D(1, 2, 3), Vector3D(10, 11, 12))
        assert not (state1 == state2)

    def test_equality_with_non_state(self):
        state = State3D(Vector3D(1, 2, 3))
        assert not (state == "not a state")
        assert not (state == 42)


class TestState3DStringRepresentation:
    def test_repr(self):
        state = State3D(Vector3D(1, 2, 3), Vector3D(4, 5, 6))
        repr_str = repr(state)
        assert "State3D" in repr_str
        assert "position" in repr_str
        assert "velocity" in repr_str

    def test_str(self):
        state = State3D(Vector3D(1, 2, 3), Vector3D(4, 5, 6))
        str_str = str(state)
        assert "State3D" in str_str
        assert "pos=" in str_str
        assert "vel=" in str_str


class TestStateIntegration:
    """Test state objects work well with integrators."""

    def test_state2d_with_integrator(self):
        from core.intregators.intregators import Integrator

        state = State2D(
            position=Vector2D(0, 100),
            velocity=Vector2D(10, 0),
            acceleration=Vector2D(0, -9.8)
        )

        # Simulate one timestep
        new_pos, new_vel = Integrator.euler_semi_implicit(
            state.position,
            state.velocity,
            state.acceleration,
            dt=0.1
        )

        # Create new state
        new_state = State2D(position=new_pos, velocity=new_vel)

        assert new_state.position.x > state.position.x
        assert new_state.position.y < state.position.y
        assert new_state.velocity.y < state.velocity.y

    def test_state3d_with_integrator(self):
        from core.intregators.intregators import Integrator

        state = State3D(
            position=Vector3D(0, 0, 100),
            velocity=Vector3D(10, 5, 0),
            acceleration=Vector3D(0, 0, -9.8)
        )

        # Simulate one timestep
        new_pos, new_vel = Integrator.euler_semi_implicit(
            state.position,
            state.velocity,
            state.acceleration,
            dt=0.1
        )

        # Create new state
        new_state = State3D(position=new_pos, velocity=new_vel)

        assert new_state.position.x > state.position.x
        assert new_state.position.y > state.position.y
        assert new_state.position.z < state.position.z
