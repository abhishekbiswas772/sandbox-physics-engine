import math

import pytest

from core.forces.forces import ConstantForce2D, ForceRegistry2D, Gravity2D
from core.particle.particle import Particle2D
from core.quaternion.quaternion import Quaternion
from core.vectors.vector_2d import Vector2D
from core.vectors.vector_3d import Vector3D
from core.world.world import PhysicsWorld2D


def test_force_registry_applies_gravity_force():
    particle = Particle2D()
    gravity = Gravity2D(Vector2D(0, -10))
    registry = ForceRegistry2D()

    registry.register(particle, gravity)
    registry.update_forces(dt=1.0)

    assert particle.force == Vector2D(0, -10)


def test_particle_integrate_uses_force_and_damping():
    particle = Particle2D()
    particle.add_force(Vector2D(0, -9.81))

    particle.integrate(dt=1.0)

    assert particle.position.y == pytest.approx(-9.81)
    assert particle.velocity.y == pytest.approx(-9.81 * particle.damping)
    assert particle.force == Vector2D.zero()


def test_physics_world_step_applies_registered_force():
    world = PhysicsWorld2D()
    particle = world.add_particle(Particle2D())
    world.register_force(particle, ConstantForce2D(Vector2D(1, 0)))

    world.step(dt=1.0)

    assert particle.position.x == pytest.approx(1.0)
    assert particle.velocity.x == pytest.approx(1.0 * particle.damping)
    assert world.step_count == 1


def test_quaternion_rotates_vector_about_z_axis():
    quat = Quaternion.from_axis_angle(Vector3D(0, 0, 1), math.pi / 2)
    rotated = quat.rotate_vector(Vector3D(1, 0, 0))

    assert rotated.x == pytest.approx(0.0, abs=1e-6)
    assert rotated.y == pytest.approx(1.0, abs=1e-6)
    assert rotated.z == pytest.approx(0.0, abs=1e-6)
