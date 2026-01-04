"""
Test suite for Physics World classes.

Tests PhysicsWorld2D, PhysicsWorld3D, and world factory functions.
"""

import pytest
from core.vectors.vector_2d import Vector2D
from core.vectors.vector_3d import Vector3D
from core.particle.particle import Particle2D, Particle3D
from core.forces.forces import Gravity2D, Gravity3D, ConstantForce2D, ConstantForce3D
from core.world.world import (
    PhysicsWorld2D,
    PhysicsWorld3D,
    create_gravity_world,
    create_zero_gravity_world,
    create_moon_world,
    create_mars_world,
    create_jupiter_world,
)


# ===== PhysicsWorld2D Tests =====

class TestPhysicsWorld2DBasics:
    """Basic PhysicsWorld2D functionality tests."""
    
    def test_default_initialization(self):
        """Test default world initialization."""
        world = PhysicsWorld2D()
        
        assert world.particle_count() == 0
        assert world.time == 0.0
        assert world.step_count == 0
        assert world.gravity == Vector2D(0, 9.81)
    
    def test_custom_gravity(self):
        """Test world with custom gravity."""
        world = PhysicsWorld2D(gravity=Vector2D(0, -10))
        
        assert world.gravity == Vector2D(0, -10)


class TestPhysicsWorld2DParticles:
    """Particle management tests for PhysicsWorld2D."""
    
    def test_add_particle(self):
        """Test adding particles to world."""
        world = PhysicsWorld2D()
        p = Particle2D()
        
        result = world.add_particle(p)
        
        assert world.particle_count() == 1
        assert result == p  # Returns the particle
    
    def test_remove_particle(self):
        """Test removing particles from world."""
        world = PhysicsWorld2D()
        p = world.add_particle(Particle2D())
        
        world.remove_particle(p)
        
        assert world.particle_count() == 0
    
    def test_get_particles(self):
        """Test getting particle list."""
        world = PhysicsWorld2D()
        p1 = world.add_particle(Particle2D())
        p2 = world.add_particle(Particle2D())
        
        particles = world.get_particles()
        
        assert len(particles) == 2
        assert p1 in particles
        assert p2 in particles


class TestPhysicsWorld2DBounds:
    """Boundary tests for PhysicsWorld2D."""
    
    def test_set_bounds(self):
        """Test setting world boundaries."""
        world = PhysicsWorld2D()
        
        world.set_bounds(Vector2D(0, 0), Vector2D(800, 600))
        
        assert world.bounds_min == Vector2D(0, 0)
        assert world.bounds_max == Vector2D(800, 600)
    
    def test_clear_bounds(self):
        """Test clearing world boundaries."""
        world = PhysicsWorld2D()
        world.set_bounds(Vector2D(0, 0), Vector2D(800, 600))
        
        world.clear_bounds()
        
        assert world.bounds_min is None
        assert world.bounds_max is None
    
    def test_apply_bounds_x_min(self):
        """Test particle bounce off minimum X bound."""
        world = PhysicsWorld2D()
        world.set_bounds(Vector2D(0, 0), Vector2D(100, 100))
        
        p = world.add_particle(Particle2D(
            position=Vector2D(-5, 50),
            velocity=Vector2D(-10, 0)
        ))
        
        world.apply_bounds(p, restitution=0.5)
        
        assert p.position.x == 0
        assert p.velocity.x > 0  # Bounced
    
    def test_apply_bounds_x_max(self):
        """Test particle bounce off maximum X bound."""
        world = PhysicsWorld2D()
        world.set_bounds(Vector2D(0, 0), Vector2D(100, 100))
        
        p = world.add_particle(Particle2D(
            position=Vector2D(105, 50),
            velocity=Vector2D(10, 0)
        ))
        
        world.apply_bounds(p, restitution=0.5)
        
        assert p.position.x == 100
        assert p.velocity.x < 0  # Bounced
    
    def test_apply_bounds_y_min(self):
        """Test particle bounce off minimum Y bound."""
        world = PhysicsWorld2D()
        world.set_bounds(Vector2D(0, 0), Vector2D(100, 100))
        
        p = world.add_particle(Particle2D(
            position=Vector2D(50, -5),
            velocity=Vector2D(0, -10)
        ))
        
        world.apply_bounds(p, restitution=0.8)
        
        assert p.position.y == 0
        assert p.velocity.y > 0
    
    def test_apply_bounds_y_max(self):
        """Test particle bounce off maximum Y bound."""
        world = PhysicsWorld2D()
        world.set_bounds(Vector2D(0, 0), Vector2D(100, 100))
        
        p = world.add_particle(Particle2D(
            position=Vector2D(50, 105),
            velocity=Vector2D(0, 10)
        ))
        
        world.apply_bounds(p, restitution=0.8)
        
        assert p.position.y == 100
        assert p.velocity.y < 0
    
    def test_restitution_energy_loss(self):
        """Test restitution causes velocity reduction."""
        world = PhysicsWorld2D()
        world.set_bounds(Vector2D(0, 0), Vector2D(100, 100))
        
        p = world.add_particle(Particle2D(
            position=Vector2D(105, 50),
            velocity=Vector2D(10, 0)
        ))
        
        initial_speed = abs(p.velocity.x)
        world.apply_bounds(p, restitution=0.5)
        final_speed = abs(p.velocity.x)
        
        assert final_speed == pytest.approx(initial_speed * 0.5)


class TestPhysicsWorld2DForces:
    """Force registry tests for PhysicsWorld2D."""
    
    def test_register_force(self):
        """Test registering forces."""
        world = PhysicsWorld2D()
        p = world.add_particle(Particle2D())
        gravity = Gravity2D()
        
        world.register_force(p, gravity)
        
        assert len(world.force_registry) == 1
    
    def test_unregister_force(self):
        """Test unregistering forces."""
        world = PhysicsWorld2D()
        p = world.add_particle(Particle2D())
        gravity = Gravity2D()
        world.register_force(p, gravity)
        
        world.unregister_force(p, gravity)
        
        assert len(world.force_registry) == 0
    
    def test_clear_forces(self):
        """Test clearing all forces."""
        world = PhysicsWorld2D()
        p = world.add_particle(Particle2D())
        world.register_force(p, Gravity2D())
        world.register_force(p, ConstantForce2D(Vector2D(1, 0)))
        
        world.clear_forces()
        
        assert len(world.force_registry) == 0
    
    def test_remove_particle_clears_forces(self):
        """Test removing particle clears its forces."""
        world = PhysicsWorld2D()
        p = world.add_particle(Particle2D())
        world.register_force(p, Gravity2D())
        
        world.remove_particle(p)
        
        assert len(world.force_registry) == 0


class TestPhysicsWorld2DSimulation:
    """Simulation tests for PhysicsWorld2D."""
    
    def test_step_advances_time(self):
        """Test step advances simulation time."""
        world = PhysicsWorld2D()
        
        world.step(0.1)
        
        assert world.time == pytest.approx(0.1)
        assert world.step_count == 1
    
    def test_step_applies_forces(self):
        """Test step applies registered forces."""
        world = PhysicsWorld2D()
        p = world.add_particle(Particle2D(mass=1.0))
        world.register_force(p, ConstantForce2D(Vector2D(100, 0)))
        
        world.step(1.0)
        
        # Particle should have moved due to force
        assert p.position.x > 0
    
    def test_step_applies_bounds(self):
        """Test step applies boundary constraints."""
        world = PhysicsWorld2D()
        world.set_bounds(Vector2D(0, 0), Vector2D(100, 100))
        
        p = world.add_particle(Particle2D(
            position=Vector2D(50, 50),
            velocity=Vector2D(1000, 0)  # Will overshoot
        ))
        
        world.step(1.0)
        
        # Should be constrained to bounds
        assert p.position.x <= 100
    
    def test_update_fixed_timestep(self):
        """Test update uses fixed timestep."""
        world = PhysicsWorld2D()
        world.fixed_dt = 0.1
        
        steps = world.update(0.25)
        
        # Should take 2 steps (0.2 seconds consumed, 0.05 left in accumulator)
        assert steps == 2
        assert world.accumulator == pytest.approx(0.05)
    
    def test_update_max_steps_limit(self):
        """Test update respects max_steps limit."""
        world = PhysicsWorld2D()
        world.fixed_dt = 0.1
        
        steps = world.update(1.0, max_steps=3)
        
        assert steps == 3  # Limited to 3
    
    def test_get_interpolation_alpha(self):
        """Test interpolation alpha calculation."""
        world = PhysicsWorld2D()
        world.fixed_dt = 0.1
        world.accumulator = 0.05
        
        alpha = world.get_interpolation_alpha()
        
        assert alpha == pytest.approx(0.5)
    
    def test_set_fixed_timestep(self):
        """Test changing fixed timestep."""
        world = PhysicsWorld2D()
        
        world.set_fixed_timestep(120)  # 120 Hz
        
        assert world.fixed_dt == pytest.approx(1/120)


class TestPhysicsWorld2DStatistics:
    """Statistics tests for PhysicsWorld2D."""
    
    def test_get_total_energy(self):
        """Test total energy calculation."""
        world = PhysicsWorld2D()
        world.add_particle(Particle2D(velocity=Vector2D(10, 0), mass=1.0))
        world.add_particle(Particle2D(velocity=Vector2D(0, 10), mass=1.0))
        
        energy = world.get_total_energy()
        
        assert energy == pytest.approx(100.0)
    
    def test_get_total_momentum(self):
        """Test total momentum calculation."""
        world = PhysicsWorld2D()
        world.add_particle(Particle2D(velocity=Vector2D(10, 0), mass=2.0))
        world.add_particle(Particle2D(velocity=Vector2D(-5, 5), mass=2.0))
        
        momentum = world.get_total_momentum()
        
        assert momentum == Vector2D(10, 10)
    
    def test_get_center_of_mass(self):
        """Test center of mass calculation."""
        world = PhysicsWorld2D()
        world.add_particle(Particle2D(position=Vector2D(0, 0), mass=1.0))
        world.add_particle(Particle2D(position=Vector2D(10, 0), mass=1.0))
        
        com = world.get_center_of_mass()
        
        assert com == Vector2D(5, 0)


class TestPhysicsWorld2DClear:
    """Clear/reset tests for PhysicsWorld2D."""
    
    def test_clear_world(self):
        """Test clearing entire world."""
        world = PhysicsWorld2D()
        world.add_particle(Particle2D())
        world.register_force(world.get_particles()[0], Gravity2D())
        world.step(1.0)
        
        world.clear()
        
        assert world.particle_count() == 0
        assert len(world.force_registry) == 0
        assert world.time == 0.0
        assert world.step_count == 0
        assert world.accumulator == 0.0


# ===== PhysicsWorld3D Tests =====

class TestPhysicsWorld3D:
    """Tests for PhysicsWorld3D."""
    
    def test_default_initialization(self):
        """Test default 3D world initialization."""
        world = PhysicsWorld3D()
        
        assert world.particle_count() == 0
        assert world.gravity == Vector3D(0, -9.81, 0)
    
    def test_add_and_remove_particles(self):
        """Test adding and removing 3D particles."""
        world = PhysicsWorld3D()
        p = world.add_particle(Particle3D())
        
        assert world.particle_count() == 1
        
        world.remove_particle(p)
        assert world.particle_count() == 0
    
    def test_set_3d_bounds(self):
        """Test setting 3D boundaries."""
        world = PhysicsWorld3D()
        
        world.set_bounds(
            Vector3D(-100, 0, -100),
            Vector3D(100, 200, 100)
        )
        
        assert world.bounds_min == Vector3D(-100, 0, -100)
        assert world.bounds_max == Vector3D(100, 200, 100)
    
    def test_apply_3d_bounds(self):
        """Test 3D boundary application."""
        world = PhysicsWorld3D()
        world.set_bounds(Vector3D(0, 0, 0), Vector3D(100, 100, 100))
        
        p = world.add_particle(Particle3D(
            position=Vector3D(105, 50, 50),
            velocity=Vector3D(10, 0, 0)
        ))
        
        world.apply_bounds(p, restitution=0.5)
        
        assert p.position.x == 100
        assert p.velocity.x < 0
    
    def test_step_3d(self):
        """Test 3D simulation step."""
        world = PhysicsWorld3D()
        p = world.add_particle(Particle3D(velocity=Vector3D(10, 0, 0)))
        
        world.step(1.0)
        
        assert p.position.x > 0
        assert world.step_count == 1
    
    def test_update_3d(self):
        """Test 3D update with fixed timestep."""
        world = PhysicsWorld3D()
        world.fixed_dt = 0.1
        p = world.add_particle(Particle3D(velocity=Vector3D(10, 0, 0)))
        
        steps = world.update(0.25)
        
        assert steps == 2
    
    def test_register_3d_forces(self):
        """Test 3D force registration."""
        world = PhysicsWorld3D()
        p = world.add_particle(Particle3D(mass=1.0))
        world.register_force(p, Gravity3D())
        
        world.step(1.0)
        
        # Particle should fall (negative Y velocity)
        assert p.velocity.y < 0


# ===== Factory Function Tests =====

class TestWorldFactories:
    """Tests for world factory functions."""
    
    def test_create_gravity_world_default(self):
        """Test default gravity world."""
        world = create_gravity_world()
        
        assert world.gravity.y == pytest.approx(9.81)
    
    def test_create_gravity_world_custom(self):
        """Test custom gravity world."""
        world = create_gravity_world(gravity_strength=10.0)
        
        assert world.gravity.y == pytest.approx(10.0)
    
    def test_create_zero_gravity_world(self):
        """Test zero gravity world."""
        world = create_zero_gravity_world()
        
        assert world.gravity == Vector2D(0, 0)
    
    def test_create_moon_world(self):
        """Test Moon gravity world."""
        world = create_moon_world()
        
        assert world.gravity.y == pytest.approx(1.62)
    
    def test_create_mars_world(self):
        """Test Mars gravity world."""
        world = create_mars_world()
        
        assert world.gravity.y == pytest.approx(3.71)
    
    def test_create_jupiter_world(self):
        """Test Jupiter gravity world."""
        world = create_jupiter_world()
        
        assert world.gravity.y == pytest.approx(24.79)


# ===== Integration Tests =====

class TestWorldIntegration:
    """Integration tests combining multiple world features."""
    
    def test_full_simulation_cycle(self):
        """Test a complete simulation cycle."""
        world = PhysicsWorld2D()
        world.set_bounds(Vector2D(0, 0), Vector2D(800, 600))
        
        # Add particle
        ball = world.add_particle(Particle2D(
            position=Vector2D(400, 100),
            mass=1.0
        ))
        
        # Register forces
        world.register_force(ball, Gravity2D(Vector2D(0, 100)))  # Strong gravity
        
        # Run simulation
        for _ in range(100):
            world.update(1/60)
        
        # Ball should have fallen
        assert ball.position.y > 100
        # Ball should be within bounds
        assert ball.position.y <= 600
    
    def test_multiple_particles_with_forces(self):
        """Test simulation with multiple particles."""
        world = PhysicsWorld2D()
        world.set_bounds(Vector2D(0, 0), Vector2D(800, 600))
        
        gravity = Gravity2D(Vector2D(0, 100))
        
        particles = []
        for i in range(5):
            p = world.add_particle(Particle2D(
                position=Vector2D(100 + i * 100, 100),
                mass=1.0
            ))
            world.register_force(p, gravity)
            particles.append(p)
        
        # Run simulation
        for _ in range(50):
            world.step(1/60)
        
        # All particles should have fallen
        for p in particles:
            assert p.position.y > 100
