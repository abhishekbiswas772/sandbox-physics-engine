"""
Test suite for Particle classes.

Tests Particle2D, Particle3D, ParticleSystem2D, and ParticleSystem3D
including mass, forces, integration, impulses, and collection operations.
"""

import math
import pytest
from core.vectors.vector_2d import Vector2D
from core.vectors.vector_3d import Vector3D
from core.particle.particle import (
    Particle2D,
    Particle3D,
    ParticleSystem2D,
    ParticleSystem3D,
)


# ===== Particle2D Tests =====

class TestParticle2DBasics:
    """Basic Particle2D functionality tests."""
    
    def test_default_initialization(self):
        """Test default particle initialization."""
        p = Particle2D()
        
        assert p.position == Vector2D.zero()
        assert p.velocity == Vector2D.zero()
        assert p.mass == 1.0
        assert p.inverse_mass == 1.0
        assert p.force == Vector2D.zero()
    
    def test_custom_initialization(self):
        """Test particle with custom initial values."""
        p = Particle2D(
            position=Vector2D(100, 200),
            velocity=Vector2D(10, -5),
            mass=2.5
        )
        
        assert p.position == Vector2D(100, 200)
        assert p.velocity == Vector2D(10, -5)
        assert p.mass == 2.5
        assert p.inverse_mass == pytest.approx(0.4)
    
    def test_set_mass(self):
        """Test changing particle mass."""
        p = Particle2D(mass=1.0)
        
        p.set_mass(5.0)
        
        assert p.mass == 5.0
        assert p.inverse_mass == pytest.approx(0.2)
    
    def test_set_zero_mass_makes_static(self):
        """Test that zero mass creates static particle."""
        p = Particle2D(mass=1.0)
        
        p.set_mass(0)
        
        assert p.is_static()
        assert p.inverse_mass == 0
    
    def test_is_static(self):
        """Test static particle detection."""
        p_dynamic = Particle2D(mass=1.0)
        p_static = Particle2D(mass=0)
        
        assert not p_dynamic.is_static()
        assert p_static.is_static()


class TestParticle2DForces:
    """Force-related Particle2D tests."""
    
    def test_add_force(self):
        """Test force accumulation."""
        p = Particle2D()
        
        p.add_force(Vector2D(10, 0))
        p.add_force(Vector2D(0, 5))
        
        assert p.force == Vector2D(10, 5)
    
    def test_clear_forces(self):
        """Test force clearing."""
        p = Particle2D()
        p.add_force(Vector2D(100, 200))
        
        p.clear_forces()
        
        assert p.force == Vector2D.zero()
    
    def test_forces_cleared_after_integrate(self):
        """Test forces are cleared after integration."""
        p = Particle2D()
        p.add_force(Vector2D(10, 0))
        
        p.integrate(0.1)
        
        assert p.force == Vector2D.zero()


class TestParticle2DIntegration:
    """Integration-related Particle2D tests."""
    
    def test_integration_updates_position(self):
        """Test that integration changes position."""
        p = Particle2D(
            position=Vector2D(0, 0),
            velocity=Vector2D(10, 0),
            mass=1.0
        )
        
        p.integrate(1.0)
        
        # Position should change based on velocity
        assert p.position.x > 0
    
    def test_integration_with_force(self):
        """Test integration applies force to velocity."""
        p = Particle2D(
            position=Vector2D(0, 0),
            velocity=Vector2D(0, 0),
            mass=1.0
        )
        p.add_force(Vector2D(10, 0))  # Acceleration = 10 m/s²
        
        p.integrate(1.0)
        
        # Velocity should increase (with some damping)
        assert p.velocity.x > 0
    
    def test_static_particle_doesnt_move(self):
        """Test static particles don't integrate."""
        p = Particle2D(position=Vector2D(0, 0))
        p.set_mass(0)
        p.add_force(Vector2D(1000, 1000))
        
        p.integrate(1.0)
        
        assert p.position == Vector2D.zero()
        assert p.velocity == Vector2D.zero()
    
    def test_damping_reduces_velocity(self):
        """Test velocity damping over time."""
        p = Particle2D(velocity=Vector2D(100, 0))
        p.damping = 0.9  # Strong damping
        
        initial_speed = p.velocity.length()
        p.integrate(1.0)
        final_speed = p.velocity.length()
        
        assert final_speed < initial_speed


class TestParticle2DImpulse:
    """Impulse-related Particle2D tests."""
    
    def test_apply_impulse(self):
        """Test impulse directly changes velocity."""
        p = Particle2D(velocity=Vector2D(0, 0), mass=2.0)
        
        p.apply_impulse(Vector2D(10, 0))
        
        # Δv = impulse * inverse_mass = 10 * 0.5 = 5
        assert p.velocity.x == pytest.approx(5.0)
    
    def test_static_particle_ignores_impulse(self):
        """Test static particles ignore impulses."""
        p = Particle2D()
        p.set_mass(0)
        
        p.apply_impulse(Vector2D(1000, 1000))
        
        assert p.velocity == Vector2D.zero()


class TestParticle2DPhysics:
    """Physics calculation tests for Particle2D."""
    
    def test_kinetic_energy(self):
        """Test kinetic energy calculation."""
        p = Particle2D(velocity=Vector2D(3, 4), mass=2.0)  # speed = 5
        
        ke = p.kinetic_energy()
        
        # KE = 0.5 * m * v² = 0.5 * 2 * 25 = 25
        assert ke == pytest.approx(25.0)
    
    def test_momentum(self):
        """Test momentum calculation."""
        p = Particle2D(velocity=Vector2D(10, 5), mass=3.0)
        
        mom = p.momentum()
        
        # p = m * v
        assert mom == Vector2D(30, 15)
    
    def test_speed(self):
        """Test speed calculation."""
        p = Particle2D(velocity=Vector2D(3, 4))
        
        assert p.speed() == pytest.approx(5.0)


# ===== Particle3D Tests =====

class TestParticle3D:
    """Tests for Particle3D."""
    
    def test_default_initialization(self):
        """Test default 3D particle initialization."""
        p = Particle3D()
        
        assert p.position == Vector3D.zero()
        assert p.velocity == Vector3D.zero()
        assert p.mass == 1.0
    
    def test_custom_initialization(self):
        """Test 3D particle with custom values."""
        p = Particle3D(
            position=Vector3D(1, 2, 3),
            velocity=Vector3D(4, 5, 6),
            mass=2.0
        )
        
        assert p.position == Vector3D(1, 2, 3)
        assert p.velocity == Vector3D(4, 5, 6)
        assert p.mass == 2.0
    
    def test_force_accumulation_3d(self):
        """Test 3D force accumulation."""
        p = Particle3D()
        
        p.add_force(Vector3D(1, 0, 0))
        p.add_force(Vector3D(0, 2, 0))
        p.add_force(Vector3D(0, 0, 3))
        
        assert p.force == Vector3D(1, 2, 3)
    
    def test_integration_3d(self):
        """Test 3D integration."""
        p = Particle3D(velocity=Vector3D(10, 0, 0))
        
        p.integrate(1.0)
        
        assert p.position.x > 0
    
    def test_impulse_3d(self):
        """Test 3D impulse."""
        p = Particle3D(mass=2.0)
        
        p.apply_impulse(Vector3D(10, 20, 30))
        
        assert p.velocity == Vector3D(5, 10, 15)
    
    def test_kinetic_energy_3d(self):
        """Test 3D kinetic energy."""
        p = Particle3D(velocity=Vector3D(3, 4, 0), mass=2.0)
        
        ke = p.kinetic_energy()
        
        assert ke == pytest.approx(25.0)
    
    def test_momentum_3d(self):
        """Test 3D momentum."""
        p = Particle3D(velocity=Vector3D(1, 2, 3), mass=2.0)
        
        mom = p.momentum()
        
        assert mom == Vector3D(2, 4, 6)


# ===== ParticleSystem2D Tests =====

class TestParticleSystem2D:
    """Tests for ParticleSystem2D."""
    
    def test_add_particle(self):
        """Test adding particles to system."""
        system = ParticleSystem2D()
        p = Particle2D()
        
        system.add_particle(p)
        
        assert len(system) == 1
        assert p in system.particles
    
    def test_add_particle_returns_particle(self):
        """Test add_particle returns the particle for chaining."""
        system = ParticleSystem2D()
        
        p = system.add_particle(Particle2D())
        
        assert isinstance(p, Particle2D)
    
    def test_remove_particle(self):
        """Test removing particles from system."""
        system = ParticleSystem2D()
        p = Particle2D()
        system.add_particle(p)
        
        system.remove_particle(p)
        
        assert len(system) == 0
    
    def test_update_integrates_all(self):
        """Test update integrates all particles."""
        system = ParticleSystem2D()
        p1 = Particle2D(velocity=Vector2D(10, 0))
        p2 = Particle2D(velocity=Vector2D(0, 10))
        system.add_particle(p1)
        system.add_particle(p2)
        
        system.update(1.0)
        
        assert p1.position.x > 0
        assert p2.position.y > 0
    
    def test_clear_forces_all(self):
        """Test clearing forces on all particles."""
        system = ParticleSystem2D()
        p1 = Particle2D()
        p2 = Particle2D()
        p1.add_force(Vector2D(10, 0))
        p2.add_force(Vector2D(0, 10))
        system.add_particle(p1)
        system.add_particle(p2)
        
        system.clear_forces()
        
        assert p1.force == Vector2D.zero()
        assert p2.force == Vector2D.zero()
    
    def test_total_kinetic_energy(self):
        """Test total kinetic energy calculation."""
        system = ParticleSystem2D()
        system.add_particle(Particle2D(velocity=Vector2D(10, 0), mass=1.0))  # KE = 50
        system.add_particle(Particle2D(velocity=Vector2D(0, 10), mass=1.0))  # KE = 50
        
        total_ke = system.total_kinetic_energy()
        
        assert total_ke == pytest.approx(100.0)
    
    def test_total_momentum(self):
        """Test total momentum calculation."""
        system = ParticleSystem2D()
        system.add_particle(Particle2D(velocity=Vector2D(10, 0), mass=2.0))
        system.add_particle(Particle2D(velocity=Vector2D(-5, 5), mass=2.0))
        
        total_p = system.total_momentum()
        
        # (20, 0) + (-10, 10) = (10, 10)
        assert total_p == Vector2D(10, 10)
    
    def test_center_of_mass(self):
        """Test center of mass calculation."""
        system = ParticleSystem2D()
        system.add_particle(Particle2D(position=Vector2D(0, 0), mass=1.0))
        system.add_particle(Particle2D(position=Vector2D(10, 0), mass=1.0))
        
        com = system.center_of_mass()
        
        assert com == Vector2D(5, 0)
    
    def test_center_of_mass_weighted(self):
        """Test center of mass with different masses."""
        system = ParticleSystem2D()
        system.add_particle(Particle2D(position=Vector2D(0, 0), mass=1.0))
        system.add_particle(Particle2D(position=Vector2D(10, 0), mass=3.0))
        
        com = system.center_of_mass()
        
        # COM = (0*1 + 10*3) / 4 = 7.5
        assert com.x == pytest.approx(7.5)
    
    def test_iteration(self):
        """Test iterating over particles."""
        system = ParticleSystem2D()
        p1 = Particle2D()
        p2 = Particle2D()
        system.add_particle(p1)
        system.add_particle(p2)
        
        particles = list(system)
        
        assert len(particles) == 2
        assert p1 in particles
        assert p2 in particles
    
    def test_indexing(self):
        """Test accessing particles by index."""
        system = ParticleSystem2D()
        p1 = Particle2D()
        p2 = Particle2D()
        system.add_particle(p1)
        system.add_particle(p2)
        
        assert system[0] == p1
        assert system[1] == p2
    
    def test_clear_system(self):
        """Test clearing all particles."""
        system = ParticleSystem2D()
        system.add_particle(Particle2D())
        system.add_particle(Particle2D())
        
        system.clear()
        
        assert len(system) == 0


# ===== ParticleSystem3D Tests =====

class TestParticleSystem3D:
    """Tests for ParticleSystem3D."""
    
    def test_add_and_remove(self):
        """Test adding and removing 3D particles."""
        system = ParticleSystem3D()
        p = Particle3D()
        
        system.add_particle(p)
        assert len(system) == 1
        
        system.remove_particle(p)
        assert len(system) == 0
    
    def test_update_3d(self):
        """Test updating 3D particle system."""
        system = ParticleSystem3D()
        p = Particle3D(velocity=Vector3D(10, 0, 0))
        system.add_particle(p)
        
        system.update(1.0)
        
        assert p.position.x > 0
    
    def test_total_kinetic_energy_3d(self):
        """Test 3D total kinetic energy."""
        system = ParticleSystem3D()
        system.add_particle(Particle3D(velocity=Vector3D(10, 0, 0), mass=1.0))
        
        assert system.total_kinetic_energy() == pytest.approx(50.0)
    
    def test_total_momentum_3d(self):
        """Test 3D total momentum."""
        system = ParticleSystem3D()
        system.add_particle(Particle3D(velocity=Vector3D(1, 2, 3), mass=2.0))
        
        assert system.total_momentum() == Vector3D(2, 4, 6)
    
    def test_center_of_mass_3d(self):
        """Test 3D center of mass."""
        system = ParticleSystem3D()
        system.add_particle(Particle3D(position=Vector3D(0, 0, 0), mass=1.0))
        system.add_particle(Particle3D(position=Vector3D(10, 10, 10), mass=1.0))
        
        com = system.center_of_mass()
        
        assert com == Vector3D(5, 5, 5)


# ===== Edge Cases =====

class TestParticleEdgeCases:
    """Edge case tests for particles."""
    
    def test_very_small_timestep(self):
        """Test integration with very small timestep."""
        p = Particle2D(velocity=Vector2D(10, 0))
        
        for _ in range(1000):
            p.integrate(0.0001)
        
        # Should still work correctly
        assert p.position.x > 0
    
    def test_very_large_forces(self):
        """Test handling of large forces."""
        p = Particle2D()
        p.add_force(Vector2D(1e10, 1e10))
        
        p.integrate(0.001)
        
        # Should not crash
        assert math.isfinite(p.position.x)
        assert math.isfinite(p.position.y)
    
    def test_negative_mass_treated_as_static(self):
        """Test negative mass creates static particle."""
        p = Particle2D(mass=-5.0)
        
        assert p.is_static()
    
    def test_empty_system_calculations(self):
        """Test calculations on empty system."""
        system = ParticleSystem2D()
        
        assert system.total_kinetic_energy() == 0
        assert system.total_momentum() == Vector2D.zero()
        assert system.center_of_mass() == Vector2D.zero()
    
    def test_single_particle_com(self):
        """Test center of mass with single particle."""
        system = ParticleSystem2D()
        p = Particle2D(position=Vector2D(42, 37))
        system.add_particle(p)
        
        assert system.center_of_mass() == Vector2D(42, 37)
