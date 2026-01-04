"""
Test suite for Force Generators.

Tests all force generators including gravity, drag, springs, buoyancy,
attractors, and explosions for both 2D and 3D simulations.
"""

import math
import pytest
from core.vectors.vector_2d import Vector2D
from core.vectors.vector_3d import Vector3D
from core.particle.particle import Particle2D, Particle3D
from core.forces.forces import (
    ForceGenerator2D,
    ForceGenerator3D,
    Gravity2D,
    Gravity3D,
    Drag2D,
    Drag3D,
    Spring2D,
    Spring3D,
    Anchor2D,
    Anchor3D,
    Buoyancy2D,
    ConstantForce2D,
    ConstantForce3D,
    Attractor2D,
    Attractor3D,
    Explosion2D,
    ForceRegistry2D,
    ForceRegistry3D,
)


# ===== Gravity Tests =====

class TestGravity2D:
    """Tests for 2D gravity force generator."""
    
    def test_default_gravity(self):
        """Test default Earth gravity (9.81 m/s² downward)."""
        gravity = Gravity2D()
        assert gravity.gravity == Vector2D(0, 9.81)
    
    def test_custom_gravity(self):
        """Test custom gravity vector."""
        gravity = Gravity2D(Vector2D(0, -10))
        assert gravity.gravity == Vector2D(0, -10)
    
    def test_applies_force_based_on_mass(self):
        """Test F = m * g formula."""
        particle = Particle2D(mass=2.0)
        gravity = Gravity2D(Vector2D(0, -10))
        
        gravity.apply_force(particle, dt=0.016)
        
        # F = m * g = 2.0 * -10 = -20
        assert particle.force == Vector2D(0, -20)
    
    def test_static_particle_unaffected(self):
        """Test that static particles receive no force."""
        particle = Particle2D()
        particle.set_mass(0)  # Make static
        gravity = Gravity2D()
        
        gravity.apply_force(particle, dt=0.016)
        
        assert particle.force == Vector2D.zero()
    
    def test_moon_gravity(self):
        """Test Moon gravity (1.62 m/s²)."""
        gravity = Gravity2D(Vector2D(0, 1.62))
        particle = Particle2D(mass=1.0)
        
        gravity.apply_force(particle, dt=0.016)
        
        assert particle.force.y == pytest.approx(1.62)


class TestGravity3D:
    """Tests for 3D gravity force generator."""
    
    def test_default_gravity(self):
        """Test default gravity (Y-down convention)."""
        gravity = Gravity3D()
        assert gravity.gravity == Vector3D(0, -9.81, 0)
    
    def test_applies_force_based_on_mass(self):
        """Test F = m * g in 3D."""
        particle = Particle3D(mass=3.0)
        gravity = Gravity3D(Vector3D(0, -10, 0))
        
        gravity.apply_force(particle, dt=0.016)
        
        assert particle.force == Vector3D(0, -30, 0)


# ===== Drag Tests =====

class TestDrag2D:
    """Tests for 2D drag force generator."""
    
    def test_no_drag_at_rest(self):
        """Test that stationary particles receive no drag."""
        particle = Particle2D(velocity=Vector2D.zero())
        drag = Drag2D(k1=0.5, k2=0.1)
        
        drag.apply_force(particle, dt=0.016)
        
        assert particle.force == Vector2D.zero()
    
    def test_linear_drag_opposes_motion(self):
        """Test that linear drag opposes velocity direction."""
        particle = Particle2D(velocity=Vector2D(10, 0))
        drag = Drag2D(k1=0.5, k2=0.0)
        
        drag.apply_force(particle, dt=0.016)
        
        # Linear drag: F = -k1 * v = -0.5 * 10 = -5
        assert particle.force.x == pytest.approx(-5.0)
        assert particle.force.y == pytest.approx(0.0)
    
    def test_quadratic_drag(self):
        """Test quadratic drag component."""
        particle = Particle2D(velocity=Vector2D(10, 0))
        drag = Drag2D(k1=0.0, k2=0.1)
        
        drag.apply_force(particle, dt=0.016)
        
        # Quadratic drag: F = -k2 * v² = -0.1 * 100 = -10
        assert particle.force.x == pytest.approx(-10.0)
    
    def test_combined_drag(self):
        """Test linear + quadratic drag."""
        particle = Particle2D(velocity=Vector2D(10, 0))
        drag = Drag2D(k1=0.5, k2=0.1)
        
        drag.apply_force(particle, dt=0.016)
        
        # Combined: F = -(0.5 * 10 + 0.1 * 100) = -(5 + 10) = -15
        assert particle.force.x == pytest.approx(-15.0)
    
    def test_drag_direction_in_2d(self):
        """Test drag opposes velocity in any direction."""
        particle = Particle2D(velocity=Vector2D(3, 4))  # speed = 5
        drag = Drag2D(k1=1.0, k2=0.0)
        
        drag.apply_force(particle, dt=0.016)
        
        # Drag magnitude = 5, opposite to velocity
        assert particle.force.length() == pytest.approx(5.0)
        # Should be opposite direction
        assert particle.force.dot(particle.velocity) < 0


class TestDrag3D:
    """Tests for 3D drag force generator."""
    
    def test_drag_opposes_3d_motion(self):
        """Test drag in 3D."""
        particle = Particle3D(velocity=Vector3D(1, 0, 0))
        drag = Drag3D(k1=1.0, k2=0.0)
        
        drag.apply_force(particle, dt=0.016)
        
        assert particle.force.x == pytest.approx(-1.0)
        assert particle.force.y == pytest.approx(0.0)
        assert particle.force.z == pytest.approx(0.0)


# ===== Spring Tests =====

class TestSpring2D:
    """Tests for 2D spring force generator."""
    
    def test_stretched_spring_pulls(self):
        """Test spring force when stretched beyond rest length."""
        p1 = Particle2D(position=Vector2D(0, 0))
        p2 = Particle2D(position=Vector2D(100, 0))
        
        spring = Spring2D(other_particle=p2, spring_constant=10, rest_length=50)
        spring.apply_force(p1, dt=0.016)
        
        # Distance = 100, rest = 50, extension = 50
        # Force = k * extension = 10 * 50 = 500 toward p2
        assert p1.force.x > 0  # Pulls toward p2
    
    def test_compressed_spring_pushes(self):
        """Test spring force when compressed below rest length."""
        p1 = Particle2D(position=Vector2D(0, 0))
        p2 = Particle2D(position=Vector2D(30, 0))
        
        spring = Spring2D(other_particle=p2, spring_constant=10, rest_length=50)
        p1.force = Vector2D.zero()  # Reset
        spring.apply_force(p1, dt=0.016)
        
        # Distance = 30, rest = 50, extension = -20
        # Force pushes p1 away from p2 (negative x)
        assert p1.force.x < 0
    
    def test_spring_at_rest_length(self):
        """Test no force at rest length."""
        p1 = Particle2D(position=Vector2D(0, 0))
        p2 = Particle2D(position=Vector2D(50, 0))
        
        spring = Spring2D(other_particle=p2, spring_constant=10, rest_length=50)
        spring.apply_force(p1, dt=0.016)
        
        # At rest length, force should be zero
        assert p1.force.length() == pytest.approx(0.0, abs=1e-6)


class TestSpring3D:
    """Tests for 3D spring force generator."""
    
    def test_spring_force_in_3d(self):
        """Test spring force in 3D space."""
        p1 = Particle3D(position=Vector3D(0, 0, 0))
        p2 = Particle3D(position=Vector3D(10, 0, 0))
        
        spring = Spring3D(other_particle=p2, spring_constant=5, rest_length=5)
        spring.apply_force(p1, dt=0.016)
        
        # Extension = 10 - 5 = 5
        # Force = 5 * 5 = 25 toward p2
        assert p1.force.x == pytest.approx(25.0)


# ===== Anchor Tests =====

class TestAnchor2D:
    """Tests for 2D anchor spring."""
    
    def test_anchor_pulls_toward_point(self):
        """Test anchor spring pulls particle toward fixed point."""
        particle = Particle2D(position=Vector2D(0, 0))
        anchor = Anchor2D(anchor=Vector2D(100, 0), spring_constant=10, rest_length=50)
        
        anchor.apply_force(particle, dt=0.016)
        
        # Distance = 100, rest = 50, extension = 50
        # Force = k * extension = 500 toward anchor
        assert particle.force.x > 0


class TestAnchor3D:
    """Tests for 3D anchor spring."""
    
    def test_anchor_force_in_3d(self):
        """Test 3D anchor spring."""
        particle = Particle3D(position=Vector3D(0, 0, 0))
        anchor = Anchor3D(anchor=Vector3D(10, 0, 0), spring_constant=10, rest_length=5)
        
        anchor.apply_force(particle, dt=0.016)
        
        # Extension = 10 - 5 = 5, Force = 50
        assert particle.force.x == pytest.approx(50.0)


# ===== Buoyancy Tests =====

class TestBuoyancy2D:
    """Tests for 2D buoyancy force generator."""
    
    def test_no_force_above_water(self):
        """Test no buoyancy force when above water surface."""
        particle = Particle2D(position=Vector2D(0, 100))  # Above water
        buoyancy = Buoyancy2D(
            water_height=200, max_depth=50, liquid_density=1000, volume=0.1
        )
        
        buoyancy.apply_force(particle, dt=0.016)
        
        assert particle.force == Vector2D.zero()
    
    def test_partial_submersion(self):
        """Test partial buoyancy when partially submerged."""
        particle = Particle2D(position=Vector2D(0, 225))  # 25 below surface
        buoyancy = Buoyancy2D(
            water_height=200, max_depth=50, liquid_density=1000, volume=0.1
        )
        
        buoyancy.apply_force(particle, dt=0.016)
        
        # Submersion ratio = 25/50 = 0.5
        # Force = 1000 * 0.1 * 0.5 = 50 upward
        assert particle.force.y == pytest.approx(-50.0)
    
    def test_full_submersion(self):
        """Test full buoyancy when fully submerged."""
        particle = Particle2D(position=Vector2D(0, 300))  # 100 below surface
        buoyancy = Buoyancy2D(
            water_height=200, max_depth=50, liquid_density=1000, volume=0.1
        )
        
        buoyancy.apply_force(particle, dt=0.016)
        
        # Fully submerged: Force = 1000 * 0.1 = 100 upward
        assert particle.force.y == pytest.approx(-100.0)


# ===== Constant Force Tests =====

class TestConstantForce2D:
    """Tests for 2D constant force."""
    
    def test_applies_constant_force(self):
        """Test constant force is applied unchanged."""
        particle = Particle2D()
        wind = ConstantForce2D(Vector2D(50, -10))
        
        wind.apply_force(particle, dt=0.016)
        
        assert particle.force == Vector2D(50, -10)


class TestConstantForce3D:
    """Tests for 3D constant force."""
    
    def test_applies_constant_3d_force(self):
        """Test constant 3D force."""
        particle = Particle3D()
        force = ConstantForce3D(Vector3D(10, 20, 30))
        
        force.apply_force(particle, dt=0.016)
        
        assert particle.force == Vector3D(10, 20, 30)


# ===== Attractor Tests =====

class TestAttractor2D:
    """Tests for 2D gravitational attractor."""
    
    def test_attracts_toward_center(self):
        """Test particles are attracted toward attractor."""
        particle = Particle2D(position=Vector2D(100, 0), mass=1.0)
        attractor = Attractor2D(position=Vector2D(0, 0), mass=1000, G=1.0)
        
        attractor.apply_force(particle, dt=0.016)
        
        # Force should point toward attractor (negative x)
        assert particle.force.x < 0
    
    def test_inverse_square_falloff(self):
        """Test force follows inverse square law."""
        particle1 = Particle2D(position=Vector2D(10, 0), mass=1.0)
        particle2 = Particle2D(position=Vector2D(20, 0), mass=1.0)
        
        attractor = Attractor2D(position=Vector2D(0, 0), mass=1000, G=1.0)
        
        attractor.apply_force(particle1, dt=0.016)
        force1 = particle1.force.length()
        
        attractor.apply_force(particle2, dt=0.016)
        force2 = particle2.force.length()
        
        # At 2x distance, force should be 1/4
        assert force1 / force2 == pytest.approx(4.0, rel=0.01)


class TestAttractor3D:
    """Tests for 3D gravitational attractor."""
    
    def test_3d_attraction(self):
        """Test 3D attraction."""
        particle = Particle3D(position=Vector3D(10, 0, 0), mass=1.0)
        attractor = Attractor3D(position=Vector3D(0, 0, 0), mass=1000, G=1.0)
        
        attractor.apply_force(particle, dt=0.016)
        
        assert particle.force.x < 0  # Attracted toward origin


# ===== Explosion Tests =====

class TestExplosion2D:
    """Tests for 2D explosion force generator."""
    
    def test_pushes_particles_outward(self):
        """Test explosion pushes particles away from center."""
        particle = Particle2D(position=Vector2D(50, 0))
        explosion = Explosion2D(center=Vector2D(0, 0), strength=1000, radius=100)
        
        explosion.apply_force(particle, dt=0.016)
        
        # Should push away from center (positive x)
        assert particle.force.x > 0
    
    def test_no_force_outside_radius(self):
        """Test no force outside explosion radius."""
        particle = Particle2D(position=Vector2D(200, 0))
        explosion = Explosion2D(center=Vector2D(0, 0), strength=1000, radius=100)
        
        explosion.apply_force(particle, dt=0.016)
        
        assert particle.force == Vector2D.zero()
    
    def test_force_falloff_with_distance(self):
        """Test explosion force falls off with distance."""
        p_close = Particle2D(position=Vector2D(25, 0))
        p_far = Particle2D(position=Vector2D(75, 0))
        
        explosion = Explosion2D(center=Vector2D(0, 0), strength=1000, radius=100)
        
        explosion.apply_force(p_close, dt=0.016)
        force_close = p_close.force.length()
        
        explosion.apply_force(p_far, dt=0.016)
        force_far = p_far.force.length()
        
        # Closer particle should feel stronger force
        assert force_close > force_far
    
    def test_static_particle_unaffected(self):
        """Test static particles are unaffected by explosion."""
        particle = Particle2D(position=Vector2D(50, 0))
        particle.set_mass(0)  # Static
        explosion = Explosion2D(center=Vector2D(0, 0), strength=1000, radius=100)
        
        explosion.apply_force(particle, dt=0.016)
        
        assert particle.force == Vector2D.zero()


# ===== Force Registry Tests =====

class TestForceRegistry2D:
    """Tests for 2D force registry."""
    
    def test_register_and_apply_force(self):
        """Test basic force registration and application."""
        registry = ForceRegistry2D()
        particle = Particle2D(mass=1.0)
        gravity = Gravity2D(Vector2D(0, -10))
        
        registry.register(particle, gravity)
        registry.update_forces(dt=0.016)
        
        assert particle.force == Vector2D(0, -10)
    
    def test_multiple_forces_on_same_particle(self):
        """Test multiple forces accumulate on same particle."""
        registry = ForceRegistry2D()
        particle = Particle2D(mass=1.0)
        
        gravity = Gravity2D(Vector2D(0, -10))
        wind = ConstantForce2D(Vector2D(5, 0))
        
        registry.register(particle, gravity)
        registry.register(particle, wind)
        registry.update_forces(dt=0.016)
        
        assert particle.force == Vector2D(5, -10)
    
    def test_unregister_force(self):
        """Test unregistering a force."""
        registry = ForceRegistry2D()
        particle = Particle2D()
        gravity = Gravity2D()
        
        registry.register(particle, gravity)
        registry.unregister(particle, gravity)
        
        assert len(registry) == 0
    
    def test_unregister_particle(self):
        """Test removing all forces for a particle."""
        registry = ForceRegistry2D()
        particle = Particle2D()
        
        registry.register(particle, Gravity2D())
        registry.register(particle, ConstantForce2D(Vector2D(1, 0)))
        
        registry.unregister_particle(particle)
        
        assert len(registry) == 0
    
    def test_unregister_force_generator(self):
        """Test removing a force generator from all particles."""
        registry = ForceRegistry2D()
        p1 = Particle2D()
        p2 = Particle2D()
        gravity = Gravity2D()
        
        registry.register(p1, gravity)
        registry.register(p2, gravity)
        
        registry.unregister_force(gravity)
        
        assert len(registry) == 0
    
    def test_clear_registry(self):
        """Test clearing all registrations."""
        registry = ForceRegistry2D()
        registry.register(Particle2D(), Gravity2D())
        registry.register(Particle2D(), Gravity2D())
        
        registry.clear()
        
        assert len(registry) == 0


class TestForceRegistry3D:
    """Tests for 3D force registry."""
    
    def test_3d_force_registration(self):
        """Test 3D force registry works."""
        registry = ForceRegistry3D()
        particle = Particle3D(mass=1.0)
        gravity = Gravity3D(Vector3D(0, -10, 0))
        
        registry.register(particle, gravity)
        registry.update_forces(dt=0.016)
        
        assert particle.force == Vector3D(0, -10, 0)


# ===== Edge Cases =====

class TestForceEdgeCases:
    """Tests for edge cases and error conditions."""
    
    def test_very_small_velocity_drag(self):
        """Test drag with near-zero velocity doesn't cause issues."""
        particle = Particle2D(velocity=Vector2D(1e-10, 1e-10))
        drag = Drag2D(k1=1.0, k2=0.1)
        
        drag.apply_force(particle, dt=0.016)
        
        # Should not crash, force should be zero or very small
        assert particle.force.length() < 1e-6
    
    def test_coincident_particles_spring(self):
        """Test spring with particles at same position."""
        p1 = Particle2D(position=Vector2D(0, 0))
        p2 = Particle2D(position=Vector2D(0, 0))
        
        spring = Spring2D(other_particle=p2, spring_constant=10, rest_length=50)
        spring.apply_force(p1, dt=0.016)
        
        # Should not crash, force should be zero
        assert p1.force == Vector2D.zero()
    
    def test_attractor_at_same_position(self):
        """Test attractor when particle is at attractor position."""
        particle = Particle2D(position=Vector2D(0, 0), mass=1.0)
        attractor = Attractor2D(position=Vector2D(0, 0), mass=1000, G=1.0)
        
        attractor.apply_force(particle, dt=0.016)
        
        # Should not crash or produce infinite force
        assert particle.force == Vector2D.zero()
