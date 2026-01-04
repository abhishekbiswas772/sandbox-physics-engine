"""
Force Generators
Reusable components that apply forces to particles.

Force generators implement the "strategy pattern" - they know how to
calculate and apply a specific type of force.
"""

import math
import sys
sys.path.insert(0, '../../chapter_01_math_foundations')

from src.vector2d import Vector2D
from src.vector3d import Vector3D
from .particle import Particle2D, Particle3D


# ===== Base Classes =====

class ForceGenerator2D:
    """Base class for 2D force generators."""
    
    def apply_force(self, particle: Particle2D, dt: float):
        """
        Apply force to a particle.
        
        Args:
            particle: Particle to apply force to
            dt: Time step (may be needed for some forces)
        """
        raise NotImplementedError


class ForceGenerator3D:
    """Base class for 3D force generators."""
    
    def apply_force(self, particle: Particle3D, dt: float):
        """Apply force to a particle."""
        raise NotImplementedError


# ===== 2D Force Generators =====

class Gravity2D(ForceGenerator2D):
    """
    Constant gravity force.
    
    F = m * g
    """
    
    def __init__(self, gravity: Vector2D = None):
        """
        Initialize gravity.
        
        Args:
            gravity: Acceleration due to gravity (m/s²)
                    Default: (0, 9.81) - downward on Earth
        """
        self.gravity = gravity or Vector2D(0, 9.81)
    
    def apply_force(self, particle: Particle2D, dt: float):
        if particle.is_static():
            return
        
        # F = m * g
        force = self.gravity * particle.mass
        particle.add_force(force)


class Drag2D(ForceGenerator2D):
    """
    Drag force (air/fluid resistance).
    
    F = -k * v² * direction
    
    Simpler linear drag: F = -k * v
    """
    
    def __init__(self, k1: float = 0.0, k2: float = 0.0):
        """
        Initialize drag.
        
        Args:
            k1: Linear drag coefficient
            k2: Quadratic drag coefficient
        """
        self.k1 = k1  # Linear drag
        self.k2 = k2  # Quadratic drag
    
    def apply_force(self, particle: Particle2D, dt: float):
        if particle.is_static():
            return
        
        velocity = particle.velocity
        speed = velocity.length()
        
        if speed < 1e-6:
            return
        
        # Drag force opposes motion
        drag_direction = -velocity.normalized()
        
        # F = -(k1 * v + k2 * v²)
        drag_magnitude = self.k1 * speed + self.k2 * speed * speed
        
        drag_force = drag_direction * drag_magnitude
        particle.add_force(drag_force)


class Spring2D(ForceGenerator2D):
    """
    Spring force connecting two particles.
    
    F = -k * (|x| - rest_length) * direction
    Hooke's Law
    """
    
    def __init__(self, other_particle: Particle2D, spring_constant: float, 
                 rest_length: float):
        """
        Initialize spring.
        
        Args:
            other_particle: Particle at other end of spring
            spring_constant: Stiffness (N/m)
            rest_length: Natural length of spring (m)
        """
        self.other = other_particle
        self.k = spring_constant
        self.rest_length = rest_length
    
    def apply_force(self, particle: Particle2D, dt: float):
        # Vector from particle to other
        direction = self.other.position - particle.position
        distance = direction.length()
        
        if distance < 1e-6:
            return
        
        # Spring force magnitude: F = -k * (x - rest_length)
        extension = distance - self.rest_length
        magnitude = -self.k * extension
        
        # Apply force in direction of extension
        force = direction.normalized() * magnitude
        particle.add_force(force)


class Anchor2D(ForceGenerator2D):
    """
    Spring force connecting particle to a fixed anchor point.
    """
    
    def __init__(self, anchor: Vector2D, spring_constant: float, rest_length: float):
        """
        Initialize anchor.
        
        Args:
            anchor: Fixed anchor position
            spring_constant: Stiffness
            rest_length: Natural length
        """
        self.anchor = anchor
        self.k = spring_constant
        self.rest_length = rest_length
    
    def apply_force(self, particle: Particle2D, dt: float):
        direction = self.anchor - particle.position
        distance = direction.length()
        
        if distance < 1e-6:
            return
        
        extension = distance - self.rest_length
        magnitude = -self.k * extension
        
        force = direction.normalized() * magnitude
        particle.add_force(force)


class Buoyancy2D(ForceGenerator2D):
    """
    Buoyancy force (upward force in fluid).
    
    F = -ρ * V * g * depth_factor
    
    Simplified: applies upward force when object is submerged.
    """
    
    def __init__(self, water_height: float, max_depth: float, 
                 liquid_density: float = 1000.0, volume: float = 1.0):
        """
        Initialize buoyancy.
        
        Args:
            water_height: Y coordinate of water surface
            max_depth: Depth at which object is fully submerged
            liquid_density: Density of liquid (kg/m³) - water = 1000
            volume: Volume of object (m³)
        """
        self.water_height = water_height
        self.max_depth = max_depth
        self.liquid_density = liquid_density
        self.volume = volume
    
    def apply_force(self, particle: Particle2D, dt: float):
        # How far below water surface?
        depth = particle.position.y - self.water_height
        
        if depth >= self.max_depth:
            # Fully submerged
            force_magnitude = self.liquid_density * self.volume
            particle.add_force(Vector2D(0, -force_magnitude))
        
        elif depth > 0:
            # Partially submerged
            submersion_ratio = depth / self.max_depth
            force_magnitude = self.liquid_density * self.volume * submersion_ratio
            particle.add_force(Vector2D(0, -force_magnitude))


class ConstantForce2D(ForceGenerator2D):
    """Applies a constant force (like wind)."""
    
    def __init__(self, force: Vector2D):
        self.force = force
    
    def apply_force(self, particle: Particle2D, dt: float):
        particle.add_force(self.force)


class Attractor2D(ForceGenerator2D):
    """
    Gravitational attraction to a point.
    
    F = G * m1 * m2 / r²
    """
    
    def __init__(self, position: Vector2D, mass: float, G: float = 6.674e-11):
        """
        Initialize attractor.
        
        Args:
            position: Position of attractor
            mass: Mass of attractor
            G: Gravitational constant (default: real value)
               For game physics, use much larger value like 1000
        """
        self.position = position
        self.mass = mass
        self.G = G
    
    def apply_force(self, particle: Particle2D, dt: float):
        if particle.is_static():
            return
        
        # Direction to attractor
        direction = self.position - particle.position
        distance_sq = direction.length_squared()
        
        # Avoid singularity
        if distance_sq < 1e-6:
            return
        
        distance = math.sqrt(distance_sq)
        
        # F = G * m1 * m2 / r²
        magnitude = self.G * particle.mass * self.mass / distance_sq
        
        force = direction.normalized() * magnitude
        particle.add_force(force)


class Explosion2D(ForceGenerator2D):
    """
    Explosion force emanating from a point.
    
    Applies impulse-like force radiating outward.
    """
    
    def __init__(self, center: Vector2D, strength: float, radius: float):
        """
        Initialize explosion.
        
        Args:
            center: Explosion center
            strength: Force magnitude
            radius: Effective radius
        """
        self.center = center
        self.strength = strength
        self.radius = radius
    
    def apply_force(self, particle: Particle2D, dt: float):
        if particle.is_static():
            return
        
        # Direction away from explosion
        direction = particle.position - self.center
        distance = direction.length()
        
        if distance > self.radius or distance < 1e-6:
            return
        
        # Force falls off with distance
        falloff = 1.0 - (distance / self.radius)
        magnitude = self.strength * falloff
        
        force = direction.normalized() * magnitude
        particle.add_force(force)


# ===== Force Registry =====

class ForceRegistry2D:
    """
    Manages force generators and their associated particles.
    
    Allows efficient application of forces to multiple particles.
    """
    
    def __init__(self):
        # List of (particle, force_generator) pairs
        self.registrations = []
    
    def register(self, particle: Particle2D, force_gen: ForceGenerator2D):
        """
        Register a force generator to act on a particle.
        
        Args:
            particle: Particle to apply force to
            force_gen: Force generator
        """
        self.registrations.append((particle, force_gen))
    
    def unregister(self, particle: Particle2D, force_gen: ForceGenerator2D):
        """Unregister a force generator from a particle."""
        pair = (particle, force_gen)
        if pair in self.registrations:
            self.registrations.remove(pair)
    
    def clear(self):
        """Clear all registrations."""
        self.registrations.clear()
    
    def update_forces(self, dt: float):
        """
        Apply all registered forces.
        
        Args:
            dt: Time step
        """
        for particle, force_gen in self.registrations:
            force_gen.apply_force(particle, dt)


# ===== 3D Force Generators =====

class Gravity3D(ForceGenerator3D):
    """3D gravity force."""
    
    def __init__(self, gravity: Vector3D = None):
        self.gravity = gravity or Vector3D(0, -9.81, 0)
    
    def apply_force(self, particle: Particle3D, dt: float):
        if particle.is_static():
            return
        
        force = self.gravity * particle.mass
        particle.add_force(force)


class Drag3D(ForceGenerator3D):
    """3D drag force."""
    
    def __init__(self, k1: float = 0.0, k2: float = 0.0):
        self.k1 = k1
        self.k2 = k2
    
    def apply_force(self, particle: Particle3D, dt: float):
        if particle.is_static():
            return
        
        velocity = particle.velocity
        speed = velocity.length()
        
        if speed < 1e-6:
            return
        
        drag_direction = -velocity.normalized()
        drag_magnitude = self.k1 * speed + self.k2 * speed * speed
        
        drag_force = drag_direction * drag_magnitude
        particle.add_force(drag_force)


class Spring3D(ForceGenerator3D):
    """3D spring force."""
    
    def __init__(self, other_particle: Particle3D, spring_constant: float, 
                 rest_length: float):
        self.other = other_particle
        self.k = spring_constant
        self.rest_length = rest_length
    
    def apply_force(self, particle: Particle3D, dt: float):
        direction = self.other.position - particle.position
        distance = direction.length()
        
        if distance < 1e-6:
            return
        
        extension = distance - self.rest_length
        magnitude = -self.k * extension
        
        force = direction.normalized() * magnitude
        particle.add_force(force)