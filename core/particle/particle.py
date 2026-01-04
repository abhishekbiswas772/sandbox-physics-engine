"""
Particle Physics Implementation
A particle has mass, position, velocity, but no rotation (point mass).
"""

import sys
sys.path.insert(0, '../../chapter_01_math_foundations')

from src.vector2d import Vector2D
from src.vector3d import Vector3D
from src.integrators import PhysicsIntegrator2D, PhysicsIntegrator3D, State2D, State3D


class Particle2D:
    """
    2D Particle with mass and forces.
    
    Represents a point mass that can be affected by forces.
    """
    
    def __init__(self, position: Vector2D = None, velocity: Vector2D = None, 
                 mass: float = 1.0):
        """
        Initialize particle.
        
        Args:
            position: Initial position
            velocity: Initial velocity
            mass: Mass of particle (kg)
        """
        self.position = position or Vector2D.zero()
        self.velocity = velocity or Vector2D.zero()
        self.mass = mass
        
        # Force accumulator
        self.force = Vector2D.zero()
        
        # Damping (air resistance coefficient, 0-1)
        # 1 = no damping, 0.99 = light damping, 0.9 = heavy damping
        self.damping = 0.995
        
        # Inverse mass for optimization (avoid division)
        self.inverse_mass = 1.0 / mass if mass > 0 else 0
        
        # For integration
        self.integrator = PhysicsIntegrator2D('semi_implicit_euler')
        self.id = id(self)  # Unique ID for Verlet integration
    
    def set_mass(self, mass: float):
        """Set mass and update inverse mass."""
        self.mass = mass
        self.inverse_mass = 1.0 / mass if mass > 0 else 0
    
    def is_static(self) -> bool:
        """Check if particle is static (infinite mass)."""
        return self.inverse_mass == 0
    
    def add_force(self, force: Vector2D):
        """
        Add a force to the accumulator.
        
        Args:
            force: Force vector to add (N)
        """
        self.force += force
    
    def clear_forces(self):
        """Clear force accumulator."""
        self.force = Vector2D.zero()
    
    def integrate(self, dt: float):
        """
        Integrate motion for one time step.
        
        Args:
            dt: Time step (seconds)
        """
        if self.is_static():
            return
        
        # Calculate acceleration from forces: F = ma → a = F/m
        acceleration = self.force * self.inverse_mass
        
        # Create state
        state = State2D(self.position, self.velocity)
        
        # Integrate
        new_state = self.integrator.integrate(state, acceleration, dt, self.id)
        
        # Apply damping to velocity
        new_state.velocity *= self.damping ** dt
        
        # Update particle
        self.position = new_state.position
        self.velocity = new_state.velocity
        
        # Clear forces for next frame
        self.clear_forces()
    
    def apply_impulse(self, impulse: Vector2D):
        """
        Apply an impulse (instantaneous velocity change).
        
        Impulse = change in momentum = m * Δv
        
        Args:
            impulse: Impulse vector (kg*m/s)
        """
        if not self.is_static():
            self.velocity += impulse * self.inverse_mass
    
    def kinetic_energy(self) -> float:
        """
        Calculate kinetic energy.
        
        Returns:
            KE = 0.5 * m * v²
        """
        return 0.5 * self.mass * self.velocity.length_squared()
    
    def momentum(self) -> Vector2D:
        """
        Calculate linear momentum.
        
        Returns:
            p = m * v
        """
        return self.velocity * self.mass
    
    def __repr__(self) -> str:
        return f"Particle2D(pos={self.position}, vel={self.velocity}, m={self.mass})"


class Particle3D:
    """
    3D Particle with mass and forces.
    """
    
    def __init__(self, position: Vector3D = None, velocity: Vector3D = None, 
                 mass: float = 1.0):
        """
        Initialize particle.
        
        Args:
            position: Initial position
            velocity: Initial velocity
            mass: Mass of particle (kg)
        """
        self.position = position or Vector3D.zero()
        self.velocity = velocity or Vector3D.zero()
        self.mass = mass
        
        # Force accumulator
        self.force = Vector3D.zero()
        
        # Damping
        self.damping = 0.995
        
        # Inverse mass
        self.inverse_mass = 1.0 / mass if mass > 0 else 0
        
        # For integration
        self.integrator = PhysicsIntegrator3D('semi_implicit_euler')
        self.id = id(self)
    
    def set_mass(self, mass: float):
        """Set mass and update inverse mass."""
        self.mass = mass
        self.inverse_mass = 1.0 / mass if mass > 0 else 0
    
    def is_static(self) -> bool:
        """Check if particle is static."""
        return self.inverse_mass == 0
    
    def add_force(self, force: Vector3D):
        """Add a force to the accumulator."""
        self.force += force
    
    def clear_forces(self):
        """Clear force accumulator."""
        self.force = Vector3D.zero()
    
    def integrate(self, dt: float):
        """Integrate motion for one time step."""
        if self.is_static():
            return
        
        # Calculate acceleration
        acceleration = self.force * self.inverse_mass
        
        # Create state
        state = State3D(self.position, self.velocity)
        
        # Integrate
        new_state = self.integrator.integrate(state, acceleration, dt, self.id)
        
        # Apply damping
        new_state.velocity *= self.damping ** dt
        
        # Update particle
        self.position = new_state.position
        self.velocity = new_state.velocity
        
        # Clear forces
        self.clear_forces()
    
    def apply_impulse(self, impulse: Vector3D):
        """Apply an impulse."""
        if not self.is_static():
            self.velocity += impulse * self.inverse_mass
    
    def kinetic_energy(self) -> float:
        """Calculate kinetic energy."""
        return 0.5 * self.mass * self.velocity.length_squared()
    
    def momentum(self) -> Vector3D:
        """Calculate linear momentum."""
        return self.velocity * self.mass
    
    def __repr__(self) -> str:
        return f"Particle3D(pos={self.position}, vel={self.velocity}, m={self.mass})"


# ===== Particle Collections =====

class ParticleSystem2D:
    """
    Collection of 2D particles that can be simulated together.
    """
    
    def __init__(self):
        self.particles = []
    
    def add_particle(self, particle: Particle2D):
        """Add a particle to the system."""
        self.particles.append(particle)
    
    def remove_particle(self, particle: Particle2D):
        """Remove a particle from the system."""
        if particle in self.particles:
            self.particles.remove(particle)
    
    def update(self, dt: float):
        """Update all particles."""
        for particle in self.particles:
            particle.integrate(dt)
    
    def clear_forces(self):
        """Clear forces on all particles."""
        for particle in self.particles:
            particle.clear_forces()
    
    def total_kinetic_energy(self) -> float:
        """Calculate total kinetic energy of system."""
        return sum(p.kinetic_energy() for p in self.particles)
    
    def total_momentum(self) -> Vector2D:
        """Calculate total momentum of system."""
        total = Vector2D.zero()
        for p in self.particles:
            total += p.momentum()
        return total
    
    def center_of_mass(self) -> Vector2D:
        """Calculate center of mass of system."""
        if not self.particles:
            return Vector2D.zero()
        
        total_mass = sum(p.mass for p in self.particles)
        if total_mass == 0:
            return Vector2D.zero()
        
        com = Vector2D.zero()
        for p in self.particles:
            com += p.position * p.mass
        
        return com / total_mass
    
    def __len__(self) -> int:
        return len(self.particles)
    
    def __iter__(self):
        return iter(self.particles)