"""
Particle Physics Implementation
===============================

This module provides particle classes for physics simulations. A particle
represents a point mass - an object with mass, position, and velocity,
but no rotation or spatial extent.

Particles are the fundamental building blocks for particle-based physics
simulations. They can be affected by forces, impulses, and constraints.

Key Concepts:
    - Force Accumulation: Forces are added each frame and cleared after integration
    - Inverse Mass: Used for optimization (avoids division) and static particles
    - Damping: Simulates energy loss (air resistance)
    - Static Particles: Have zero inverse mass (infinite mass), don't move

Physics Formulas:
    Newton's Second Law: F = m * a  =>  a = F / m = F * inverse_mass
    Kinetic Energy: KE = 0.5 * m * v²
    Momentum: p = m * v
    Impulse: J = Δp = m * Δv

Classes:
    Particle2D: 2D particle with mass and forces
    Particle3D: 3D particle with mass and forces
    ParticleSystem2D: Collection of 2D particles
    ParticleSystem3D: Collection of 3D particles
"""

from typing import List, Iterator
from core.vectors.vector_2d import Vector2D
from core.vectors.vector_3d import Vector3D
from core.intregators.physics_intregators import PhysicsIntegrator2D, PhysicsIntegrator3D
from core.intregators.states import State2D, State3D


class Particle2D:
    """
    2D Particle with mass and forces.
    
    Represents a point mass in 2D space that can be affected by forces.
    Uses numerical integration to update position and velocity each frame.
    
    The particle maintains a force accumulator that collects all forces
    applied during a frame. After integration, forces are automatically
    cleared for the next frame.
    
    Attributes:
        position (Vector2D): Current position in world space.
        velocity (Vector2D): Current velocity (rate of position change).
        mass (float): Mass of the particle in kg.
        force (Vector2D): Accumulated force for current frame.
        damping (float): Velocity damping factor (0-1, where 1 = no damping).
        inverse_mass (float): 1/mass for optimization and static detection.
        integrator (PhysicsIntegrator2D): Numerical integrator for motion.
        id (int): Unique identifier for Verlet integration state.
    
    Example:
        >>> # Create a particle at position (100, 50) with velocity moving right
        >>> particle = Particle2D(
        ...     position=Vector2D(100, 50),
        ...     velocity=Vector2D(10, 0),
        ...     mass=2.0
        ... )
        >>> 
        >>> # Apply gravity force
        >>> gravity_force = Vector2D(0, particle.mass * 9.81)
        >>> particle.add_force(gravity_force)
        >>> 
        >>> # Integrate motion for one frame (60 FPS)
        >>> particle.integrate(dt=1/60)
        >>> 
        >>> print(particle.position)  # Position has changed
    
    Note:
        Static particles have mass <= 0, which sets inverse_mass to 0.
        These particles will not move regardless of forces applied.
    """
    
    def __init__(self, position: Vector2D = None, velocity: Vector2D = None, 
                 mass: float = 1.0):
        """
        Initialize a 2D particle.
        
        Args:
            position: Initial position in world space.
                     Default: Vector2D(0, 0) - origin
            velocity: Initial velocity.
                     Default: Vector2D(0, 0) - at rest
            mass: Mass of the particle in kg. Must be positive for dynamic
                 particles. Use mass <= 0 for static (immovable) particles.
                 Default: 1.0 kg
        
        Example:
            >>> # Dynamic particle
            >>> ball = Particle2D(Vector2D(100, 100), mass=5.0)
            >>> 
            >>> # Static anchor point (won't move)
            >>> anchor = Particle2D(Vector2D(400, 50))
            >>> anchor.set_mass(0)  # Makes it static
        """
        self.position = position or Vector2D.zero()
        self.velocity = velocity or Vector2D.zero()
        self.mass = mass
        
        # Force accumulator - collects all forces applied this frame
        self.force = Vector2D.zero()
        
        # Damping coefficient (0-1)
        # 1 = no damping, 0.99 = light damping, 0.9 = heavy damping
        # Applied as: velocity *= damping^dt each frame
        self.damping = 0.995
        
        # Inverse mass for optimization (avoids division in hot path)
        # Also used to detect static particles (inverse_mass == 0)
        self.inverse_mass = 1.0 / mass if mass > 0 else 0
        
        # Numerical integrator for motion equations
        self.integrator = PhysicsIntegrator2D('semi_implicit_euler')
        
        # Unique ID for Verlet integration state tracking
        self.id = id(self)
    
    def set_mass(self, mass: float) -> None:
        """
        Set mass and update inverse mass.
        
        Setting mass to 0 or negative makes the particle static (immovable).
        
        Args:
            mass: New mass in kg. Use <= 0 for static particles.
        
        Example:
            >>> particle = Particle2D()
            >>> particle.set_mass(5.0)  # Dynamic, 5 kg
            >>> particle.set_mass(0)    # Now static
        """
        self.mass = mass
        self.inverse_mass = 1.0 / mass if mass > 0 else 0
    
    def is_static(self) -> bool:
        """
        Check if particle is static (infinite/zero mass).
        
        Static particles cannot be moved by forces or impulses.
        They are useful as anchor points for springs or fixed obstacles.
        
        Returns:
            True if the particle is static (inverse_mass == 0).
        
        Example:
            >>> particle = Particle2D(mass=1.0)
            >>> particle.is_static()  # False
            >>> particle.set_mass(0)
            >>> particle.is_static()  # True
        """
        return self.inverse_mass == 0
    
    def add_force(self, force: Vector2D) -> None:
        """
        Add a force to the accumulator.
        
        Forces are accumulated each frame and applied during integration.
        After integration, the accumulator is automatically cleared.
        
        Args:
            force: Force vector to add, in Newtons (kg*m/s²).
        
        Example:
            >>> # Apply multiple forces
            >>> particle.add_force(gravity)      # Gravity
            >>> particle.add_force(wind)         # Wind
            >>> particle.add_force(spring_force) # Spring tension
            >>> # Total force = gravity + wind + spring_force
        """
        self.force += force
    
    def clear_forces(self) -> None:
        """
        Clear the force accumulator.
        
        Called automatically after integration. Can be called manually
        to reset forces without integrating.
        """
        self.force = Vector2D.zero()
    
    def integrate(self, dt: float) -> None:
        """
        Integrate motion for one time step.
        
        Updates position and velocity based on accumulated forces using
        the configured numerical integrator. Applies damping to velocity
        and clears forces after integration.
        
        The integration process:
        1. Calculate acceleration: a = F * inverse_mass
        2. Update velocity and position using integrator
        3. Apply velocity damping
        4. Clear force accumulator
        
        Args:
            dt: Time step in seconds (e.g., 1/60 for 60 FPS).
        
        Example:
            >>> # Simulate at 60 FPS
            >>> particle.add_force(Vector2D(0, 9.81 * particle.mass))
            >>> particle.integrate(1/60)
        
        Note:
            Static particles skip integration entirely.
        """
        if self.is_static():
            return
        
        # Calculate acceleration from forces: F = m * a => a = F / m
        acceleration = self.force * self.inverse_mass
        
        # Create state for integrator
        state = State2D(self.position, self.velocity)
        
        # Integrate using configured method
        new_state = self.integrator.integrate(state, acceleration, dt, self.id)
        
        # Apply velocity damping (energy loss)
        new_state.velocity *= self.damping ** dt
        
        # Update particle state
        self.position = new_state.position
        self.velocity = new_state.velocity
        
        # Clear forces for next frame
        self.clear_forces()
    
    def apply_impulse(self, impulse: Vector2D) -> None:
        """
        Apply an impulse (instantaneous velocity change).
        
        An impulse represents an instantaneous change in momentum.
        Unlike forces which are accumulated and integrated over time,
        impulses directly modify velocity.
        
        Physics:
            Impulse = change in momentum = m * Δv
            Therefore: Δv = Impulse / m = Impulse * inverse_mass
        
        Args:
            impulse: Impulse vector in kg*m/s (Newton-seconds).
        
        Example:
            >>> # Simulate a collision impact
            >>> impact_impulse = Vector2D(100, -50)
            >>> particle.apply_impulse(impact_impulse)
            >>> 
            >>> # Velocity changes immediately (no need to integrate)
        """
        if not self.is_static():
            self.velocity += impulse * self.inverse_mass
    
    def kinetic_energy(self) -> float:
        """
        Calculate kinetic energy.
        
        Returns:
            Kinetic energy in Joules: KE = 0.5 * m * v²
        
        Example:
            >>> particle = Particle2D(velocity=Vector2D(3, 4), mass=2.0)
            >>> ke = particle.kinetic_energy()
            >>> print(ke)  # 25.0 (speed=5, KE = 0.5 * 2 * 25)
        """
        return 0.5 * self.mass * self.velocity.length_squared()
    
    def momentum(self) -> Vector2D:
        """
        Calculate linear momentum.
        
        Returns:
            Momentum vector: p = m * v
        
        Example:
            >>> particle = Particle2D(velocity=Vector2D(10, 0), mass=2.0)
            >>> p = particle.momentum()
            >>> print(p)  # Vector2D(20, 0)
        """
        return self.velocity * self.mass
    
    def speed(self) -> float:
        """
        Calculate current speed (magnitude of velocity).
        
        Returns:
            Speed in m/s.
        """
        return self.velocity.length()
    
    def set_integrator(self, method: str) -> None:
        """
        Change the numerical integration method.
        
        Args:
            method: Integration method name. Options:
                   'euler', 'semi_implicit_euler', 'verlet',
                   'velocity_verlet', 'rk4'
        """
        self.integrator = PhysicsIntegrator2D(method)
    
    def __repr__(self) -> str:
        """Return detailed string representation."""
        return f"Particle2D(pos={self.position}, vel={self.velocity}, m={self.mass})"


class Particle3D:
    """
    3D Particle with mass and forces.
    
    Represents a point mass in 3D space. Similar to Particle2D but with
    an additional Z dimension.
    
    Attributes:
        position (Vector3D): Current position in 3D world space.
        velocity (Vector3D): Current velocity vector.
        mass (float): Mass in kg.
        force (Vector3D): Accumulated force for current frame.
        damping (float): Velocity damping factor (0-1).
        inverse_mass (float): 1/mass for optimization.
        integrator (PhysicsIntegrator3D): Numerical integrator.
        id (int): Unique identifier for Verlet integration.
    
    Example:
        >>> particle = Particle3D(
        ...     position=Vector3D(0, 10, 0),
        ...     velocity=Vector3D(5, 0, 2),
        ...     mass=1.5
        ... )
        >>> particle.add_force(Vector3D(0, -9.81 * particle.mass, 0))
        >>> particle.integrate(dt=0.016)
    """
    
    def __init__(self, position: Vector3D = None, velocity: Vector3D = None, 
                 mass: float = 1.0):
        """
        Initialize a 3D particle.
        
        Args:
            position: Initial position. Default: origin (0, 0, 0)
            velocity: Initial velocity. Default: at rest (0, 0, 0)
            mass: Mass in kg. Use <= 0 for static particles.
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
        
        # Integrator
        self.integrator = PhysicsIntegrator3D('semi_implicit_euler')
        self.id = id(self)
    
    def set_mass(self, mass: float) -> None:
        """Set mass and update inverse mass."""
        self.mass = mass
        self.inverse_mass = 1.0 / mass if mass > 0 else 0
    
    def is_static(self) -> bool:
        """Check if particle is static (infinite mass)."""
        return self.inverse_mass == 0
    
    def add_force(self, force: Vector3D) -> None:
        """Add a force to the accumulator."""
        self.force += force
    
    def clear_forces(self) -> None:
        """Clear the force accumulator."""
        self.force = Vector3D.zero()
    
    def integrate(self, dt: float) -> None:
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
    
    def apply_impulse(self, impulse: Vector3D) -> None:
        """Apply an instantaneous velocity change."""
        if not self.is_static():
            self.velocity += impulse * self.inverse_mass
    
    def kinetic_energy(self) -> float:
        """Calculate kinetic energy: KE = 0.5 * m * v²"""
        return 0.5 * self.mass * self.velocity.length_squared()
    
    def momentum(self) -> Vector3D:
        """Calculate linear momentum: p = m * v"""
        return self.velocity * self.mass
    
    def speed(self) -> float:
        """Calculate current speed."""
        return self.velocity.length()
    
    def set_integrator(self, method: str) -> None:
        """Change the integration method."""
        self.integrator = PhysicsIntegrator3D(method)
    
    def __repr__(self) -> str:
        return f"Particle3D(pos={self.position}, vel={self.velocity}, m={self.mass})"


# ===== Particle Collections =====

class ParticleSystem2D:
    """
    Collection of 2D particles that can be simulated together.
    
    Provides batch operations for managing and simulating multiple particles.
    Useful for particle effects, cloth simulation, and multi-body systems.
    
    Attributes:
        particles (List[Particle2D]): List of particles in the system.
    
    Example:
        >>> system = ParticleSystem2D()
        >>> 
        >>> # Add particles
        >>> for i in range(10):
        ...     p = Particle2D(position=Vector2D(i * 50, 100))
        ...     system.add_particle(p)
        >>> 
        >>> # Update all particles
        >>> system.update(dt=0.016)
        >>> 
        >>> # Get system statistics
        >>> print(f"Total KE: {system.total_kinetic_energy()}")
        >>> print(f"Center of mass: {system.center_of_mass()}")
    """
    
    def __init__(self):
        """Initialize an empty particle system."""
        self.particles: List[Particle2D] = []
    
    def add_particle(self, particle: Particle2D) -> Particle2D:
        """
        Add a particle to the system.
        
        Args:
            particle: Particle to add.
        
        Returns:
            The added particle (for chaining).
        """
        self.particles.append(particle)
        return particle
    
    def remove_particle(self, particle: Particle2D) -> None:
        """
        Remove a particle from the system.
        
        Args:
            particle: Particle to remove.
        """
        if particle in self.particles:
            self.particles.remove(particle)
    
    def update(self, dt: float) -> None:
        """
        Update all particles (integrate motion).
        
        Args:
            dt: Time step in seconds.
        """
        for particle in self.particles:
            particle.integrate(dt)
    
    def clear_forces(self) -> None:
        """Clear forces on all particles."""
        for particle in self.particles:
            particle.clear_forces()
    
    def total_kinetic_energy(self) -> float:
        """
        Calculate total kinetic energy of the system.
        
        Returns:
            Sum of kinetic energies of all particles.
        """
        return sum(p.kinetic_energy() for p in self.particles)
    
    def total_momentum(self) -> Vector2D:
        """
        Calculate total momentum of the system.
        
        Returns:
            Vector sum of all particle momenta.
        """
        total = Vector2D.zero()
        for p in self.particles:
            total += p.momentum()
        return total
    
    def center_of_mass(self) -> Vector2D:
        """
        Calculate center of mass of the system.
        
        Returns:
            Position of the center of mass.
        """
        if not self.particles:
            return Vector2D.zero()
        
        total_mass = sum(p.mass for p in self.particles)
        if total_mass == 0:
            return Vector2D.zero()
        
        com = Vector2D.zero()
        for p in self.particles:
            com += p.position * p.mass
        
        return com / total_mass
    
    def clear(self) -> None:
        """Remove all particles from the system."""
        self.particles.clear()
    
    def __len__(self) -> int:
        """Return number of particles in the system."""
        return len(self.particles)
    
    def __iter__(self) -> Iterator[Particle2D]:
        """Iterate over particles."""
        return iter(self.particles)
    
    def __getitem__(self, index: int) -> Particle2D:
        """Get particle by index."""
        return self.particles[index]


class ParticleSystem3D:
    """
    Collection of 3D particles that can be simulated together.
    
    Provides batch operations for managing and simulating multiple 3D particles.
    
    Attributes:
        particles (List[Particle3D]): List of particles in the system.
    
    Example:
        >>> system = ParticleSystem3D()
        >>> 
        >>> # Add particles in a grid
        >>> for x in range(5):
        ...     for z in range(5):
        ...         p = Particle3D(position=Vector3D(x * 10, 50, z * 10))
        ...         system.add_particle(p)
        >>> 
        >>> # Simulate
        >>> system.update(dt=0.016)
    """
    
    def __init__(self):
        """Initialize an empty 3D particle system."""
        self.particles: List[Particle3D] = []
    
    def add_particle(self, particle: Particle3D) -> Particle3D:
        """
        Add a particle to the system.
        
        Args:
            particle: Particle to add.
        
        Returns:
            The added particle.
        """
        self.particles.append(particle)
        return particle
    
    def remove_particle(self, particle: Particle3D) -> None:
        """Remove a particle from the system."""
        if particle in self.particles:
            self.particles.remove(particle)
    
    def update(self, dt: float) -> None:
        """Integrate all particles."""
        for particle in self.particles:
            particle.integrate(dt)
    
    def clear_forces(self) -> None:
        """Clear forces on all particles."""
        for particle in self.particles:
            particle.clear_forces()
    
    def total_kinetic_energy(self) -> float:
        """Calculate total kinetic energy."""
        return sum(p.kinetic_energy() for p in self.particles)
    
    def total_momentum(self) -> Vector3D:
        """Calculate total momentum."""
        total = Vector3D.zero()
        for p in self.particles:
            total += p.momentum()
        return total
    
    def center_of_mass(self) -> Vector3D:
        """Calculate center of mass."""
        if not self.particles:
            return Vector3D.zero()
        
        total_mass = sum(p.mass for p in self.particles)
        if total_mass == 0:
            return Vector3D.zero()
        
        com = Vector3D.zero()
        for p in self.particles:
            com += p.position * p.mass
        
        return com / total_mass
    
    def clear(self) -> None:
        """Remove all particles."""
        self.particles.clear()
    
    def __len__(self) -> int:
        return len(self.particles)
    
    def __iter__(self) -> Iterator[Particle3D]:
        return iter(self.particles)
    
    def __getitem__(self, index: int) -> Particle3D:
        return self.particles[index]
