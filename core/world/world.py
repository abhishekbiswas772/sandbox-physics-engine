"""
Physics World
Manages the entire physics simulation environment.
"""

import sys
sys.path.insert(0, '../../chapter_01_math_foundations')

from src.vector2d import Vector2D
from .particle import Particle2D, ParticleSystem2D
from .forces import ForceRegistry2D, ForceGenerator2D


class PhysicsWorld2D:
    """
    Complete 2D physics simulation environment.
    
    Manages particles, forces, and simulation loop.
    """
    
    def __init__(self, gravity: Vector2D = None):
        """
        Initialize physics world.
        
        Args:
            gravity: Global gravity vector (default: Earth gravity downward)
        """
        # Particle management
        self.particle_system = ParticleSystem2D()
        
        # Force management
        self.force_registry = ForceRegistry2D()
        
        # World boundaries (optional)
        self.bounds_min = None
        self.bounds_max = None
        
        # Default gravity
        self.gravity = gravity or Vector2D(0, 9.81)
        
        # Time management
        self.time = 0.0
        self.fixed_dt = 1.0 / 60.0  # 60 Hz simulation
        self.accumulator = 0.0
        
        # Statistics
        self.step_count = 0
    
    def set_bounds(self, min_pos: Vector2D, max_pos: Vector2D):
        """
        Set world boundaries.
        
        Args:
            min_pos: Minimum corner
            max_pos: Maximum corner
        """
        self.bounds_min = min_pos
        self.bounds_max = max_pos
    
    def add_particle(self, particle: Particle2D) -> Particle2D:
        """
        Add a particle to the world.
        
        Args:
            particle: Particle to add
            
        Returns:
            The added particle (for chaining)
        """
        self.particle_system.add_particle(particle)
        return particle
    
    def remove_particle(self, particle: Particle2D):
        """Remove a particle from the world."""
        self.particle_system.remove_particle(particle)
    
    def register_force(self, particle: Particle2D, force_gen: ForceGenerator2D):
        """
        Register a force generator for a particle.
        
        Args:
            particle: Particle to apply force to
            force_gen: Force generator
        """
        self.force_registry.register(particle, force_gen)
    
    def clear_forces(self):
        """Clear all force registrations."""
        self.force_registry.clear()
    
    def apply_bounds(self, particle: Particle2D, restitution: float = 0.8):
        """
        Apply boundary constraints to a particle.
        
        Args:
            particle: Particle to constrain
            restitution: Bounciness (0 = no bounce, 1 = perfect bounce)
        """
        if self.bounds_min is None or self.bounds_max is None:
            return
        
        # Check X bounds
        if particle.position.x < self.bounds_min.x:
            particle.position.x = self.bounds_min.x
            if particle.velocity.x < 0:
                particle.velocity.x *= -restitution
        
        elif particle.position.x > self.bounds_max.x:
            particle.position.x = self.bounds_max.x
            if particle.velocity.x > 0:
                particle.velocity.x *= -restitution
        
        # Check Y bounds
        if particle.position.y < self.bounds_min.y:
            particle.position.y = self.bounds_min.y
            if particle.velocity.y < 0:
                particle.velocity.y *= -restitution
        
        elif particle.position.y > self.bounds_max.y:
            particle.position.y = self.bounds_max.y
            if particle.velocity.y > 0:
                particle.velocity.y *= -restitution
    
    def step(self, dt: float):
        """
        Advance simulation by one time step.
        
        Args:
            dt: Time step (seconds)
        """
        # 1. Apply all forces
        self.force_registry.update_forces(dt)
        
        # 2. Integrate all particles
        for particle in self.particle_system:
            particle.integrate(dt)
        
        # 3. Apply boundary constraints
        if self.bounds_min is not None:
            for particle in self.particle_system:
                self.apply_bounds(particle)
        
        # Update time
        self.time += dt
        self.step_count += 1
    
    def update(self, dt: float, max_steps: int = 5):
        """
        Update simulation with fixed timestep.
        
        Uses accumulator to ensure stable fixed timestep.
        
        Args:
            dt: Frame time (variable)
            max_steps: Maximum substeps per frame
        """
        # Add frame time to accumulator
        self.accumulator += dt
        
        # Limit maximum accumulated time to prevent spiral of death
        if self.accumulator > self.fixed_dt * max_steps:
            self.accumulator = self.fixed_dt * max_steps
        
        # Process fixed timesteps
        steps_taken = 0
        while self.accumulator >= self.fixed_dt and steps_taken < max_steps:
            self.step(self.fixed_dt)
            self.accumulator -= self.fixed_dt
            steps_taken += 1
    
    def get_total_energy(self) -> float:
        """Calculate total kinetic energy in the system."""
        return self.particle_system.total_kinetic_energy()
    
    def get_total_momentum(self) -> Vector2D:
        """Calculate total momentum in the system."""
        return self.particle_system.total_momentum()
    
    def get_center_of_mass(self) -> Vector2D:
        """Calculate center of mass of all particles."""
        return self.particle_system.center_of_mass()
    
    def clear(self):
        """Clear all particles and forces."""
        self.particle_system.particles.clear()
        self.force_registry.clear()
        self.time = 0.0
        self.step_count = 0
        self.accumulator = 0.0
    
    def get_particles(self):
        """Get list of all particles."""
        return self.particle_system.particles
    
    def particle_count(self) -> int:
        """Get number of particles in world."""
        return len(self.particle_system)
    
    def __repr__(self) -> str:
        return (f"PhysicsWorld2D(particles={self.particle_count()}, "
                f"time={self.time:.2f}s, steps={self.step_count})")


# ===== Preset World Configurations =====

def create_gravity_world(gravity_strength: float = 9.81) -> PhysicsWorld2D:
    """
    Create a world with Earth-like gravity.
    
    Args:
        gravity_strength: Gravity magnitude (default: 9.81 m/s²)
        
    Returns:
        Configured physics world
    """
    return PhysicsWorld2D(gravity=Vector2D(0, gravity_strength))


def create_zero_gravity_world() -> PhysicsWorld2D:
    """
    Create a world with no gravity (space simulation).
    
    Returns:
        Physics world with zero gravity
    """
    return PhysicsWorld2D(gravity=Vector2D(0, 0))


def create_moon_world() -> PhysicsWorld2D:
    """
    Create a world with Moon gravity (1.62 m/s²).
    
    Returns:
        Physics world with lunar gravity
    """
    return PhysicsWorld2D(gravity=Vector2D(0, 1.62))