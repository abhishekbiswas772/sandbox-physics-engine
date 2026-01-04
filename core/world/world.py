"""
Physics World Module
====================

Manages complete physics simulation environments. A physics world combines
particles, forces, and constraints into a unified simulation that can be
stepped forward in time.

Key Features:
    - Particle management (add/remove/iterate)
    - Force registration and batch application
    - World boundary constraints with bounce
    - Fixed timestep simulation for stability
    - Energy and momentum tracking

Simulation Loop:
    1. Apply forces to particles (via force registry)
    2. Integrate particle motion (update positions/velocities)
    3. Apply constraints (boundaries, collisions)
    4. Update simulation time

Fixed Timestep:
    The world uses an accumulator-based fixed timestep approach:
    - Physics runs at a fixed rate (default 60 Hz)
    - Variable frame times are accumulated
    - Multiple physics steps run if needed to catch up
    - Maximum substeps prevent "spiral of death"
"""

from typing import List, Optional
from core.vectors.vector_2d import Vector2D
from core.vectors.vector_3d import Vector3D
from core.particle.particle import Particle2D, Particle3D, ParticleSystem2D, ParticleSystem3D
from core.forces.forces import ForceRegistry2D, ForceRegistry3D, ForceGenerator2D, ForceGenerator3D


class PhysicsWorld2D:
    """
    Complete 2D physics simulation environment.
    
    Manages particles, forces, boundaries, and the simulation loop.
    Provides a high-level API for setting up and running physics simulations.
    
    Attributes:
        particle_system (ParticleSystem2D): Container for all particles.
        force_registry (ForceRegistry2D): Manages force-particle associations.
        bounds_min (Vector2D): Minimum corner of world boundaries (optional).
        bounds_max (Vector2D): Maximum corner of world boundaries (optional).
        gravity (Vector2D): Global gravity vector (reference only).
        time (float): Total simulation time elapsed.
        fixed_dt (float): Fixed timestep for physics (default: 1/60).
        accumulator (float): Accumulated time for fixed timestep.
        step_count (int): Number of physics steps taken.
    
    Example:
        >>> from core.world import PhysicsWorld2D
        >>> from core.particle import Particle2D
        >>> from core.forces import Gravity2D
        >>> from core.vectors import Vector2D
        >>> 
        >>> # Create world
        >>> world = PhysicsWorld2D()
        >>> world.set_bounds(Vector2D(0, 0), Vector2D(800, 600))
        >>> 
        >>> # Add a ball
        >>> ball = world.add_particle(
        ...     Particle2D(position=Vector2D(400, 100), mass=1.0)
        ... )
        >>> 
        >>> # Add gravity
        >>> world.register_force(ball, Gravity2D())
        >>> 
        >>> # Game loop
        >>> while running:
        ...     world.update(frame_time)  # Fixed timestep internally
        ...     render(world.get_particles())
    
    Note:
        Use update() for variable framerate games (handles fixed timestep).
        Use step() for fixed framerate or manual control.
    """
    
    def __init__(self, gravity: Vector2D = None):
        """
        Initialize physics world.
        
        Args:
            gravity: Global gravity vector (stored for reference).
                    Default: Vector2D(0, 9.81) - Earth gravity (Y-down).
                    
                    Note: This doesn't automatically apply gravity!
                    You still need to register a Gravity2D force generator.
        
        Example:
            >>> # Standard Earth gravity
            >>> world = PhysicsWorld2D()
            >>> 
            >>> # Moon gravity
            >>> moon_world = PhysicsWorld2D(gravity=Vector2D(0, 1.62))
            >>> 
            >>> # Space (no gravity reference)
            >>> space = PhysicsWorld2D(gravity=Vector2D(0, 0))
        """
        # Particle management
        self.particle_system = ParticleSystem2D()
        
        # Force management
        self.force_registry = ForceRegistry2D()
        
        # World boundaries (optional)
        self.bounds_min: Optional[Vector2D] = None
        self.bounds_max: Optional[Vector2D] = None
        
        # Reference gravity (informational)
        self.gravity = gravity or Vector2D(0, 9.81)
        
        # Time management
        self.time = 0.0
        self.fixed_dt = 1.0 / 60.0  # 60 Hz simulation
        self.accumulator = 0.0
        
        # Statistics
        self.step_count = 0
    
    def set_bounds(self, min_pos: Vector2D, max_pos: Vector2D) -> None:
        """
        Set world boundaries for particle containment.
        
        Particles will bounce off these boundaries during simulation.
        
        Args:
            min_pos: Minimum corner (typically top-left in screen coords).
            max_pos: Maximum corner (typically bottom-right in screen coords).
        
        Example:
            >>> # Full HD screen bounds
            >>> world.set_bounds(Vector2D(0, 0), Vector2D(1920, 1080))
            >>> 
            >>> # Game world with margins
            >>> world.set_bounds(Vector2D(50, 50), Vector2D(750, 550))
        """
        self.bounds_min = min_pos
        self.bounds_max = max_pos
    
    def clear_bounds(self) -> None:
        """Remove world boundaries (particles can escape)."""
        self.bounds_min = None
        self.bounds_max = None
    
    def add_particle(self, particle: Particle2D) -> Particle2D:
        """
        Add a particle to the world.
        
        Args:
            particle: Particle to add.
            
        Returns:
            The added particle (for method chaining).
        
        Example:
            >>> ball = world.add_particle(
            ...     Particle2D(position=Vector2D(100, 100), mass=2.0)
            ... )
            >>> # ball is now managed by the world
        """
        self.particle_system.add_particle(particle)
        return particle
    
    def remove_particle(self, particle: Particle2D) -> None:
        """
        Remove a particle from the world.
        
        Also removes all force registrations for this particle.
        
        Args:
            particle: Particle to remove.
        """
        self.particle_system.remove_particle(particle)
        self.force_registry.unregister_particle(particle)
    
    def register_force(self, particle: Particle2D, force_gen: ForceGenerator2D) -> None:
        """
        Register a force generator for a particle.
        
        Args:
            particle: Particle to apply force to.
            force_gen: Force generator that will calculate the force.
        
        Example:
            >>> # Apply gravity to a particle
            >>> world.register_force(ball, Gravity2D())
            >>> 
            >>> # Apply drag to slow it down
            >>> world.register_force(ball, Drag2D(k1=0.1, k2=0.01))
            >>> 
            >>> # Multiple forces are accumulated automatically
        """
        self.force_registry.register(particle, force_gen)
    
    def unregister_force(self, particle: Particle2D, force_gen: ForceGenerator2D) -> None:
        """
        Unregister a specific force from a particle.
        
        Args:
            particle: Particle to remove force from.
            force_gen: Force generator to remove.
        """
        self.force_registry.unregister(particle, force_gen)
    
    def clear_forces(self) -> None:
        """Clear all force registrations."""
        self.force_registry.clear()
    
    def apply_bounds(self, particle: Particle2D, restitution: float = 0.8) -> None:
        """
        Apply boundary constraints to a particle (make it bounce).
        
        Args:
            particle: Particle to constrain.
            restitution: Coefficient of restitution (bounciness).
                        0.0 = no bounce (stops at wall)
                        1.0 = perfect bounce (no energy loss)
                        0.8 = typical ball bounce
        
        Note:
            Called automatically during step() if bounds are set.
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
    
    def step(self, dt: float) -> None:
        """
        Advance simulation by one time step.
        
        This is a single physics update:
        1. Apply all registered forces
        2. Integrate particle motion
        3. Apply boundary constraints
        
        Args:
            dt: Time step in seconds.
        
        Example:
            >>> # Manual fixed timestep loop
            >>> dt = 1/60
            >>> while running:
            ...     world.step(dt)
        
        Note:
            For variable framerate, use update() instead.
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
    
    def update(self, dt: float, max_steps: int = 5) -> int:
        """
        Update simulation with fixed timestep (variable framerate safe).
        
        Uses an accumulator to ensure stable fixed timestep physics
        regardless of varying frame times. This prevents physics
        instability from large time steps.
        
        Args:
            dt: Frame time in seconds (can vary).
            max_steps: Maximum substeps per frame to prevent spiral of death.
        
        Returns:
            Number of physics steps taken this frame.
        
        Example:
            >>> # In game loop with variable framerate
            >>> frame_time = clock.tick() / 1000.0  # Convert ms to seconds
            >>> steps = world.update(frame_time)
            >>> print(f"Took {steps} physics steps this frame")
        
        Note:
            If the game is running slow, we may need multiple physics
            steps per frame to catch up. max_steps limits this to
            prevent the "spiral of death" where catching up takes so
            long that we fall further behind.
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
        
        return steps_taken
    
    def get_interpolation_alpha(self) -> float:
        """
        Get interpolation factor for rendering between physics steps.
        
        When using fixed timestep, there may be leftover time in the
        accumulator. This alpha can be used to interpolate rendering
        between the previous and current physics state for smoother visuals.
        
        Returns:
            Alpha in range [0, 1] where 0 = previous state, 1 = current state.
        """
        return self.accumulator / self.fixed_dt
    
    def get_total_energy(self) -> float:
        """
        Calculate total kinetic energy in the system.
        
        Returns:
            Sum of kinetic energies of all particles in Joules.
        """
        return self.particle_system.total_kinetic_energy()
    
    def get_total_momentum(self) -> Vector2D:
        """
        Calculate total momentum in the system.
        
        Returns:
            Vector sum of all particle momenta.
        """
        return self.particle_system.total_momentum()
    
    def get_center_of_mass(self) -> Vector2D:
        """
        Calculate center of mass of all particles.
        
        Returns:
            Position of the system's center of mass.
        """
        return self.particle_system.center_of_mass()
    
    def clear(self) -> None:
        """
        Clear all particles and forces, reset time.
        
        Resets the world to its initial empty state.
        """
        self.particle_system.particles.clear()
        self.force_registry.clear()
        self.time = 0.0
        self.step_count = 0
        self.accumulator = 0.0
    
    def get_particles(self) -> List[Particle2D]:
        """
        Get list of all particles.
        
        Returns:
            List of particles in the world.
        """
        return self.particle_system.particles
    
    def particle_count(self) -> int:
        """
        Get number of particles in world.
        
        Returns:
            Number of particles.
        """
        return len(self.particle_system)
    
    def set_fixed_timestep(self, hz: float) -> None:
        """
        Set the fixed timestep frequency.
        
        Args:
            hz: Simulation frequency in Hertz (steps per second).
        
        Example:
            >>> world.set_fixed_timestep(120)  # 120 Hz physics
        """
        self.fixed_dt = 1.0 / hz
    
    def __repr__(self) -> str:
        return (f"PhysicsWorld2D(particles={self.particle_count()}, "
                f"time={self.time:.2f}s, steps={self.step_count})")


class PhysicsWorld3D:
    """
    Complete 3D physics simulation environment.
    
    Similar to PhysicsWorld2D but for 3D simulations.
    
    Attributes:
        particle_system (ParticleSystem3D): Container for 3D particles.
        force_registry (ForceRegistry3D): Manages 3D force-particle associations.
        bounds_min (Vector3D): Minimum corner of world boundaries.
        bounds_max (Vector3D): Maximum corner of world boundaries.
        gravity (Vector3D): Reference gravity vector.
        time (float): Simulation time.
        fixed_dt (float): Fixed timestep.
        step_count (int): Number of steps taken.
    
    Example:
        >>> world = PhysicsWorld3D()
        >>> world.set_bounds(Vector3D(-100, 0, -100), Vector3D(100, 200, 100))
        >>> 
        >>> ball = world.add_particle(
        ...     Particle3D(position=Vector3D(0, 100, 0))
        ... )
        >>> world.register_force(ball, Gravity3D())
        >>> 
        >>> world.update(1/60)
    """
    
    def __init__(self, gravity: Vector3D = None):
        """
        Initialize 3D physics world.
        
        Args:
            gravity: Reference gravity vector (Y-down convention).
                    Default: Vector3D(0, -9.81, 0)
        """
        self.particle_system = ParticleSystem3D()
        self.force_registry = ForceRegistry3D()
        
        self.bounds_min: Optional[Vector3D] = None
        self.bounds_max: Optional[Vector3D] = None
        
        self.gravity = gravity or Vector3D(0, -9.81, 0)
        
        self.time = 0.0
        self.fixed_dt = 1.0 / 60.0
        self.accumulator = 0.0
        self.step_count = 0
    
    def set_bounds(self, min_pos: Vector3D, max_pos: Vector3D) -> None:
        """Set 3D world boundaries."""
        self.bounds_min = min_pos
        self.bounds_max = max_pos
    
    def add_particle(self, particle: Particle3D) -> Particle3D:
        """Add a 3D particle to the world."""
        self.particle_system.add_particle(particle)
        return particle
    
    def remove_particle(self, particle: Particle3D) -> None:
        """Remove a particle and its force registrations."""
        self.particle_system.remove_particle(particle)
    
    def register_force(self, particle: Particle3D, force_gen: ForceGenerator3D) -> None:
        """Register a force generator for a particle."""
        self.force_registry.register(particle, force_gen)
    
    def apply_bounds(self, particle: Particle3D, restitution: float = 0.8) -> None:
        """Apply 3D boundary constraints."""
        if self.bounds_min is None or self.bounds_max is None:
            return
        
        # X bounds
        if particle.position.x < self.bounds_min.x:
            particle.position.x = self.bounds_min.x
            if particle.velocity.x < 0:
                particle.velocity.x *= -restitution
        elif particle.position.x > self.bounds_max.x:
            particle.position.x = self.bounds_max.x
            if particle.velocity.x > 0:
                particle.velocity.x *= -restitution
        
        # Y bounds
        if particle.position.y < self.bounds_min.y:
            particle.position.y = self.bounds_min.y
            if particle.velocity.y < 0:
                particle.velocity.y *= -restitution
        elif particle.position.y > self.bounds_max.y:
            particle.position.y = self.bounds_max.y
            if particle.velocity.y > 0:
                particle.velocity.y *= -restitution
        
        # Z bounds
        if particle.position.z < self.bounds_min.z:
            particle.position.z = self.bounds_min.z
            if particle.velocity.z < 0:
                particle.velocity.z *= -restitution
        elif particle.position.z > self.bounds_max.z:
            particle.position.z = self.bounds_max.z
            if particle.velocity.z > 0:
                particle.velocity.z *= -restitution
    
    def step(self, dt: float) -> None:
        """Advance simulation by one step."""
        self.force_registry.update_forces(dt)
        
        for particle in self.particle_system:
            particle.integrate(dt)
        
        if self.bounds_min is not None:
            for particle in self.particle_system:
                self.apply_bounds(particle)
        
        self.time += dt
        self.step_count += 1
    
    def update(self, dt: float, max_steps: int = 5) -> int:
        """Update with fixed timestep."""
        self.accumulator += dt
        
        if self.accumulator > self.fixed_dt * max_steps:
            self.accumulator = self.fixed_dt * max_steps
        
        steps_taken = 0
        while self.accumulator >= self.fixed_dt and steps_taken < max_steps:
            self.step(self.fixed_dt)
            self.accumulator -= self.fixed_dt
            steps_taken += 1
        
        return steps_taken
    
    def get_particles(self) -> List[Particle3D]:
        """Get all particles."""
        return self.particle_system.particles
    
    def particle_count(self) -> int:
        """Get particle count."""
        return len(self.particle_system)
    
    def clear(self) -> None:
        """Clear world."""
        self.particle_system.clear()
        self.force_registry.clear()
        self.time = 0.0
        self.step_count = 0
        self.accumulator = 0.0
    
    def __repr__(self) -> str:
        return (f"PhysicsWorld3D(particles={self.particle_count()}, "
                f"time={self.time:.2f}s)")


# ===== Preset World Configurations =====

def create_gravity_world(gravity_strength: float = 9.81) -> PhysicsWorld2D:
    """
    Create a world with Earth-like gravity.
    
    Args:
        gravity_strength: Gravity magnitude in m/s² (default: 9.81).
        
    Returns:
        Configured PhysicsWorld2D.
    
    Example:
        >>> world = create_gravity_world()
        >>> # Gravity reference is set, but you still need to register
        >>> # Gravity2D forces to particles that should fall
    """
    return PhysicsWorld2D(gravity=Vector2D(0, gravity_strength))


def create_zero_gravity_world() -> PhysicsWorld2D:
    """
    Create a world with no gravity (space simulation).
    
    Returns:
        PhysicsWorld2D with zero gravity reference.
    
    Example:
        >>> space = create_zero_gravity_world()
        >>> # Particles will drift freely
    """
    return PhysicsWorld2D(gravity=Vector2D(0, 0))


def create_moon_world() -> PhysicsWorld2D:
    """
    Create a world with Moon gravity (1.62 m/s²).
    
    Returns:
        PhysicsWorld2D with lunar gravity reference.
    """
    return PhysicsWorld2D(gravity=Vector2D(0, 1.62))


def create_mars_world() -> PhysicsWorld2D:
    """
    Create a world with Mars gravity (3.71 m/s²).
    
    Returns:
        PhysicsWorld2D with Martian gravity reference.
    """
    return PhysicsWorld2D(gravity=Vector2D(0, 3.71))


def create_jupiter_world() -> PhysicsWorld2D:
    """
    Create a world with Jupiter gravity (24.79 m/s²).
    
    Returns:
        PhysicsWorld2D with Jovian gravity reference.
    
    Note:
        Jupiter's gravity is about 2.5x Earth's!
    """
    return PhysicsWorld2D(gravity=Vector2D(0, 24.79))
