"""
Force Generators Module
=======================

Reusable components that apply forces to particles in physics simulations.
Force generators implement the "strategy pattern" - they encapsulate the logic
for calculating and applying specific types of forces.

This module provides force generators for both 2D and 3D simulations, including:
- Gravity (constant acceleration)
- Drag (velocity-dependent resistance)
- Springs (Hooke's Law)
- Buoyancy (fluid forces)
- Attractors (inverse-square law)
- Explosions (radial impulses)

Physics Formulas:
    Gravity:    F = m * g
    Drag:       F = -(k1 * v + k2 * v²)
    Spring:     F = -k * (x - rest_length)  [Hooke's Law]
    Buoyancy:   F = ρ * V * g
    Attractor:  F = G * m1 * m2 / r²  [Newton's Law of Gravitation]
"""

import math
from typing import List, Tuple
from core.vectors.vector_2d import Vector2D
from core.vectors.vector_3d import Vector3D
from core.particle.particle import Particle2D, Particle3D


# ===== Base Classes =====

class ForceGenerator2D:
    """
    Abstract base class for 2D force generators.
    
    Force generators know how to calculate and apply a specific type of force
    to a particle. Subclasses must implement the apply_force method.
    
    This class follows the strategy pattern, allowing different force behaviors
    to be swapped and combined dynamically at runtime.
    
    Example:
        >>> class MyForce(ForceGenerator2D):
        ...     def apply_force(self, particle, dt):
        ...         particle.add_force(Vector2D(10, 0))
    """
    
    def apply_force(self, particle: Particle2D, dt: float) -> None:
        """
        Apply force to a particle.
        
        This method must be overridden by subclasses to implement specific
        force behaviors. The force should be added to the particle's force
        accumulator using particle.add_force().
        
        Args:
            particle: The Particle2D instance to apply force to.
            dt: Time step in seconds. May be needed for time-dependent forces
                or for forces that need to know the simulation timestep.
        
        Raises:
            NotImplementedError: This is an abstract method.
        
        Note:
            Forces are accumulated each frame and cleared after integration.
            Multiple force generators can add forces to the same particle.
        """
        raise NotImplementedError("Subclasses must implement apply_force")


class ForceGenerator3D:
    """
    Abstract base class for 3D force generators.
    
    Force generators know how to calculate and apply a specific type of force
    to a particle. Subclasses must implement the apply_force method.
    
    Example:
        >>> class MyForce3D(ForceGenerator3D):
        ...     def apply_force(self, particle, dt):
        ...         particle.add_force(Vector3D(0, -10, 0))
    """
    
    def apply_force(self, particle: Particle3D, dt: float) -> None:
        """
        Apply force to a 3D particle.
        
        Args:
            particle: The Particle3D instance to apply force to.
            dt: Time step in seconds.
        
        Raises:
            NotImplementedError: This is an abstract method.
        """
        raise NotImplementedError("Subclasses must implement apply_force")


# ===== 2D Force Generators =====

class Gravity2D(ForceGenerator2D):
    """
    Constant gravitational force for 2D simulations.
    
    Applies a constant acceleration to all registered particles based on
    their mass. Models the force near a planet's surface where gravity
    is approximately uniform.
    
    Physics Formula:
        F = m * g
        
        Where:
        - F is the gravitational force (N)
        - m is the particle's mass (kg)
        - g is the gravitational acceleration vector (m/s²)
    
    Attributes:
        gravity (Vector2D): Gravitational acceleration vector in m/s².
    
    Example:
        >>> # Earth gravity (pointing downward in screen coordinates)
        >>> gravity = Gravity2D(Vector2D(0, 9.81))
        >>> 
        >>> # Reversed gravity (upward)
        >>> anti_gravity = Gravity2D(Vector2D(0, -9.81))
        >>> 
        >>> # Sideways gravity (for tilted world)
        >>> tilted = Gravity2D(Vector2D(4.9, 8.5))
    
    Note:
        Static particles (infinite mass) are unaffected by gravity.
    """
    
    def __init__(self, gravity: Vector2D = None):
        """
        Initialize gravity force generator.
        
        Args:
            gravity: Gravitational acceleration vector in m/s².
                    Default: Vector2D(0, 9.81) - Earth gravity, downward
                    in typical screen coordinates where Y increases downward.
        
        Example:
            >>> earth_gravity = Gravity2D()  # Default Earth gravity
            >>> moon_gravity = Gravity2D(Vector2D(0, 1.62))  # Moon
            >>> mars_gravity = Gravity2D(Vector2D(0, 3.71))  # Mars
        """
        self.gravity = gravity or Vector2D(0, 9.81)
    
    def apply_force(self, particle: Particle2D, dt: float) -> None:
        """
        Apply gravitational force to a particle.
        
        Args:
            particle: Particle to apply gravity to.
            dt: Time step (not used for constant gravity).
        
        Note:
            Static particles are skipped to prevent unnecessary calculations.
        """
        if particle.is_static():
            return
        
        # F = m * g
        force = self.gravity * particle.mass
        particle.add_force(force)


class Drag2D(ForceGenerator2D):
    """
    Drag force (air/fluid resistance) for 2D simulations.
    
    Models resistance from moving through a fluid (air, water, etc.).
    Combines linear and quadratic drag components for realistic behavior.
    
    Physics Formula:
        F = -(k1 * |v| + k2 * |v|²) * v̂
        
        Where:
        - F is the drag force (opposes velocity)
        - k1 is the linear drag coefficient
        - k2 is the quadratic drag coefficient
        - |v| is the speed (magnitude of velocity)
        - v̂ is the unit vector in velocity direction
    
    Behavior:
        - Linear drag (k1): Dominates at low speeds, simulates viscous drag
        - Quadratic drag (k2): Dominates at high speeds, simulates air resistance
    
    Attributes:
        k1 (float): Linear drag coefficient.
        k2 (float): Quadratic drag coefficient.
    
    Example:
        >>> # Light air resistance
        >>> light_drag = Drag2D(k1=0.1, k2=0.01)
        >>> 
        >>> # Heavy water resistance (mostly linear/viscous)
        >>> water_drag = Drag2D(k1=2.0, k2=0.1)
        >>> 
        >>> # Air at high speed (mostly quadratic)
        >>> air_drag = Drag2D(k1=0.0, k2=0.5)
    """
    
    def __init__(self, k1: float = 0.0, k2: float = 0.0):
        """
        Initialize drag force generator.
        
        Args:
            k1: Linear drag coefficient. Higher values = more drag at low speeds.
                Typical values: 0.0 - 2.0
            k2: Quadratic drag coefficient. Higher values = more drag at high speeds.
                Typical values: 0.0 - 1.0
        
        Example:
            >>> # Simulate falling feather (high drag)
            >>> feather_drag = Drag2D(k1=0.5, k2=0.2)
            >>> 
            >>> # Simulate bullet (low drag)
            >>> bullet_drag = Drag2D(k1=0.01, k2=0.001)
        """
        self.k1 = k1  # Linear drag
        self.k2 = k2  # Quadratic drag
    
    def apply_force(self, particle: Particle2D, dt: float) -> None:
        """
        Apply drag force opposing the particle's velocity.
        
        Args:
            particle: Particle to apply drag to.
            dt: Time step (not used).
        
        Note:
            Very slow particles (speed < 1e-6) are skipped to avoid
            division by zero when normalizing velocity.
        """
        if particle.is_static():
            return
        
        velocity = particle.velocity
        speed = velocity.length()
        
        if speed < 1e-6:
            return
        
        # Drag force opposes motion
        drag_direction = -velocity.normalized()
        
        # F = -(k1 * v + k2 * v^2)
        drag_magnitude = self.k1 * speed + self.k2 * speed * speed
        
        drag_force = drag_direction * drag_magnitude
        particle.add_force(drag_force)


class Spring2D(ForceGenerator2D):
    """
    Spring force connecting two particles (Hooke's Law).
    
    Models an elastic connection between two particles. The force pulls
    particles together when stretched and pushes them apart when compressed.
    
    Physics Formula:
        F = -k * (|d| - L₀) * d̂
        
        Where:
        - F is the spring force
        - k is the spring constant (stiffness) in N/m
        - |d| is the current distance between particles
        - L₀ is the rest length (natural length)
        - d̂ is the unit vector pointing toward the other particle
    
    Behavior:
        - Stretched (|d| > L₀): Force pulls particles together
        - Compressed (|d| < L₀): Force pushes particles apart
        - At rest (|d| = L₀): No force applied
    
    Attributes:
        other (Particle2D): The particle at the other end of the spring.
        k (float): Spring constant (stiffness) in N/m.
        rest_length (float): Natural length where no force is applied.
    
    Example:
        >>> # Create two connected particles
        >>> p1 = Particle2D(position=Vector2D(0, 0))
        >>> p2 = Particle2D(position=Vector2D(100, 0))
        >>> 
        >>> # Connect them with a spring
        >>> spring = Spring2D(other_particle=p2, spring_constant=50, rest_length=80)
        >>> # Apply to p1 - this will pull p1 toward p2
    
    Warning:
        High spring constants can cause instability with large time steps.
        Consider using smaller dt or adding damping.
    """
    
    def __init__(self, other_particle: Particle2D, spring_constant: float, 
                 rest_length: float):
        """
        Initialize spring force generator.
        
        Args:
            other_particle: Particle at the other end of the spring.
            spring_constant: Stiffness coefficient in N/m (Newtons per meter).
                            Higher values = stiffer spring.
            rest_length: Natural length of the spring in meters.
                        The length at which no force is applied.
        
        Example:
            >>> anchor = Particle2D(position=Vector2D(400, 100))
            >>> anchor.set_mass(0)  # Make it static (infinite mass)
            >>> ball = Particle2D(position=Vector2D(400, 300))
            >>> spring = Spring2D(anchor, spring_constant=100, rest_length=150)
        """
        self.other = other_particle
        self.k = spring_constant
        self.rest_length = rest_length
    
    def apply_force(self, particle: Particle2D, dt: float) -> None:
        """
        Apply spring force to pull/push toward rest length.
        
        Args:
            particle: Particle to apply spring force to.
            dt: Time step (not used).
        """
        # Vector from particle to other
        direction = self.other.position - particle.position
        distance = direction.length()
        
        if distance < 1e-6:
            return
        
        # Spring force magnitude: F = -k * (x - rest_length)
        extension = distance - self.rest_length
        magnitude = self.k * extension
        
        # Apply force in direction of extension (toward other if stretched)
        force = direction.normalized() * magnitude
        particle.add_force(force)


class Anchor2D(ForceGenerator2D):
    """
    Spring force connecting a particle to a fixed anchor point.
    
    Similar to Spring2D, but one end is fixed in space rather than
    attached to another particle. Useful for tethering, pendulums,
    and anchored elastic connections.
    
    Physics Formula:
        F = -k * (|d| - L₀) * d̂
        
        Where d is the vector from particle to anchor.
    
    Attributes:
        anchor (Vector2D): Fixed anchor position.
        k (float): Spring constant (stiffness).
        rest_length (float): Natural length of the spring.
    
    Example:
        >>> # Create a pendulum
        >>> pivot = Vector2D(400, 100)
        >>> bob = Particle2D(position=Vector2D(500, 200))
        >>> rope = Anchor2D(anchor=pivot, spring_constant=500, rest_length=150)
    """
    
    def __init__(self, anchor: Vector2D, spring_constant: float, rest_length: float):
        """
        Initialize anchor spring force generator.
        
        Args:
            anchor: Fixed position in world space.
            spring_constant: Stiffness coefficient in N/m.
            rest_length: Natural length of the spring in meters.
        """
        self.anchor = anchor
        self.k = spring_constant
        self.rest_length = rest_length
    
    def apply_force(self, particle: Particle2D, dt: float) -> None:
        """
        Apply spring force toward anchor position.
        
        Args:
            particle: Particle to apply force to.
            dt: Time step (not used).
        """
        direction = self.anchor - particle.position
        distance = direction.length()
        
        if distance < 1e-6:
            return
        
        extension = distance - self.rest_length
        magnitude = self.k * extension
        
        force = direction.normalized() * magnitude
        particle.add_force(force)


class Buoyancy2D(ForceGenerator2D):
    """
    Buoyancy force (upward force in fluid) for 2D simulations.
    
    Models the upward force on an object submerged in a fluid.
    Based on Archimedes' principle: an object is buoyed up by a force
    equal to the weight of the fluid it displaces.
    
    Physics Formula:
        F = ρ * V * g * submersion_ratio
        
        Where:
        - F is the buoyancy force (upward)
        - ρ is the fluid density (kg/m³)
        - V is the object's volume (m³)
        - g is gravitational acceleration
        - submersion_ratio is portion submerged (0 to 1)
    
    Behavior:
        - Above water surface: No force
        - Partially submerged: Proportional force
        - Fully submerged: Maximum buoyancy force
    
    Attributes:
        water_height (float): Y coordinate of water surface.
        max_depth (float): Depth at which object is fully submerged.
        liquid_density (float): Density of liquid in kg/m³.
        volume (float): Volume of the object in m³.
    
    Example:
        >>> # Create water surface at y=400
        >>> buoyancy = Buoyancy2D(
        ...     water_height=400,
        ...     max_depth=50,  # Object fully submerged at 50 units below surface
        ...     liquid_density=1000,  # Water
        ...     volume=0.1
        ... )
    
    Note:
        In screen coordinates where Y increases downward, the buoyancy
        force is applied in the negative Y direction (upward on screen).
    """
    
    def __init__(self, water_height: float, max_depth: float, 
                 liquid_density: float = 1000.0, volume: float = 1.0):
        """
        Initialize buoyancy force generator.
        
        Args:
            water_height: Y coordinate of the water surface.
            max_depth: Depth below surface at which object is fully submerged.
            liquid_density: Density of liquid in kg/m³.
                           Water = 1000, Oil ≈ 900, Honey ≈ 1400
            volume: Volume of the submerged object in m³.
        """
        self.water_height = water_height
        self.max_depth = max_depth
        self.liquid_density = liquid_density
        self.volume = volume
    
    def apply_force(self, particle: Particle2D, dt: float) -> None:
        """
        Apply buoyancy force based on submersion depth.
        
        Args:
            particle: Particle to apply buoyancy to.
            dt: Time step (not used).
        """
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
    """
    Constant force generator (e.g., wind, conveyor belt, thrust).
    
    Applies the same force every frame, regardless of particle state.
    Useful for environmental effects or propulsion.
    
    Attributes:
        force (Vector2D): The constant force vector in Newtons.
    
    Example:
        >>> # Wind blowing to the right
        >>> wind = ConstantForce2D(Vector2D(50, 0))
        >>> 
        >>> # Upward thrust
        >>> thrust = ConstantForce2D(Vector2D(0, -200))
        >>> 
        >>> # Diagonal push
        >>> push = ConstantForce2D(Vector2D(30, 20))
    """
    
    def __init__(self, force: Vector2D):
        """
        Initialize constant force generator.
        
        Args:
            force: The force vector to apply every frame, in Newtons.
        """
        self.force = force
    
    def apply_force(self, particle: Particle2D, dt: float) -> None:
        """
        Apply the constant force to the particle.
        
        Args:
            particle: Particle to apply force to.
            dt: Time step (not used).
        """
        particle.add_force(self.force)


class Attractor2D(ForceGenerator2D):
    """
    Gravitational attraction to a point (inverse-square law).
    
    Models gravitational attraction between the particle and a massive
    point in space. Follows Newton's Law of Universal Gravitation.
    
    Physics Formula:
        F = G * m1 * m2 / r²
        
        Where:
        - F is the attractive force magnitude
        - G is the gravitational constant
        - m1, m2 are the masses
        - r is the distance between objects
    
    Attributes:
        position (Vector2D): Position of the attractor.
        mass (float): Mass of the attractor in kg.
        G (float): Gravitational constant.
    
    Example:
        >>> # Game-scale attractor (not realistic G value)
        >>> attractor = Attractor2D(
        ...     position=Vector2D(400, 300),
        ...     mass=1000,
        ...     G=100  # Much larger than real G for visible effect
        ... )
        >>> 
        >>> # Realistic planetary simulation
        >>> planet = Attractor2D(
        ...     position=Vector2D(0, 0),
        ...     mass=5.97e24,  # Earth mass in kg
        ...     G=6.674e-11   # Real gravitational constant
        ... )
    
    Warning:
        Using the real gravitational constant (6.674e-11) requires
        astronomical masses to produce visible effects. For games,
        use G values like 100-10000.
    """
    
    def __init__(self, position: Vector2D, mass: float, G: float = 6.674e-11):
        """
        Initialize gravitational attractor.
        
        Args:
            position: Position of the attractor in world space.
            mass: Mass of the attractor in kg.
            G: Gravitational constant. Default is the real value (6.674e-11).
               For game physics, use much larger values like 100-10000.
        """
        self.position = position
        self.mass = mass
        self.G = G
    
    def apply_force(self, particle: Particle2D, dt: float) -> None:
        """
        Apply gravitational attraction toward the attractor.
        
        Args:
            particle: Particle to attract.
            dt: Time step (not used).
        
        Note:
            Very close particles (distance² < 1e-6) are skipped to
            avoid singularity (infinite force at zero distance).
        """
        if particle.is_static():
            return
        
        # Direction to attractor
        direction = self.position - particle.position
        distance_sq = direction.length_squared()
        
        # Avoid singularity
        if distance_sq < 1e-6:
            return
        
        distance = math.sqrt(distance_sq)
        
        # F = G * m1 * m2 / r^2
        magnitude = self.G * particle.mass * self.mass / distance_sq
        
        force = direction.normalized() * magnitude
        particle.add_force(force)


class Explosion2D(ForceGenerator2D):
    """
    Explosion force emanating radially from a point.
    
    Applies an outward impulse-like force to particles within a radius.
    The force falls off linearly with distance from the explosion center.
    
    Physics:
        F = strength * (1 - distance/radius) * direction_away
        
        Where distance < radius, otherwise F = 0
    
    Attributes:
        center (Vector2D): Center point of the explosion.
        strength (float): Maximum force magnitude at center.
        radius (float): Effective radius of the explosion.
    
    Example:
        >>> # Create explosion at mouse click position
        >>> explosion = Explosion2D(
        ...     center=Vector2D(400, 300),
        ...     strength=5000,
        ...     radius=200
        ... )
        >>> 
        >>> # After applying for one frame, remove from registry
        >>> # to simulate instantaneous explosion
    
    Note:
        For a true impulse (instantaneous), apply once then remove.
        For a sustained explosion (shockwave), apply over multiple frames
        while expanding the center or reducing strength.
    """
    
    def __init__(self, center: Vector2D, strength: float, radius: float):
        """
        Initialize explosion force generator.
        
        Args:
            center: Center point of the explosion.
            strength: Maximum force magnitude at the center in Newtons.
            radius: Radius beyond which no force is applied, in meters.
        """
        self.center = center
        self.strength = strength
        self.radius = radius
    
    def apply_force(self, particle: Particle2D, dt: float) -> None:
        """
        Apply radial force pushing particles away from center.
        
        Args:
            particle: Particle to push.
            dt: Time step (not used).
        
        Note:
            Particles outside the radius or at the exact center
            receive no force.
        """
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
    
    The registry maintains a list of (particle, force_generator) pairs
    and efficiently applies all registered forces each simulation step.
    
    This pattern allows:
    - Decoupling force logic from particle logic
    - Easy addition/removal of forces at runtime
    - Multiple forces affecting the same particle
    - Same force generator affecting multiple particles
    
    Attributes:
        registrations (List[Tuple[Particle2D, ForceGenerator2D]]):
            List of particle-force pairs.
    
    Example:
        >>> registry = ForceRegistry2D()
        >>> 
        >>> # Global gravity affecting all particles
        >>> gravity = Gravity2D()
        >>> for particle in particles:
        ...     registry.register(particle, gravity)
        >>> 
        >>> # Specific spring between two particles
        >>> spring = Spring2D(particle2, 100, 50)
        >>> registry.register(particle1, spring)
        >>> 
        >>> # Update all forces
        >>> registry.update_forces(dt=0.016)
    """
    
    def __init__(self):
        """Initialize an empty force registry."""
        # List of (particle, force_generator) pairs
        self.registrations: List[Tuple[Particle2D, ForceGenerator2D]] = []
    
    def register(self, particle: Particle2D, force_gen: ForceGenerator2D) -> None:
        """
        Register a force generator to act on a particle.
        
        Args:
            particle: Particle to apply force to.
            force_gen: Force generator that will calculate and apply force.
        
        Example:
            >>> registry.register(ball, gravity)
            >>> registry.register(ball, drag)  # Multiple forces on same particle
        """
        self.registrations.append((particle, force_gen))
    
    def unregister(self, particle: Particle2D, force_gen: ForceGenerator2D) -> None:
        """
        Unregister a force generator from a particle.
        
        Args:
            particle: Particle to remove force from.
            force_gen: Force generator to remove.
        
        Note:
            Does nothing if the pair is not registered.
        """
        pair = (particle, force_gen)
        if pair in self.registrations:
            self.registrations.remove(pair)
    
    def unregister_particle(self, particle: Particle2D) -> None:
        """
        Remove all force registrations for a specific particle.
        
        Args:
            particle: Particle to remove all forces from.
        """
        self.registrations = [
            (p, f) for p, f in self.registrations if p != particle
        ]
    
    def unregister_force(self, force_gen: ForceGenerator2D) -> None:
        """
        Remove all registrations of a specific force generator.
        
        Args:
            force_gen: Force generator to remove from all particles.
        """
        self.registrations = [
            (p, f) for p, f in self.registrations if f != force_gen
        ]
    
    def clear(self) -> None:
        """Clear all force registrations."""
        self.registrations.clear()
    
    def update_forces(self, dt: float) -> None:
        """
        Apply all registered forces to their associated particles.
        
        This should be called once per simulation step, before integrating
        particle motion.
        
        Args:
            dt: Time step in seconds.
        """
        for particle, force_gen in self.registrations:
            force_gen.apply_force(particle, dt)
    
    def __len__(self) -> int:
        """Return the number of force registrations."""
        return len(self.registrations)


# ===== 3D Force Generators =====

class Gravity3D(ForceGenerator3D):
    """
    Constant gravitational force for 3D simulations.
    
    Applies a constant acceleration to all registered particles.
    
    Physics Formula:
        F = m * g
    
    Attributes:
        gravity (Vector3D): Gravitational acceleration vector.
    
    Example:
        >>> # Standard gravity (Y-down convention)
        >>> gravity = Gravity3D(Vector3D(0, -9.81, 0))
        >>> 
        >>> # Z-up convention
        >>> gravity_z_up = Gravity3D(Vector3D(0, 0, -9.81))
    """
    
    def __init__(self, gravity: Vector3D = None):
        """
        Initialize 3D gravity force generator.
        
        Args:
            gravity: Gravitational acceleration vector.
                    Default: Vector3D(0, -9.81, 0) - Y-down convention
        """
        self.gravity = gravity or Vector3D(0, -9.81, 0)
    
    def apply_force(self, particle: Particle3D, dt: float) -> None:
        """
        Apply gravitational force to a 3D particle.
        
        Args:
            particle: Particle to apply gravity to.
            dt: Time step (not used).
        """
        if particle.is_static():
            return
        
        force = self.gravity * particle.mass
        particle.add_force(force)


class Drag3D(ForceGenerator3D):
    """
    Drag force (air/fluid resistance) for 3D simulations.
    
    Combines linear and quadratic drag for realistic resistance.
    
    Physics Formula:
        F = -(k1 * |v| + k2 * |v|²) * v̂
    
    Attributes:
        k1 (float): Linear drag coefficient.
        k2 (float): Quadratic drag coefficient.
    
    Example:
        >>> # Light air resistance
        >>> drag = Drag3D(k1=0.1, k2=0.01)
    """
    
    def __init__(self, k1: float = 0.0, k2: float = 0.0):
        """
        Initialize 3D drag force generator.
        
        Args:
            k1: Linear drag coefficient.
            k2: Quadratic drag coefficient.
        """
        self.k1 = k1
        self.k2 = k2
    
    def apply_force(self, particle: Particle3D, dt: float) -> None:
        """
        Apply drag force opposing velocity.
        
        Args:
            particle: Particle to apply drag to.
            dt: Time step (not used).
        """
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
    """
    Spring force connecting two 3D particles (Hooke's Law).
    
    Physics Formula:
        F = -k * (|d| - L₀) * d̂
    
    Attributes:
        other (Particle3D): Particle at the other end.
        k (float): Spring constant (stiffness).
        rest_length (float): Natural length.
    
    Example:
        >>> p1 = Particle3D(position=Vector3D(0, 0, 0))
        >>> p2 = Particle3D(position=Vector3D(10, 0, 0))
        >>> spring = Spring3D(p2, spring_constant=50, rest_length=8)
    """
    
    def __init__(self, other_particle: Particle3D, spring_constant: float, 
                 rest_length: float):
        """
        Initialize 3D spring force generator.
        
        Args:
            other_particle: Particle at the other end of the spring.
            spring_constant: Stiffness in N/m.
            rest_length: Natural length in meters.
        """
        self.other = other_particle
        self.k = spring_constant
        self.rest_length = rest_length
    
    def apply_force(self, particle: Particle3D, dt: float) -> None:
        """
        Apply spring force toward rest length.
        
        Args:
            particle: Particle to apply force to.
            dt: Time step (not used).
        """
        direction = self.other.position - particle.position
        distance = direction.length()
        
        if distance < 1e-6:
            return
        
        extension = distance - self.rest_length
        magnitude = self.k * extension
        
        force = direction.normalized() * magnitude
        particle.add_force(force)


class Anchor3D(ForceGenerator3D):
    """
    Spring force connecting a 3D particle to a fixed anchor point.
    
    Attributes:
        anchor (Vector3D): Fixed anchor position.
        k (float): Spring constant.
        rest_length (float): Natural length.
    """
    
    def __init__(self, anchor: Vector3D, spring_constant: float, rest_length: float):
        """
        Initialize 3D anchor spring.
        
        Args:
            anchor: Fixed position in world space.
            spring_constant: Stiffness in N/m.
            rest_length: Natural length in meters.
        """
        self.anchor = anchor
        self.k = spring_constant
        self.rest_length = rest_length
    
    def apply_force(self, particle: Particle3D, dt: float) -> None:
        """Apply spring force toward anchor."""
        direction = self.anchor - particle.position
        distance = direction.length()
        
        if distance < 1e-6:
            return
        
        extension = distance - self.rest_length
        magnitude = self.k * extension
        
        force = direction.normalized() * magnitude
        particle.add_force(force)


class ConstantForce3D(ForceGenerator3D):
    """
    Constant force generator for 3D simulations.
    
    Attributes:
        force (Vector3D): The constant force vector.
    """
    
    def __init__(self, force: Vector3D):
        """
        Initialize constant 3D force.
        
        Args:
            force: Force vector in Newtons.
        """
        self.force = force
    
    def apply_force(self, particle: Particle3D, dt: float) -> None:
        """Apply constant force."""
        particle.add_force(self.force)


class Attractor3D(ForceGenerator3D):
    """
    Gravitational attraction to a point in 3D space.
    
    Physics Formula:
        F = G * m1 * m2 / r²
    
    Attributes:
        position (Vector3D): Position of attractor.
        mass (float): Mass of attractor.
        G (float): Gravitational constant.
    """
    
    def __init__(self, position: Vector3D, mass: float, G: float = 6.674e-11):
        """
        Initialize 3D gravitational attractor.
        
        Args:
            position: Position in world space.
            mass: Mass in kg.
            G: Gravitational constant.
        """
        self.position = position
        self.mass = mass
        self.G = G
    
    def apply_force(self, particle: Particle3D, dt: float) -> None:
        """Apply gravitational attraction."""
        if particle.is_static():
            return
        
        direction = self.position - particle.position
        distance_sq = direction.length_squared()
        
        if distance_sq < 1e-6:
            return
        
        distance = math.sqrt(distance_sq)
        magnitude = self.G * particle.mass * self.mass / distance_sq
        
        force = direction.normalized() * magnitude
        particle.add_force(force)


class ForceRegistry3D:
    """
    Manages 3D force generators and their associated particles.
    
    Similar to ForceRegistry2D but for 3D simulations.
    
    Example:
        >>> registry = ForceRegistry3D()
        >>> registry.register(particle, Gravity3D())
        >>> registry.update_forces(dt=0.016)
    """
    
    def __init__(self):
        """Initialize empty 3D force registry."""
        self.registrations: List[Tuple[Particle3D, ForceGenerator3D]] = []
    
    def register(self, particle: Particle3D, force_gen: ForceGenerator3D) -> None:
        """Register a force generator for a particle."""
        self.registrations.append((particle, force_gen))
    
    def unregister(self, particle: Particle3D, force_gen: ForceGenerator3D) -> None:
        """Unregister a force generator from a particle."""
        pair = (particle, force_gen)
        if pair in self.registrations:
            self.registrations.remove(pair)
    
    def clear(self) -> None:
        """Clear all registrations."""
        self.registrations.clear()
    
    def update_forces(self, dt: float) -> None:
        """Apply all registered forces."""
        for particle, force_gen in self.registrations:
            force_gen.apply_force(particle, dt)
    
    def __len__(self) -> int:
        """Return number of registrations."""
        return len(self.registrations)
