"""
Physics World Module
====================

This module provides physics world classes that manage complete simulation environments.
A physics world combines particles, forces, and constraints into a unified simulation.

Available Classes:
    - PhysicsWorld2D: Complete 2D physics simulation environment

Factory Functions:
    - create_gravity_world(): Earth-like gravity (9.81 m/s²)
    - create_zero_gravity_world(): Space simulation
    - create_moon_world(): Lunar gravity (1.62 m/s²)

Features:
    - Particle management (add/remove)
    - Force registration and application
    - Boundary constraints with restitution
    - Fixed timestep simulation
    - Energy and momentum tracking

Example:
    >>> from core.world import PhysicsWorld2D, create_gravity_world
    >>> from core.particle import Particle2D
    >>> from core.forces import Gravity2D
    >>> from core.vectors import Vector2D
    >>> 
    >>> # Create world with Earth gravity
    >>> world = create_gravity_world()
    >>> world.set_bounds(Vector2D(0, 0), Vector2D(800, 600))
    >>> 
    >>> # Add particles
    >>> ball = world.add_particle(Particle2D(position=Vector2D(400, 100)))
    >>> 
    >>> # Register forces
    >>> world.register_force(ball, Gravity2D())
    >>> 
    >>> # Simulate
    >>> world.update(dt=0.016)
"""

from core.world.world import (
    PhysicsWorld2D,
    create_gravity_world,
    create_zero_gravity_world,
    create_moon_world,
)

__all__ = [
    'PhysicsWorld2D',
    'create_gravity_world',
    'create_zero_gravity_world',
    'create_moon_world',
]
