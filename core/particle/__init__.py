"""
Particle Physics Module
=======================

This module provides particle classes for physics simulations.
A particle represents a point mass with position, velocity, and mass,
but no rotation (unlike rigid bodies).

Available Classes:
    - Particle2D: 2D particle with mass and forces
    - Particle3D: 3D particle with mass and forces
    - ParticleSystem2D: Collection of 2D particles
    - ParticleSystem3D: Collection of 3D particles

Physics Concepts:
    - Force accumulation: Forces are accumulated each frame and cleared after integration
    - Impulse: Instantaneous velocity change (J = m * Δv)
    - Damping: Simulates energy loss (air resistance)
    - Static particles: Infinite mass particles that don't move

Example:
    >>> from core.particle import Particle2D, ParticleSystem2D
    >>> from core.vectors import Vector2D
    >>> 
    >>> # Create a particle
    >>> p = Particle2D(position=Vector2D(0, 10), mass=2.0)
    >>> p.add_force(Vector2D(0, -9.81 * p.mass))  # Gravity
    >>> p.integrate(dt=0.016)
    >>> 
    >>> # Create a system
    >>> system = ParticleSystem2D()
    >>> system.add_particle(p)
    >>> system.update(dt=0.016)
"""

from core.particle.particle import (
    Particle2D,
    Particle3D,
    ParticleSystem2D,
)

__all__ = [
    'Particle2D',
    'Particle3D',
    'ParticleSystem2D',
]
