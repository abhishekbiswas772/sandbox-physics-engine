"""
Force Generators Module
=======================

This module provides various force generators for physics simulations.
Force generators implement the strategy pattern - they know how to calculate
and apply specific types of forces to particles.

Available Force Generators:
    2D Forces:
        - Gravity2D: Constant gravitational force
        - Drag2D: Air/fluid resistance (linear and quadratic)
        - Spring2D: Spring force between two particles (Hooke's Law)
        - Anchor2D: Spring force to a fixed anchor point
        - Buoyancy2D: Upward force in fluids
        - ConstantForce2D: Constant force (e.g., wind)
        - Attractor2D: Gravitational attraction to a point
        - Explosion2D: Radial force emanating from a point

    3D Forces:
        - Gravity3D: Constant gravitational force
        - Drag3D: Air/fluid resistance
        - Spring3D: Spring force between two particles

    Registries:
        - ForceRegistry2D: Manages force-particle associations for 2D
        - ForceRegistry3D: Manages force-particle associations for 3D

Example:
    >>> from core.forces import Gravity2D, ForceRegistry2D
    >>> from core.particle import Particle2D
    >>> 
    >>> particle = Particle2D(mass=1.0)
    >>> gravity = Gravity2D()
    >>> registry = ForceRegistry2D()
    >>> registry.register(particle, gravity)
    >>> registry.update_forces(dt=0.016)
"""

from core.forces.forces import (
    ForceGenerator2D,
    ForceGenerator3D,
    Gravity2D,
    Drag2D,
    Spring2D,
    Anchor2D,
    Buoyancy2D,
    ConstantForce2D,
    Attractor2D,
    Explosion2D,
    Gravity3D,
    Drag3D,
    Spring3D,
    ForceRegistry2D,
)

__all__ = [
    'ForceGenerator2D',
    'ForceGenerator3D',
    'Gravity2D',
    'Drag2D',
    'Spring2D',
    'Anchor2D',
    'Buoyancy2D',
    'ConstantForce2D',
    'Attractor2D',
    'Explosion2D',
    'Gravity3D',
    'Drag3D',
    'Spring3D',
    'ForceRegistry2D',
]
