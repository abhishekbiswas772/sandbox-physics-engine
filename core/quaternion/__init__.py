"""
Quaternion Module
=================

This module provides quaternion mathematics for 3D rotations.
Quaternions avoid gimbal lock and provide smooth interpolation between rotations.

Available Classes:
    - Quaternion: Complete quaternion implementation for 3D rotations

Mathematical Representation:
    q = w + xi + yj + zk
    where i² = j² = k² = ijk = -1

Key Operations:
    - Rotation of 3D vectors: v' = q * v * q⁻¹
    - Composition of rotations: q_combined = q1 * q2
    - Smooth interpolation: SLERP (Spherical Linear Interpolation)
    - Conversions: Euler angles, axis-angle, rotation matrix

Factory Methods:
    - Quaternion.identity(): No rotation
    - Quaternion.from_axis_angle(): Rotation around an axis
    - Quaternion.from_euler_angles(): From roll, pitch, yaw
    - Quaternion.from_rotation_matrix(): From 3x3 matrix
    - Quaternion.look_rotation(): Look at a direction

Example:
    >>> from core.quaternion import Quaternion
    >>> from core.vectors import Vector3D
    >>> import math
    >>> 
    >>> # Rotate 90 degrees around Z axis
    >>> q = Quaternion.from_axis_angle(Vector3D(0, 0, 1), math.pi / 2)
    >>> 
    >>> # Apply rotation to a vector
    >>> v = Vector3D(1, 0, 0)
    >>> rotated = q.rotate_vector(v)
    >>> print(rotated)  # Approximately (0, 1, 0)
    >>> 
    >>> # Interpolate between rotations
    >>> q1 = Quaternion.identity()
    >>> q2 = Quaternion.from_axis_angle(Vector3D(0, 1, 0), math.pi)
    >>> q_mid = q1.slerp(q2, 0.5)  # Halfway rotation
"""

from core.quaternion.quaternion import Quaternion

__all__ = [
    'Quaternion',
]
