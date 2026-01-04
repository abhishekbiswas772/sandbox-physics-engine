"""
Quaternion Implementation
=========================

Complete quaternion mathematics for 3D rotation without gimbal lock.

Quaternions are a number system that extends complex numbers. They are
particularly useful for representing rotations in 3D space because they:
- Avoid gimbal lock (unlike Euler angles)
- Provide smooth interpolation (SLERP)
- Are more compact than rotation matrices (4 values vs 9)
- Compose efficiently (multiplication)

Mathematical Representation:
    q = w + xi + yj + zk
    
    Where:
    - w is the scalar (real) component
    - x, y, z are the vector (imaginary) components
    - i, j, k are imaginary unit quaternions with:
      i² = j² = k² = ijk = -1

Unit Quaternions and Rotation:
    A unit quaternion (|q| = 1) represents a 3D rotation.
    
    For a rotation of angle θ around axis (x, y, z):
    q = cos(θ/2) + sin(θ/2)(xi + yj + zk)
    
    To rotate a vector v:
    v' = q * v * q⁻¹  (quaternion-vector-conjugate product)

Operations:
    - Addition/Subtraction: Component-wise
    - Multiplication: Hamilton product (non-commutative!)
    - Conjugate: q* = w - xi - yj - zk
    - Inverse: q⁻¹ = q* / |q|²  (for unit quaternions: q⁻¹ = q*)
    - SLERP: Spherical linear interpolation

Usage Example:
    >>> from core.quaternion import Quaternion
    >>> from core.vectors import Vector3D
    >>> import math
    >>> 
    >>> # Create rotation: 90 degrees around Y axis
    >>> q = Quaternion.from_axis_angle(Vector3D(0, 1, 0), math.pi/2)
    >>> 
    >>> # Rotate a vector
    >>> v = Vector3D(1, 0, 0)  # Points along X
    >>> rotated = q.rotate_vector(v)
    >>> print(rotated)  # Now points along -Z: (0, 0, -1)
    >>> 
    >>> # Combine rotations (order matters!)
    >>> q1 = Quaternion.from_axis_angle(Vector3D(1, 0, 0), math.pi/4)  # 45° around X
    >>> q2 = Quaternion.from_axis_angle(Vector3D(0, 1, 0), math.pi/4)  # 45° around Y
    >>> combined = q1 * q2  # First q2, then q1
    >>> 
    >>> # Smooth interpolation between rotations
    >>> start = Quaternion.identity()
    >>> end = Quaternion.from_euler_angles(0, 0, math.pi)  # 180° yaw
    >>> halfway = start.slerp(end, 0.5)  # 90° yaw
"""

import math
from typing import Tuple, List
from core.vectors.vector_3d import Vector3D


class Quaternion:
    """
    Quaternion class for 3D rotations.
    
    Quaternions provide a robust representation for 3D rotations that avoids
    gimbal lock and enables smooth interpolation.
    
    Mathematical Form:
        q = w + xi + yj + zk
        
        where i² = j² = k² = ijk = -1
    
    For rotations, use unit quaternions (|q| = 1). A rotation of angle θ
    around axis (ax, ay, az) is represented as:
        w = cos(θ/2)
        x = ax * sin(θ/2)
        y = ay * sin(θ/2)
        z = az * sin(θ/2)
    
    Attributes:
        w (float): Scalar (real) component.
        x (float): i component of the vector part.
        y (float): j component of the vector part.
        z (float): k component of the vector part.
    
    Note:
        Quaternion multiplication is NOT commutative: q1 * q2 ≠ q2 * q1
        When combining rotations, q1 * q2 applies q2 first, then q1.
    """
    
    __slots__ = ['w', 'x', 'y', 'z']
    
    def __init__(self, w: float = 1.0, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        """
        Initialize quaternion.
        
        Args:
            w: Scalar (real) component. Default: 1.0 (identity quaternion).
            x: i component. Default: 0.0
            y: j component. Default: 0.0
            z: k component. Default: 0.0
        
        Example:
            >>> # Identity quaternion (no rotation)
            >>> q = Quaternion()  # w=1, x=y=z=0
            >>> 
            >>> # Custom quaternion
            >>> q = Quaternion(0.707, 0, 0.707, 0)  # 90° around Y
        
        Note:
            For rotations, the quaternion should be normalized (unit length).
            Use factory methods like from_axis_angle() for convenience.
        """
        self.w = float(w)
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
    
    # ===== Basic Operations =====
    
    def __add__(self, other: 'Quaternion') -> 'Quaternion':
        """
        Add two quaternions (component-wise addition).
        
        Args:
            other: Quaternion to add.
        
        Returns:
            New quaternion with summed components.
        
        Note:
            Adding quaternions doesn't combine rotations.
            Use multiplication for rotation composition.
        """
        return Quaternion(
            self.w + other.w,
            self.x + other.x,
            self.y + other.y,
            self.z + other.z
        )
    
    def __sub__(self, other: 'Quaternion') -> 'Quaternion':
        """
        Subtract two quaternions (component-wise subtraction).
        
        Args:
            other: Quaternion to subtract.
        
        Returns:
            New quaternion with subtracted components.
        """
        return Quaternion(
            self.w - other.w,
            self.x - other.x,
            self.y - other.y,
            self.z - other.z
        )
    
    def __mul__(self, other) -> 'Quaternion':
        """
        Multiply quaternion by scalar or another quaternion.
        
        For scalar multiplication:
            Scales all components.
        
        For quaternion multiplication (Hamilton product):
            Combines rotations. q1 * q2 applies q2 first, then q1.
            This is NOT commutative: q1 * q2 ≠ q2 * q1
        
        Args:
            other: Scalar (int, float) or Quaternion.
        
        Returns:
            New quaternion with the result.
        
        Raises:
            TypeError: If other is not a number or Quaternion.
        
        Example:
            >>> # Scale a quaternion
            >>> q_scaled = q * 2.0
            >>> 
            >>> # Combine rotations
            >>> q_combined = q1 * q2  # Apply q2 first, then q1
        """
        if isinstance(other, (int, float)):
            # Scalar multiplication
            return Quaternion(self.w * other, self.x * other, 
                            self.y * other, self.z * other)
        elif isinstance(other, Quaternion):
            # Quaternion multiplication (Hamilton product)
            # q1 * q2 = (w1*w2 - v1·v2) + (w1*v2 + w2*v1 + v1×v2)
            return Quaternion(
                self.w * other.w - self.x * other.x - self.y * other.y - self.z * other.z,
                self.w * other.x + self.x * other.w + self.y * other.z - self.z * other.y,
                self.w * other.y - self.x * other.z + self.y * other.w + self.z * other.x,
                self.w * other.z + self.x * other.y - self.y * other.x + self.z * other.w
            )
        else:
            raise TypeError(f"Cannot multiply Quaternion by {type(other)}")
    
    def __rmul__(self, scalar: float) -> 'Quaternion':
        """Right multiplication by scalar."""
        return self.__mul__(scalar)
    
    def __truediv__(self, scalar: float) -> 'Quaternion':
        """
        Divide quaternion by scalar.
        
        Args:
            scalar: Divisor.
        
        Returns:
            New quaternion with divided components.
        
        Raises:
            ValueError: If scalar is zero.
        """
        if scalar == 0:
            raise ValueError("Cannot divide by zero")
        return Quaternion(self.w / scalar, self.x / scalar,
                         self.y / scalar, self.z / scalar)
    
    def __neg__(self) -> 'Quaternion':
        """
        Negate quaternion.
        
        Returns:
            Quaternion with all components negated.
        
        Note:
            -q and q represent the same rotation!
            (They rotate to the same orientation via different paths)
        """
        return Quaternion(-self.w, -self.x, -self.y, -self.z)
    
    # ===== Comparison =====
    
    def __eq__(self, other: 'Quaternion') -> bool:
        """
        Check equality (with floating-point tolerance).
        
        Args:
            other: Quaternion to compare.
        
        Returns:
            True if quaternions are approximately equal.
        
        Note:
            Uses relative tolerance of 1e-9 for comparison.
        """
        if not isinstance(other, Quaternion):
            return False
        return (math.isclose(self.w, other.w, rel_tol=1e-9) and
                math.isclose(self.x, other.x, rel_tol=1e-9) and
                math.isclose(self.y, other.y, rel_tol=1e-9) and
                math.isclose(self.z, other.z, rel_tol=1e-9))
    
    # ===== String Representation =====
    
    def __repr__(self) -> str:
        """Return detailed string representation."""
        return f"Quaternion({self.w:.4f}, {self.x:.4f}, {self.y:.4f}, {self.z:.4f})"
    
    def __str__(self) -> str:
        """Return readable mathematical notation."""
        return f"{self.w:.4f} + {self.x:.4f}i + {self.y:.4f}j + {self.z:.4f}k"
    
    # ===== Quaternion Operations =====
    
    def length_squared(self) -> float:
        """
        Calculate squared magnitude (norm squared).
        
        Returns:
            |q|² = w² + x² + y² + z²
        
        Note:
            Faster than length() when you only need to compare magnitudes.
        """
        return self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z
    
    def length(self) -> float:
        """
        Calculate magnitude (norm).
        
        Returns:
            |q| = sqrt(w² + x² + y² + z²)
        
        Note:
            Unit quaternions (|q| = 1) are required for valid rotations.
        """
        return math.sqrt(self.length_squared())
    
    def normalized(self) -> 'Quaternion':
        """
        Get normalized copy (unit quaternion).
        
        Returns:
            Quaternion with magnitude 1.
        
        Note:
            Returns identity if the quaternion has zero length.
        """
        length = self.length()
        if length < 1e-10:
            return Quaternion.identity()
        return self / length
    
    def normalize(self) -> 'Quaternion':
        """
        Normalize in-place (convert to unit quaternion).
        
        Returns:
            Self, for method chaining.
        
        Example:
            >>> q.normalize()
            >>> q.length()  # Now approximately 1.0
        """
        length = self.length()
        if length > 1e-10:
            self.w /= length
            self.x /= length
            self.y /= length
            self.z /= length
        return self
    
    def conjugate(self) -> 'Quaternion':
        """
        Get conjugate quaternion.
        
        The conjugate negates the vector part:
            q* = w - xi - yj - zk
        
        Returns:
            Conjugate quaternion.
        
        Note:
            For unit quaternions, conjugate equals inverse.
            Conjugate is used in the rotation formula: v' = q * v * q*
        """
        return Quaternion(self.w, -self.x, -self.y, -self.z)
    
    def inverse(self) -> 'Quaternion':
        """
        Get inverse quaternion.
        
        The inverse satisfies: q * q⁻¹ = identity
        
        For any quaternion: q⁻¹ = q* / |q|²
        For unit quaternions: q⁻¹ = q* (conjugate)
        
        Returns:
            Inverse quaternion.
        
        Raises:
            ValueError: If quaternion has zero length (cannot invert).
        
        Example:
            >>> q_inv = q.inverse()
            >>> identity = q * q_inv  # Approximately (1, 0, 0, 0)
        """
        len_sq = self.length_squared()
        if len_sq < 1e-10:
            raise ValueError("Cannot invert zero quaternion")
        conj = self.conjugate()
        return conj / len_sq
    
    def dot(self, other: 'Quaternion') -> float:
        """
        Calculate dot product with another quaternion.
        
        Args:
            other: Quaternion to dot with.
        
        Returns:
            Dot product: w1*w2 + x1*x2 + y1*y2 + z1*z2
        
        Note:
            Used in SLERP to determine angle between quaternions.
            For unit quaternions: dot = cos(θ/2) where θ is the rotation angle.
        """
        return self.w * other.w + self.x * other.x + self.y * other.y + self.z * other.z
    
    def angle_between(self, other: 'Quaternion') -> float:
        """
        Calculate the angle between this quaternion and another.
        
        Args:
            other: Quaternion to compare to.
        
        Returns:
            Angle in radians between the two rotations.
        """
        q1 = self.normalized()
        q2 = other.normalized()
        dot = abs(q1.dot(q2))  # abs because q and -q represent same rotation
        dot = min(1.0, max(-1.0, dot))  # Clamp to avoid acos domain error
        return 2.0 * math.acos(dot)
    
    # ===== Rotation Operations =====
    
    def rotate_vector(self, v: Vector3D) -> Vector3D:
        """
        Rotate a 3D vector using this quaternion.
        
        Uses the formula: v' = q * v * q⁻¹
        
        Where v is treated as a pure quaternion (w=0, xyz=vector).
        
        Args:
            v: Vector to rotate.
            
        Returns:
            Rotated vector.
        
        Example:
            >>> q = Quaternion.from_axis_angle(Vector3D(0, 0, 1), math.pi/2)
            >>> v = Vector3D(1, 0, 0)
            >>> rotated = q.rotate_vector(v)
            >>> print(rotated)  # Approximately (0, 1, 0)
        
        Note:
            The quaternion should be normalized for correct rotation.
        """
        # Convert vector to quaternion (w=0)
        v_quat = Quaternion(0, v.x, v.y, v.z)
        
        # Perform rotation: q * v * q^(-1)
        # For unit quaternions, conjugate == inverse
        result = self * v_quat * self.conjugate()
        
        return Vector3D(result.x, result.y, result.z)
    
    def to_rotation_matrix(self) -> List[List[float]]:
        """
        Convert quaternion to 3x3 rotation matrix.
        
        Returns:
            3x3 rotation matrix as list of lists (row-major order).
        
        Example:
            >>> q = Quaternion.from_axis_angle(Vector3D(0, 1, 0), math.pi/2)
            >>> matrix = q.to_rotation_matrix()
            >>> # matrix is 3x3, can be used with graphics APIs
        
        Note:
            The quaternion is normalized before conversion.
        """
        # Normalize first
        q = self.normalized()
        
        w, x, y, z = q.w, q.x, q.y, q.z
        
        # Rotation matrix from quaternion
        return [
            [1 - 2*y*y - 2*z*z,     2*x*y - 2*w*z,         2*x*z + 2*w*y],
            [    2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z,         2*y*z - 2*w*x],
            [    2*x*z - 2*w*y,     2*y*z + 2*w*x,     1 - 2*x*x - 2*y*y]
        ]
    
    def to_euler_angles(self) -> Tuple[float, float, float]:
        """
        Convert quaternion to Euler angles (roll, pitch, yaw).
        
        Uses the ZYX convention (yaw-pitch-roll / heading-attitude-bank):
        - Roll: Rotation around X axis
        - Pitch: Rotation around Y axis  
        - Yaw: Rotation around Z axis
        
        Returns:
            Tuple of (roll, pitch, yaw) in radians.
        
        Example:
            >>> q = Quaternion.from_euler_angles(0.1, 0.2, 0.3)
            >>> roll, pitch, yaw = q.to_euler_angles()
            >>> # roll ≈ 0.1, pitch ≈ 0.2, yaw ≈ 0.3
        
        Warning:
            Euler angles suffer from gimbal lock when pitch is ±90°.
            At gimbal lock, roll and yaw become indistinguishable.
        """
        # Normalize first
        q = self.normalized()
        w, x, y, z = q.w, q.x, q.y, q.z
        
        # Roll (x-axis rotation)
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = math.atan2(sinr_cosp, cosr_cosp)
        
        # Pitch (y-axis rotation)
        sinp = 2 * (w * y - z * x)
        if abs(sinp) >= 1:
            pitch = math.copysign(math.pi / 2, sinp)  # Use 90° if out of range
        else:
            pitch = math.asin(sinp)
        
        # Yaw (z-axis rotation)
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        yaw = math.atan2(siny_cosp, cosy_cosp)
        
        return (roll, pitch, yaw)
    
    def to_axis_angle(self) -> Tuple[Vector3D, float]:
        """
        Convert quaternion to axis-angle representation.
        
        Returns:
            Tuple of (axis, angle):
            - axis: Unit vector representing rotation axis
            - angle: Rotation angle in radians
        
        Example:
            >>> q = Quaternion.from_axis_angle(Vector3D(0, 1, 0), math.pi/4)
            >>> axis, angle = q.to_axis_angle()
            >>> # axis ≈ (0, 1, 0), angle ≈ π/4
        """
        # Normalize first
        q = self.normalized()
        
        # Handle identity quaternion
        if q.w >= 1.0 - 1e-10:
            return (Vector3D(1, 0, 0), 0.0)
        
        # Calculate angle: q.w = cos(angle/2)
        angle = 2 * math.acos(q.w)
        
        # Calculate axis
        s = math.sqrt(1 - q.w * q.w)
        if s < 1e-10:
            # If s is close to zero, direction is arbitrary
            axis = Vector3D(1, 0, 0)
        else:
            axis = Vector3D(q.x / s, q.y / s, q.z / s)
        
        return (axis, angle)
    
    # ===== Interpolation =====
    
    def slerp(self, other: 'Quaternion', t: float) -> 'Quaternion':
        """
        Spherical linear interpolation (SLERP).
        
        Provides smooth rotation interpolation along the shortest path
        on the 4D unit sphere. This gives constant angular velocity.
        
        Args:
            other: Target quaternion to interpolate toward.
            t: Interpolation factor in [0, 1].
               0 = this quaternion, 1 = other quaternion.
            
        Returns:
            Interpolated quaternion (normalized).
        
        Example:
            >>> start = Quaternion.identity()
            >>> end = Quaternion.from_axis_angle(Vector3D(0, 1, 0), math.pi)
            >>> 
            >>> # Animate rotation over time
            >>> for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
            ...     current = start.slerp(end, t)
            ...     render_with_rotation(current)
        
        Note:
            Automatically takes the shortest path (if dot < 0, negates one quaternion).
        """
        # Normalize inputs
        q1 = self.normalized()
        q2 = other.normalized()
        
        # Calculate dot product (cosine of angle)
        dot = q1.dot(q2)
        
        # If dot product is negative, negate q2 to take shorter path
        if dot < 0:
            q2 = -q2
            dot = -dot
        
        # If quaternions are very close, use linear interpolation
        # This avoids division by near-zero in sin(theta)
        if dot > 0.9995:
            result = q1 + (q2 - q1) * t
            return result.normalized()
        
        # Calculate angle between quaternions
        theta = math.acos(dot)
        sin_theta = math.sin(theta)
        
        # Calculate interpolation weights
        w1 = math.sin((1 - t) * theta) / sin_theta
        w2 = math.sin(t * theta) / sin_theta
        
        # Perform interpolation
        return q1 * w1 + q2 * w2
    
    def nlerp(self, other: 'Quaternion', t: float) -> 'Quaternion':
        """
        Normalized linear interpolation (NLERP).
        
        Faster than SLERP but doesn't maintain constant angular velocity.
        Good for small rotations or when performance matters.
        
        Args:
            other: Target quaternion.
            t: Interpolation factor in [0, 1].
        
        Returns:
            Interpolated and normalized quaternion.
        """
        # Take shorter path
        q2 = other
        if self.dot(other) < 0:
            q2 = -other
        
        # Linear interpolation
        result = Quaternion(
            self.w + (q2.w - self.w) * t,
            self.x + (q2.x - self.x) * t,
            self.y + (q2.y - self.y) * t,
            self.z + (q2.z - self.z) * t
        )
        
        return result.normalized()
    
    # ===== Utility Methods =====
    
    def copy(self) -> 'Quaternion':
        """Create a copy of this quaternion."""
        return Quaternion(self.w, self.x, self.y, self.z)
    
    def to_tuple(self) -> Tuple[float, float, float, float]:
        """Convert to tuple (w, x, y, z)."""
        return (self.w, self.x, self.y, self.z)
    
    def is_unit(self, tolerance: float = 1e-6) -> bool:
        """
        Check if this is a unit quaternion.
        
        Args:
            tolerance: Acceptable deviation from unit length.
        
        Returns:
            True if |q| ≈ 1.
        """
        return abs(self.length() - 1.0) < tolerance
    
    # ===== Static Factory Methods =====
    
    @staticmethod
    def identity() -> 'Quaternion':
        """
        Create identity quaternion (no rotation).
        
        Returns:
            Quaternion(1, 0, 0, 0)
        """
        return Quaternion(1, 0, 0, 0)
    
    @staticmethod
    def from_axis_angle(axis: Vector3D, angle: float) -> 'Quaternion':
        """
        Create quaternion from axis-angle representation.
        
        Args:
            axis: Rotation axis (will be normalized).
            angle: Rotation angle in radians.
            
        Returns:
            Quaternion representing the rotation.
        
        Example:
            >>> # 90 degrees around Y axis
            >>> q = Quaternion.from_axis_angle(Vector3D(0, 1, 0), math.pi/2)
            >>> 
            >>> # 45 degrees around arbitrary axis
            >>> q = Quaternion.from_axis_angle(Vector3D(1, 1, 0), math.pi/4)
        """
        # Normalize axis
        axis_normalized = axis.normalized()
        
        # Calculate quaternion components
        half_angle = angle / 2
        sin_half = math.sin(half_angle)
        cos_half = math.cos(half_angle)
        
        return Quaternion(
            cos_half,
            axis_normalized.x * sin_half,
            axis_normalized.y * sin_half,
            axis_normalized.z * sin_half
        )
    
    @staticmethod
    def from_euler_angles(roll: float, pitch: float, yaw: float) -> 'Quaternion':
        """
        Create quaternion from Euler angles.
        
        Uses ZYX convention (yaw-pitch-roll):
        - Roll: Rotation around X axis
        - Pitch: Rotation around Y axis
        - Yaw: Rotation around Z axis
        
        Args:
            roll: Rotation around X axis in radians.
            pitch: Rotation around Y axis in radians.
            yaw: Rotation around Z axis in radians.
            
        Returns:
            Quaternion representing the combined rotation.
        
        Example:
            >>> # Look 45 degrees to the right
            >>> q = Quaternion.from_euler_angles(0, 0, math.pi/4)
            >>> 
            >>> # Tilt head 30 degrees
            >>> q = Quaternion.from_euler_angles(math.pi/6, 0, 0)
        """
        # Calculate half angles
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        cp = math.cos(pitch * 0.5)
        sp = math.sin(pitch * 0.5)
        cr = math.cos(roll * 0.5)
        sr = math.sin(roll * 0.5)
        
        return Quaternion(
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy
        )
    
    @staticmethod
    def from_rotation_matrix(matrix: List[List[float]]) -> 'Quaternion':
        """
        Create quaternion from 3x3 rotation matrix.
        
        Uses Shepperd's method for numerical stability.
        
        Args:
            matrix: 3x3 rotation matrix as list of lists (row-major).
            
        Returns:
            Quaternion representing the same rotation.
        
        Example:
            >>> # Convert OpenGL rotation matrix to quaternion
            >>> matrix = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]  # 90° around X
            >>> q = Quaternion.from_rotation_matrix(matrix)
        """
        trace = matrix[0][0] + matrix[1][1] + matrix[2][2]
        
        if trace > 0:
            s = 0.5 / math.sqrt(trace + 1.0)
            w = 0.25 / s
            x = (matrix[2][1] - matrix[1][2]) * s
            y = (matrix[0][2] - matrix[2][0]) * s
            z = (matrix[1][0] - matrix[0][1]) * s
        elif matrix[0][0] > matrix[1][1] and matrix[0][0] > matrix[2][2]:
            s = 2.0 * math.sqrt(1.0 + matrix[0][0] - matrix[1][1] - matrix[2][2])
            w = (matrix[2][1] - matrix[1][2]) / s
            x = 0.25 * s
            y = (matrix[0][1] + matrix[1][0]) / s
            z = (matrix[0][2] + matrix[2][0]) / s
        elif matrix[1][1] > matrix[2][2]:
            s = 2.0 * math.sqrt(1.0 + matrix[1][1] - matrix[0][0] - matrix[2][2])
            w = (matrix[0][2] - matrix[2][0]) / s
            x = (matrix[0][1] + matrix[1][0]) / s
            y = 0.25 * s
            z = (matrix[1][2] + matrix[2][1]) / s
        else:
            s = 2.0 * math.sqrt(1.0 + matrix[2][2] - matrix[0][0] - matrix[1][1])
            w = (matrix[1][0] - matrix[0][1]) / s
            x = (matrix[0][2] + matrix[2][0]) / s
            y = (matrix[1][2] + matrix[2][1]) / s
            z = 0.25 * s
        
        return Quaternion(w, x, y, z).normalized()
    
    @staticmethod
    def look_rotation(forward: Vector3D, up: Vector3D = None) -> 'Quaternion':
        """
        Create quaternion that rotates to look in a direction.
        
        Creates a rotation where:
        - Forward direction becomes the given forward vector
        - Up direction is as close as possible to the given up vector
        
        Args:
            forward: Direction to look at (will be normalized).
            up: Up direction for orientation. Default: Vector3D(0, 1, 0)
            
        Returns:
            Quaternion representing the look rotation.
        
        Example:
            >>> # Look at a target
            >>> target = Vector3D(10, 5, 20)
            >>> position = Vector3D(0, 0, 0)
            >>> direction = (target - position).normalized()
            >>> q = Quaternion.look_rotation(direction)
        """
        if up is None:
            up = Vector3D.up()
        
        forward = forward.normalized()
        right = up.cross(forward).normalized()
        up = forward.cross(right)
        
        # Build rotation matrix from basis vectors
        matrix = [
            [right.x, up.x, forward.x],
            [right.y, up.y, forward.y],
            [right.z, up.z, forward.z]
        ]
        
        return Quaternion.from_rotation_matrix(matrix)
    
    @staticmethod
    def from_two_vectors(v1: Vector3D, v2: Vector3D) -> 'Quaternion':
        """
        Create quaternion that rotates v1 to v2.
        
        Args:
            v1: Source direction (will be normalized).
            v2: Target direction (will be normalized).
        
        Returns:
            Quaternion that rotates v1 to align with v2.
        
        Example:
            >>> v1 = Vector3D(1, 0, 0)
            >>> v2 = Vector3D(0, 1, 0)
            >>> q = Quaternion.from_two_vectors(v1, v2)
            >>> # q represents 90° rotation around Z axis
        """
        v1 = v1.normalized()
        v2 = v2.normalized()
        
        dot = v1.dot(v2)
        
        # Vectors are the same
        if dot > 0.999999:
            return Quaternion.identity()
        
        # Vectors are opposite
        if dot < -0.999999:
            # Find an orthogonal axis
            axis = Vector3D(1, 0, 0).cross(v1)
            if axis.length_squared() < 0.01:
                axis = Vector3D(0, 1, 0).cross(v1)
            axis = axis.normalized()
            return Quaternion.from_axis_angle(axis, math.pi)
        
        # General case
        axis = v1.cross(v2)
        s = math.sqrt((1 + dot) * 2)
        invs = 1 / s
        
        return Quaternion(
            s * 0.5,
            axis.x * invs,
            axis.y * invs,
            axis.z * invs
        ).normalized()
