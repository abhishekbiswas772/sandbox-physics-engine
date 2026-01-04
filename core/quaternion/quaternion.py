"""
Quaternion Implementation
Complete quaternion mathematics for 3D rotation without gimbal lock.
"""

import math
from typing import Tuple
from .vector3d import Vector3D


class Quaternion:
    """
    Quaternion class for 3D rotations.
    
    Quaternion: q = w + xi + yj + zk
    where i² = j² = k² = ijk = -1
    """
    
    __slots__ = ['w', 'x', 'y', 'z']
    
    def __init__(self, w: float = 1.0, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        """
        Initialize quaternion.
        
        Args:
            w: Scalar (real) component
            x: i component
            y: j component
            z: k component
        """
        self.w = float(w)
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
    
    # ===== Basic Operations =====
    
    def __add__(self, other: 'Quaternion') -> 'Quaternion':
        """Add two quaternions."""
        return Quaternion(
            self.w + other.w,
            self.x + other.x,
            self.y + other.y,
            self.z + other.z
        )
    
    def __sub__(self, other: 'Quaternion') -> 'Quaternion':
        """Subtract two quaternions."""
        return Quaternion(
            self.w - other.w,
            self.x - other.x,
            self.y - other.y,
            self.z - other.z
        )
    
    def __mul__(self, other) -> 'Quaternion':
        """
        Multiply quaternion by scalar or another quaternion.
        Quaternion multiplication is NOT commutative!
        """
        if isinstance(other, (int, float)):
            # Scalar multiplication
            return Quaternion(self.w * other, self.x * other, 
                            self.y * other, self.z * other)
        elif isinstance(other, Quaternion):
            # Quaternion multiplication (Hamilton product)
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
        """Divide quaternion by scalar."""
        if scalar == 0:
            raise ValueError("Cannot divide by zero")
        return Quaternion(self.w / scalar, self.x / scalar,
                         self.y / scalar, self.z / scalar)
    
    def __neg__(self) -> 'Quaternion':
        """Negate quaternion."""
        return Quaternion(-self.w, -self.x, -self.y, -self.z)
    
    # ===== Comparison =====
    
    def __eq__(self, other: 'Quaternion') -> bool:
        """Check equality (with tolerance)."""
        if not isinstance(other, Quaternion):
            return False
        return (math.isclose(self.w, other.w, rel_tol=1e-9) and
                math.isclose(self.x, other.x, rel_tol=1e-9) and
                math.isclose(self.y, other.y, rel_tol=1e-9) and
                math.isclose(self.z, other.z, rel_tol=1e-9))
    
    # ===== String Representation =====
    
    def __repr__(self) -> str:
        """String representation."""
        return f"Quaternion({self.w:.4f}, {self.x:.4f}, {self.y:.4f}, {self.z:.4f})"
    
    def __str__(self) -> str:
        """Readable string."""
        return f"{self.w:.4f} + {self.x:.4f}i + {self.y:.4f}j + {self.z:.4f}k"
    
    # ===== Quaternion Operations =====
    
    def length_squared(self) -> float:
        """Calculate squared magnitude."""
        return self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z
    
    def length(self) -> float:
        """Calculate magnitude."""
        return math.sqrt(self.length_squared())
    
    def normalized(self) -> 'Quaternion':
        """Get normalized copy (unit quaternion)."""
        length = self.length()
        if length < 1e-10:
            return Quaternion.identity()
        return self / length
    
    def normalize(self) -> 'Quaternion':
        """Normalize in-place (convert to unit quaternion)."""
        length = self.length()
        if length > 1e-10:
            self.w /= length
            self.x /= length
            self.y /= length
            self.z /= length
        return self
    
    def conjugate(self) -> 'Quaternion':
        """
        Get conjugate (q* = w - xi - yj - zk).
        For unit quaternions, conjugate = inverse.
        """
        return Quaternion(self.w, -self.x, -self.y, -self.z)
    
    def inverse(self) -> 'Quaternion':
        """Get inverse quaternion."""
        len_sq = self.length_squared()
        if len_sq < 1e-10:
            raise ValueError("Cannot invert zero quaternion")
        conj = self.conjugate()
        return conj / len_sq
    
    def dot(self, other: 'Quaternion') -> float:
        """Calculate dot product."""
        return self.w * other.w + self.x * other.x + self.y * other.y + self.z * other.z
    
    # ===== Rotation Operations =====
    
    def rotate_vector(self, v: Vector3D) -> Vector3D:
        """
        Rotate a 3D vector using this quaternion.
        Formula: v' = q * v * q^(-1)
        
        Args:
            v: Vector to rotate
            
        Returns:
            Rotated vector
        """
        # Convert vector to quaternion (w=0)
        v_quat = Quaternion(0, v.x, v.y, v.z)
        
        # Perform rotation: q * v * q^(-1)
        result = self * v_quat * self.conjugate()
        
        return Vector3D(result.x, result.y, result.z)
    
    def to_rotation_matrix(self) -> list:
        """
        Convert quaternion to 3x3 rotation matrix.
        
        Returns:
            3x3 rotation matrix as list of lists
        """
        # Normalize first
        q = self.normalized()
        
        w, x, y, z = q.w, q.x, q.y, q.z
        
        return [
            [1 - 2*y*y - 2*z*z,     2*x*y - 2*w*z,         2*x*z + 2*w*y],
            [    2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z,         2*y*z - 2*w*x],
            [    2*x*z - 2*w*y,     2*y*z + 2*w*x,     1 - 2*x*x - 2*y*y]
        ]
    
    def to_euler_angles(self) -> Tuple[float, float, float]:
        """
        Convert quaternion to Euler angles (roll, pitch, yaw).
        Convention: ZYX (yaw-pitch-roll)
        
        Returns:
            (roll, pitch, yaw) in radians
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
            pitch = math.copysign(math.pi / 2, sinp)  # Use 90 degrees if out of range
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
            (axis, angle) where axis is Vector3D and angle in radians
        """
        # Normalize first
        q = self.normalized()
        
        # Handle identity quaternion
        if q.w >= 1.0 - 1e-10:
            return (Vector3D(1, 0, 0), 0.0)
        
        # Calculate angle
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
        Provides smooth rotation interpolation.
        
        Args:
            other: Target quaternion
            t: Interpolation factor [0, 1]
            
        Returns:
            Interpolated quaternion
        """
        # Normalize inputs
        q1 = self.normalized()
        q2 = other.normalized()
        
        # Calculate dot product
        dot = q1.dot(q2)
        
        # If dot product is negative, negate q2 to take shorter path
        if dot < 0:
            q2 = -q2
            dot = -dot
        
        # If quaternions are very close, use linear interpolation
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
    
    # ===== Utility Methods =====
    
    def copy(self) -> 'Quaternion':
        """Create a copy of this quaternion."""
        return Quaternion(self.w, self.x, self.y, self.z)
    
    def to_tuple(self) -> Tuple[float, float, float, float]:
        """Convert to tuple (w, x, y, z)."""
        return (self.w, self.x, self.y, self.z)
    
    # ===== Static Factory Methods =====
    
    @staticmethod
    def identity() -> 'Quaternion':
        """Create identity quaternion (no rotation)."""
        return Quaternion(1, 0, 0, 0)
    
    @staticmethod
    def from_axis_angle(axis: Vector3D, angle: float) -> 'Quaternion':
        """
        Create quaternion from axis-angle representation.
        
        Args:
            axis: Rotation axis (will be normalized)
            angle: Rotation angle in radians
            
        Returns:
            Quaternion representing the rotation
        """
        # Normalize axis
        axis_normalized = axis.normalized()
        
        # Calculate half angle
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
        Convention: ZYX (yaw-pitch-roll)
        
        Args:
            roll: Rotation around x-axis (radians)
            pitch: Rotation around y-axis (radians)
            yaw: Rotation around z-axis (radians)
            
        Returns:
            Quaternion representing the rotation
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
    def from_rotation_matrix(matrix: list) -> 'Quaternion':
        """
        Create quaternion from 3x3 rotation matrix.
        
        Args:
            matrix: 3x3 rotation matrix as list of lists
            
        Returns:
            Quaternion representing the rotation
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
        
        Args:
            forward: Direction to look at
            up: Up direction (default: world up)
            
        Returns:
            Quaternion representing the rotation
        """
        if up is None:
            up = Vector3D.up()
        
        forward = forward.normalized()
        right = up.cross(forward).normalized()
        up = forward.cross(right)
        
        # Build rotation matrix
        matrix = [
            [right.x, up.x, forward.x],
            [right.y, up.y, forward.y],
            [right.z, up.z, forward.z]
        ]
        
        return Quaternion.from_rotation_matrix(matrix)