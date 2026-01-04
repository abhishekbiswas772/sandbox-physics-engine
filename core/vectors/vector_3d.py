import numpy as np


class Vector3D:
    __slot__ = ['x', 'y', 'z']
    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)



    def _as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=float)


    def __add__(self, other: 'Vector3D') -> 'Vector3D':
        return Vector3D(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: 'Vector3D') -> 'Vector3D':
        return Vector3D(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, scaler: float) -> 'Vector3D':
        return Vector3D(self.x * scaler, self.y * scaler, self.z * scaler)


    def __rmul__(self, scaler: float) -> 'Vector3D':
        return self.__mul__(scaler=scaler)

    def __truediv__(self, scaler: float) -> 'Vector3D':
        if scaler == 0:
            raise ValueError("Cannot divide by zero")
        return Vector3D(self.x / scaler, self.y / scaler, self.z / scaler)

    def __neg__(self) -> 'Vector3D':
        return Vector3D(-self.x, -self.y, -self.z)


    def __iadd__(self, other: "Vector3D") -> "Vector3D":
        self.x += other.x
        self.y += other.y
        self.z += other.z
        return self

    def __isub__(self, other: "Vector3D") -> "Vector3D":
        self.x -= other.x
        self.y -= other.y
        self.z -= other.z
        return self

    def __imul__(self, scaler: float) -> "Vector3D":
        self.x *= scaler
        self.y *= scaler
        self.z *= scaler
        return self


    def __itruediv__(self, scaler: float) -> "Vector3D":
        if scaler == 0:
            raise ValueError("Cannot divide by zero")
        self.x /= scaler
        self.y /= scaler
        self.z /= scaler
        return self

    def __eq__(self, other: "Vector3D") -> bool:
        if not isinstance(other, Vector3D):
            return False
        result = (np.isclose(self.x, other.x, rtol=1e-9) and
                  np.isclose(self.y, other.y, rtol=1e-9) and
                  np.isclose(self.z, other.z, rtol=1e-9))
        return bool(result)


    def __ne__(self, other: "Vector3D") -> bool:
        return not self.__eq__(other=other)



    def dot(self, other: "Vector3D") -> float:
        a = self._as_array()
        o = other._as_array()
        return float(np.dot(a, o))

    def cross(self, other: "Vector3D") -> "Vector3D":
        """Returns the cross product as a new Vector3D"""
        a = self._as_array()
        o = other._as_array()
        result = np.cross(a, o)
        return Vector3D(result[0], result[1], result[2])

    def length_squared(self) -> float:
        arr = self._as_array()
        return float(np.dot(arr, arr))


    def length(self) -> float:
        result = self.length_squared()
        result = np.sqrt(result)
        return result


    def normalize(self) -> "Vector3D":
        length = self.length()
        if length > 1e-10:
            self.x /= length
            self.y /= length
            self.z /= length
        return self


    def normalized(self) -> "Vector3D":
        length = self.length()
        if length < 1e-10:
            return Vector3D(0, 0, 0)
        return self / length


    def distance_to(self, other: "Vector3D") -> float:
        return (self - other).length()

    def distance_square_to(self, other: "Vector3D") -> float:
        return (self - other).length_squared()

    def angle_to(self, other: "Vector3D") -> float:
        """Returns the angle between two vectors in radians"""
        dot_prod = self.dot(other)
        len_prod = self.length() * other.length()
        if len_prod < 1e-10:
            return 0.0
        cos_angle = np.clip(dot_prod / len_prod, -1.0, 1.0)
        return float(np.arccos(cos_angle))


    def rotate_x(self, angle: float) -> "Vector3D":
        """Rotate around X-axis (in-place)"""
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        new_y = self.y * cos_a - self.z * sin_a
        new_z = self.y * sin_a + self.z * cos_a
        self.y = float(new_y)
        self.z = float(new_z)
        return self

    def rotate_y(self, angle: float) -> "Vector3D":
        """Rotate around Y-axis (in-place)"""
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        new_x = self.x * cos_a + self.z * sin_a
        new_z = -self.x * sin_a + self.z * cos_a
        self.x = float(new_x)
        self.z = float(new_z)
        return self

    def rotate_z(self, angle: float) -> "Vector3D":
        """Rotate around Z-axis (in-place)"""
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        new_x = self.x * cos_a - self.y * sin_a
        new_y = self.x * sin_a + self.y * cos_a
        self.x = float(new_x)
        self.y = float(new_y)
        return self


    def rotated_x(self, angle: float) -> "Vector3D":
        """Rotate around X-axis (returns new vector)"""
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        return Vector3D(
            self.x,
            self.y * cos_a - self.z * sin_a,
            self.y * sin_a + self.z * cos_a
        )

    def rotated_y(self, angle: float) -> "Vector3D":
        """Rotate around Y-axis (returns new vector)"""
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        return Vector3D(
            self.x * cos_a + self.z * sin_a,
            self.y,
            -self.x * sin_a + self.z * cos_a
        )

    def rotated_z(self, angle: float) -> "Vector3D":
        """Rotate around Z-axis (returns new vector)"""
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        return Vector3D(
            self.x * cos_a - self.y * sin_a,
            self.x * sin_a + self.y * cos_a,
            self.z
        )

    def project_onto(self, other: "Vector3D") -> "Vector3D":
        other_len_sq = other.length_squared()
        if other_len_sq < 1e-10:
            return Vector3D(0, 0, 0)
        scale = self.dot(other) / other_len_sq
        return other * scale


    def reflect(self, normal: "Vector3D") -> "Vector3D":
        dot_prod = self.dot(normal)
        self.x -= 2 * dot_prod * normal.x
        self.y -= 2 * dot_prod * normal.y
        self.z -= 2 * dot_prod * normal.z
        return self


    def reflected(self, normal: "Vector3D") -> "Vector3D":
        dot = self.dot(normal)
        return Vector3D(
            self.x - 2 * dot * normal.x,
            self.y - 2 * dot * normal.y,
            self.z - 2 * dot * normal.z,
        )

    def lerp(self, other: "Vector3D", t: float) -> "Vector3D":
        return self * (1 - t) + other * t

    def clamp_lerp(self, max_length: float) -> "Vector3D":
        len_sq = self.length_squared()
        if len_sq > max_length * max_length:
            scale = max_length / float(np.sqrt(len_sq))
            self.x *= scale
            self.y *= scale
            self.z *= scale
        return self


    def copy(self):
        return Vector3D(self.x, self.y, self.z)

    def to_tuple(self):
        return (self.x, self.y, self.z)

    def to_int_tuple(self):
        return (int(self.x), int(self.y), int(self.z))

    def to_numpy(self):
        return self._as_array()


    @staticmethod
    def from_spherical(radius: float, theta: float, phi: float) -> "Vector3D":
        """
        Create vector from spherical coordinates
        theta: angle from positive z-axis (0 to pi)
        phi: angle from positive x-axis in xy-plane (0 to 2*pi)
        """
        x = radius * np.sin(theta) * np.cos(phi)
        y = radius * np.sin(theta) * np.sin(phi)
        z = radius * np.cos(theta)
        return Vector3D(x, y, z)

    @staticmethod
    def zero() -> "Vector3D":
        return Vector3D(0, 0, 0)

    @staticmethod
    def one() -> "Vector3D":
        return Vector3D(1, 1, 1)

    @staticmethod
    def up() -> "Vector3D":
        return Vector3D(0, 1, 0)

    @staticmethod
    def down() -> "Vector3D":
        return Vector3D(0, -1, 0)

    @staticmethod
    def left() -> "Vector3D":
        return Vector3D(-1, 0, 0)

    @staticmethod
    def right() -> "Vector3D":
        return Vector3D(1, 0, 0)

    @staticmethod
    def forward() -> "Vector3D":
        return Vector3D(0, 0, 1)

    @staticmethod
    def back() -> "Vector3D":
        return Vector3D(0, 0, -1)


    def __repr__(self):
        return f"Vector3D({self.x:.4f}, {self.y:.4f}, {self.z:.4f})"

    def __str__(self):
        return f"({self.x:.4f}, {self.y:.4f}, {self.z:.4f})"



def dot(v1: Vector3D, v2: Vector3D) -> float:
    return v1.dot(v2)


def cross(v1: Vector3D, v2: Vector3D) -> Vector3D:
    return v1.cross(v2)


def distance(v1: Vector3D, v2: Vector3D) -> float:
    return v1.distance_to(v2)


def lerp(v1: Vector3D, v2: Vector3D, t: float) -> Vector3D:
    return v1.lerp(v2, t)
