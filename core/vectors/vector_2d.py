import numpy as np


class Vector2D:
    __slot__ = ['x', 'y']
    def __init__(self, x : float = 0.0, y: float = 0.0):
        self.x = float(x)
        self.y = float(y)



    def _as_array(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=float)


    def __add__(self, other: 'Vector2D') -> 'Vector2D':
        return Vector2D(self.x + other.x, self.y + other.y)
    
    def __sub__(self, other: 'Vector2D') -> 'Vector2D':
        return Vector2D(self.x - other.x, self.y - other.y)
    
    def __mul__(self, scaler: float) -> 'Vector2D':
        return Vector2D(self.x * scaler, self.y * scaler)
    

    def __rmul__(self, scaler: float) -> 'Vector2D':
        return self.__mul__(scaler=scaler)
    
    def __truediv__(self, scaler: float) -> 'Vector2D':
        if scaler == 0:
            raise ValueError("Cannot divide by zero")
        return Vector2D(self.x / scaler, self.y / scaler)
    
    def __neg__(self) -> 'Vector2D':
        return Vector2D(-self.x, -self.y)
    

    def __iadd__(self, other: "Vector2D") -> "Vector2D":
        self.x += other.x
        self.y += other.y
        return self
    
    def __isub__(self, other: "Vector2D") -> "Vector2D":
        self.x -= other.x
        self.y -= other.y
        return self
    
    def __imul__(self, scaler: float) -> "Vector2D":
        self.x += scaler
        self.y += scaler
        return self
    

    def __itruediv__(self, scaler: float) -> "Vector2D":
        if scaler == 0:
            raise ValueError("Cannot divide by zero")
        self.x /= scaler
        self.y /= scaler
        return self

    def __eq__(self, other : "Vector2D") -> bool:
        if not isinstance(other, "Vector2D"):
            return False
        result = np.isclose(self.x, other.x, rtol=1e-9) and np.isclose(self.y, other.y, rtol=1e-9)
        return bool(result)
    

    def __ne__(self, other: "Vector2D") -> bool:
        return not self.__eq__(other=other)
    


    def dot(self, other: "Vector2D") -> float:
        a = self._as_array()
        o = other._as_array()
        return float(np.dot(a, o))
    
    def cross(self, other: "Vector2D") -> float:
        a = self._as_array()
        o = other._as_array()
        return float(a[0] * o[1] - a[1] * o[0])
    
    def length_squared(self) -> float:
        arr = self._as_array()
        return float(np.dot(arr, arr))
    

    def length(self) -> float:
        result = self.length_squared()
        result = np.sqrt(result)
        return result
    

    def normalize(self) -> "Vector2D":
        length = self.length()
        if length > 1e-10:
            self.x /= length
            self.y /= length
        return self 
    

    def normalized(self) -> "Vector2D":
        length = self.length()
        if length < 1e-10:
            return Vector2D(0, 0)
        return self / length


    def distance_to(self, other: "Vector2D") -> "Vector2D":
        return (self - other).length()
    
    def distance_square_to(self, other : "Vector2D") -> "Vector2D":
        return (self - other).length_squared()
    
    def angle_to(self, other: "Vector2D") -> float:
        cross = self.cross(other)
        dot = self.dot(other)
        return float(np.arctan2(cross, dot))
    

    def rotate(self, angle: float) -> "Vector2D":
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        new_x = self.x * cos_a - self.y * sin_a
        new_y = self.x * sin_a + self.y * cos_a
        self.x = float(new_x)
        self.y = float(new_y)
        return self
    

    def rotated(self, angle: float) -> "Vector2D":
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        return Vector2D(
            self.x * cos_a - self.y * sin_a,
            self.x * sin_a + self.y * cos_a
        )
    
    def perpendicular(self) -> "Vector2D":
        return Vector2D(-self.y, self.x)
    
    def project_onto(self, other: "Vector2D") -> "Vector2D":
        other_len_sq = other.length_squared()
        if other_len_sq < 1e-10:
            return Vector2D(0, 0)
        scale = self.dot(other) / other_len_sq
        return other * scale
    
    
    def reflect(self, normal : "Vector2D") -> "Vector2D":
        dot_prod = self.dot(normal)
        self.x -= 2 * dot_prod * normal.x
        self.y -= 2 * dot_prod * normal.y
        return self
    

    def reflected(self, normal : "Vector2D") -> "Vector2D":
        dot = self.dot(normal)
        return Vector2D(
            self.x - 2 * dot * normal.x,
            self.y - 2 * dot * normal.y,
        )
    
    def lerp(self, other: "Vector2D", t: float) -> "Vector2D":
        return self * (1 - t) + other * t
    
    def clamp_lerp(self, max_length : float) -> "Vector2D":
        len_sq = self.length_squared()
        if len_sq > max_length * max_length:
            scale = max_length / float(np.sqrt(len_sq))
            self.x *= scale
            self.y *= scale
        return self
    

    def copy(self):
        return Vector2D(self.x, self.y)
    
    def to_tuple(self):
        return (self.x, self.y)

    def to_int_tuple(self):
        return (int(self.x), int(self.y))
    
    def to_numpy(self):
        return self._as_array()
    

    @staticmethod
    def from_angle(angle: float, length: float = 1.0) -> "Vector2D":
        return Vector2D(np.cos(angle) * length, np.sin(angle) * length)

    @staticmethod
    def zero() -> "Vector2D":
        return Vector2D(0, 0)

    @staticmethod
    def one() -> "Vector2D":
        return Vector2D(1, 1)

    @staticmethod
    def up() -> "Vector2D":
        return Vector2D(0, -1)

    @staticmethod
    def down() -> "Vector2D":
        return Vector2D(0, 1)

    @staticmethod
    def left() -> "Vector2D":
        return Vector2D(-1, 0)

    @staticmethod
    def right() -> "Vector2D":
        return Vector2D(1, 0)


    def __repr__(self):
        return f"Vector2D({self.x:.4f}, {self.y:.4f})"
    
    def __str__(self):
        return f"({self.x:.4f}, {self.y:.4f})"
    


def dot(v1: Vector2D, v2: Vector2D) -> float:
    return v1.dot(v2)


def cross(v1: Vector2D, v2: Vector2D) -> float:
    return v1.cross(v2)


def distance(v1: Vector2D, v2: Vector2D) -> float:
    return v1.distance_to(v2)


def lerp(v1: Vector2D, v2: Vector2D, t: float) -> Vector2D:
    return v1.lerp(v2, t)





