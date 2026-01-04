from typing import Optional, Tuple
from core.vectors.vector_2d import Vector2D
from core.vectors.vector_3d import Vector3D


class State2D:
    """
    State container for 2D physics simulations.

    Encapsulates position, velocity, and acceleration for a 2D physics object.
    Used to store and manage the complete kinematic state of an object in
    2D space, commonly used with numerical integrators.

    Attributes:
        position: Position vector in 2D space (Vector2D)
        velocity: Velocity vector in 2D space (Vector2D)
        acceleration: Acceleration vector in 2D space (Vector2D)

    Example:
        >>> pos = Vector2D(10, 20)
        >>> vel = Vector2D(5, -3)
        >>> state = State2D(position=pos, velocity=vel)
        >>> print(state)
        State2D(pos=(10.0000, 20.0000), vel=(5.0000, -3.0000))
    """

    def __init__(self,
                 position: Optional[Vector2D] = None,
                 velocity: Optional[Vector2D] = None,
                 acceleration: Optional[Vector2D] = None):
        """
        Initialize a 2D state.

        Args:
            position: Initial position vector. Defaults to Vector2D(0, 0)
            velocity: Initial velocity vector. Defaults to Vector2D(0, 0)
            acceleration: Initial acceleration vector. Defaults to Vector2D(0, 0)
        """
        self.position = position if position is not None else Vector2D()
        self.velocity = velocity if velocity is not None else Vector2D()
        self.acceleration = acceleration if acceleration is not None else Vector2D()

    def copy(self) -> "State2D":
        """
        Create a deep copy of this state.

        Returns:
            New State2D instance with copied vectors

        Example:
            >>> state1 = State2D(Vector2D(1, 2), Vector2D(3, 4))
            >>> state2 = state1.copy()
            >>> state2.position.x = 10
            >>> state1.position.x  # Original unchanged
            1.0
        """
        return State2D(
            self.position.copy(),
            self.velocity.copy(),
            self.acceleration.copy()
        )

    def kinetic_energy(self, mass: float = 1.0) -> float:
        """
        Calculate kinetic energy: KE = 0.5 * m * v²

        Args:
            mass: Mass of the object (default: 1.0 kg)

        Returns:
            Kinetic energy in Joules

        Example:
            >>> state = State2D(velocity=Vector2D(3, 4))
            >>> state.kinetic_energy(mass=2.0)
            25.0
        """
        speed_squared = self.velocity.length_squared()
        return 0.5 * mass * speed_squared

    def momentum(self, mass: float = 1.0) -> Vector2D:
        """
        Calculate linear momentum: p = m * v

        Args:
            mass: Mass of the object (default: 1.0 kg)

        Returns:
            Momentum vector

        Example:
            >>> state = State2D(velocity=Vector2D(2, 3))
            >>> p = state.momentum(mass=5.0)
            >>> print(p)
            (10.0000, 15.0000)
        """
        return self.velocity * mass

    def to_tuple(self) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
        """
        Convert state to nested tuples.

        Returns:
            Tuple of (position, velocity, acceleration) tuples

        Example:
            >>> state = State2D(Vector2D(1, 2), Vector2D(3, 4))
            >>> state.to_tuple()
            ((1.0, 2.0), (3.0, 4.0), (0.0, 0.0))
        """
        return (
            self.position.to_tuple(),
            self.velocity.to_tuple(),
            self.acceleration.to_tuple()
        )

    def __eq__(self, other: "State2D") -> bool:
        """
        Check equality with another State2D.

        Args:
            other: Another State2D instance

        Returns:
            True if all vectors are equal
        """
        if not isinstance(other, State2D):
            return False
        return (self.position == other.position and
                self.velocity == other.velocity and
                self.acceleration == other.acceleration)

    def __repr__(self) -> str:
        """Return detailed string representation."""
        return (f"State2D(position={repr(self.position)}, "
                f"velocity={repr(self.velocity)}, "
                f"acceleration={repr(self.acceleration)})")

    def __str__(self) -> str:
        """Return readable string representation."""
        return (f"State2D(pos={str(self.position)}, "
                f"vel={str(self.velocity)}, "
                f"acc={str(self.acceleration)})")


class State3D:
    """
    State container for 3D physics simulations.

    Encapsulates position, velocity, and acceleration for a 3D physics object.
    Used to store and manage the complete kinematic state of an object in
    3D space, commonly used with numerical integrators.

    Attributes:
        position: Position vector in 3D space (Vector3D)
        velocity: Velocity vector in 3D space (Vector3D)
        acceleration: Acceleration vector in 3D space (Vector3D)

    Example:
        >>> pos = Vector3D(10, 20, 30)
        >>> vel = Vector3D(5, -3, 2)
        >>> state = State3D(position=pos, velocity=vel)
        >>> print(state)
        State3D(pos=(10.0000, 20.0000, 30.0000), vel=(5.0000, -3.0000, 2.0000))
    """

    def __init__(self,
                 position: Optional[Vector3D] = None,
                 velocity: Optional[Vector3D] = None,
                 acceleration: Optional[Vector3D] = None):
        """
        Initialize a 3D state.

        Args:
            position: Initial position vector. Defaults to Vector3D(0, 0, 0)
            velocity: Initial velocity vector. Defaults to Vector3D(0, 0, 0)
            acceleration: Initial acceleration vector. Defaults to Vector3D(0, 0, 0)
        """
        self.position = position if position is not None else Vector3D()
        self.velocity = velocity if velocity is not None else Vector3D()
        self.acceleration = acceleration if acceleration is not None else Vector3D()

    def copy(self) -> "State3D":
        """
        Create a deep copy of this state.

        Returns:
            New State3D instance with copied vectors

        Example:
            >>> state1 = State3D(Vector3D(1, 2, 3), Vector3D(4, 5, 6))
            >>> state2 = state1.copy()
            >>> state2.position.x = 10
            >>> state1.position.x  # Original unchanged
            1.0
        """
        return State3D(
            self.position.copy(),
            self.velocity.copy(),
            self.acceleration.copy()
        )

    def kinetic_energy(self, mass: float = 1.0) -> float:
        """
        Calculate kinetic energy: KE = 0.5 * m * v²

        Args:
            mass: Mass of the object (default: 1.0 kg)

        Returns:
            Kinetic energy in Joules

        Example:
            >>> state = State3D(velocity=Vector3D(3, 4, 0))
            >>> state.kinetic_energy(mass=2.0)
            25.0
        """
        speed_squared = self.velocity.length_squared()
        return 0.5 * mass * speed_squared

    def momentum(self, mass: float = 1.0) -> Vector3D:
        """
        Calculate linear momentum: p = m * v

        Args:
            mass: Mass of the object (default: 1.0 kg)

        Returns:
            Momentum vector

        Example:
            >>> state = State3D(velocity=Vector3D(2, 3, 4))
            >>> p = state.momentum(mass=5.0)
            >>> print(p)
            (10.0000, 15.0000, 20.0000)
        """
        return self.velocity * mass

    def angular_momentum(self, mass: float = 1.0) -> Vector3D:
        """
        Calculate angular momentum: L = r × p = m * (r × v)

        Args:
            mass: Mass of the object (default: 1.0 kg)

        Returns:
            Angular momentum vector

        Example:
            >>> state = State3D(Vector3D(1, 0, 0), Vector3D(0, 1, 0))
            >>> L = state.angular_momentum(mass=2.0)
            >>> print(L)
            (0.0000, 0.0000, 2.0000)
        """
        return self.position.cross(self.velocity) * mass

    def to_tuple(self) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
        """
        Convert state to nested tuples.

        Returns:
            Tuple of (position, velocity, acceleration) tuples

        Example:
            >>> state = State3D(Vector3D(1, 2, 3), Vector3D(4, 5, 6))
            >>> state.to_tuple()
            ((1.0, 2.0, 3.0), (4.0, 5.0, 6.0), (0.0, 0.0, 0.0))
        """
        return (
            self.position.to_tuple(),
            self.velocity.to_tuple(),
            self.acceleration.to_tuple()
        )

    def __eq__(self, other: "State3D") -> bool:
        """
        Check equality with another State3D.

        Args:
            other: Another State3D instance

        Returns:
            True if all vectors are equal
        """
        if not isinstance(other, State3D):
            return False
        return (self.position == other.position and
                self.velocity == other.velocity and
                self.acceleration == other.acceleration)

    def __repr__(self) -> str:
        """Return detailed string representation."""
        return (f"State3D(position={repr(self.position)}, "
                f"velocity={repr(self.velocity)}, "
                f"acceleration={repr(self.acceleration)})")

    def __str__(self) -> str:
        """Return readable string representation."""
        return (f"State3D(pos={str(self.position)}, "
                f"vel={str(self.velocity)}, "
                f"acc={str(self.acceleration)})")
