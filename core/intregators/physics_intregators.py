from typing import Callable, Dict, List
from core.vectors.vector_2d import Vector2D
from core.vectors.vector_3d import Vector3D
from core.intregators.states import State2D, State3D
from core.intregators.intregators import Integrator


class PhysicsIntegrator2D:
    """
    High-level 2D physics integrator with state management.

    Wraps low-level integration methods with convenient state-based API.
    Automatically handles position history for Verlet integration and
    provides a consistent interface across different integration methods.

    Attributes:
        method: Name of the integration method being used
        old_positions: Dictionary storing previous positions for Verlet method

    Example:
        >>> integrator = PhysicsIntegrator2D(method='semi_implicit_euler')
        >>> state = State2D(position=Vector2D(0, 10), velocity=Vector2D(5, 0))
        >>> gravity = Vector2D(0, -9.8)
        >>> new_state = integrator.integrate(state, gravity, dt=0.01)
    """

    VALID_METHODS = ['euler', 'semi_implicit_euler', 'verlet', 'velocity_verlet', 'rk4']

    def __init__(self, method: str = 'semi_implicit_euler'):
        """
        Initialize the physics integrator.

        Args:
            method: Integration method to use. Options:
                - 'euler': Explicit Euler (simple but unstable)
                - 'semi_implicit_euler': Semi-implicit Euler (default, stable)
                - 'verlet': Verlet integration (energy conserving)
                - 'velocity_verlet': Velocity Verlet (accurate, needs force func)
                - 'rk4': 4th-order Runge-Kutta (most accurate)

        Raises:
            ValueError: If method is not recognized

        Example:
            >>> integrator = PhysicsIntegrator2D('verlet')
        """
        if method not in self.VALID_METHODS:
            raise ValueError(
                f"Unknown method '{method}'. "
                f"Valid methods are: {', '.join(self.VALID_METHODS)}"
            )
        self.method = method
        self.old_positions: Dict[int, Vector2D] = {}

    def integrate(self,
                  state: State2D,
                  acceleration: Vector2D,
                  dt: float,
                  obj_id: int = 0,
                  acceleration_func: Callable[[State2D], Vector2D] = None) -> State2D:
        """
        Integrate one time step forward.

        Args:
            state: Current state of the object
            acceleration: Current acceleration vector
            dt: Time step size
            obj_id: Unique identifier for this object (required for Verlet)
            acceleration_func: Function to compute acceleration from state
                             (required for velocity_verlet and rk4 methods)

        Returns:
            New state after time step dt

        Raises:
            ValueError: If required acceleration_func is not provided

        Example:
            >>> state = State2D(Vector2D(0, 100), Vector2D(10, 0))
            >>> acc = Vector2D(0, -9.8)
            >>> new_state = integrator.integrate(state, acc, 0.01)
        """
        if self.method == 'euler':
            new_pos, new_vel = Integrator.euler_explicit(
                state.position, state.velocity, acceleration, dt
            )
            return State2D(new_pos, new_vel, acceleration)

        elif self.method == 'semi_implicit_euler':
            new_pos, new_vel = Integrator.euler_semi_implicit(
                state.position, state.velocity, acceleration, dt
            )
            return State2D(new_pos, new_vel, acceleration)

        elif self.method == 'verlet':
            if obj_id not in self.old_positions:
                # First step: bootstrap with semi-implicit Euler
                self.old_positions[obj_id] = state.position.copy()
                new_pos, new_vel = Integrator.euler_semi_implicit(
                    state.position, state.velocity, acceleration, dt
                )
            else:
                # Standard Verlet step
                new_pos = Integrator.verlet(
                    state.position, self.old_positions[obj_id], acceleration, dt
                )
                # Compute velocity from position difference
                new_vel = (new_pos - state.position) / dt
                self.old_positions[obj_id] = state.position.copy()

            return State2D(new_pos, new_vel, acceleration)

        elif self.method == 'velocity_verlet':
            if acceleration_func is None:
                raise ValueError("velocity_verlet method requires acceleration_func")

            # Adapter function to convert State-based func to (pos, vel) func
            def adapted_func(pos, vel):
                return acceleration_func(State2D(pos, vel))

            new_pos, new_vel = Integrator.velocity_verlet(
                state.position, state.velocity, acceleration, adapted_func, dt
            )
            new_acc = acceleration_func(State2D(new_pos, new_vel))
            return State2D(new_pos, new_vel, new_acc)

        elif self.method == 'rk4':
            if acceleration_func is None:
                raise ValueError("rk4 method requires acceleration_func")

            # Adapter function to convert State-based func to (pos, vel) func
            def adapted_func(pos, vel):
                return acceleration_func(State2D(pos, vel))

            new_pos, new_vel = Integrator.rk4(
                state.position, state.velocity, adapted_func, dt
            )
            new_acc = acceleration_func(State2D(new_pos, new_vel))
            return State2D(new_pos, new_vel, new_acc)

        else:
            raise ValueError(f"Unknown integration method: {self.method}")

    def reset(self, obj_id: int = None):
        """
        Reset stored state (useful for Verlet method).

        Args:
            obj_id: Specific object ID to reset, or None to reset all

        Example:
            >>> integrator.reset()  # Reset all objects
            >>> integrator.reset(obj_id=5)  # Reset only object 5
        """
        if obj_id is None:
            self.old_positions.clear()
        elif obj_id in self.old_positions:
            del self.old_positions[obj_id]


class PhysicsIntegrator3D:
    """
    High-level 3D physics integrator with state management.

    Wraps low-level integration methods with convenient state-based API.
    Automatically handles position history for Verlet integration and
    provides a consistent interface across different integration methods.

    Attributes:
        method: Name of the integration method being used
        old_positions: Dictionary storing previous positions for Verlet method

    Example:
        >>> integrator = PhysicsIntegrator3D(method='semi_implicit_euler')
        >>> state = State3D(position=Vector3D(0, 0, 10), velocity=Vector3D(5, 0, 0))
        >>> gravity = Vector3D(0, 0, -9.8)
        >>> new_state = integrator.integrate(state, gravity, dt=0.01)
    """

    VALID_METHODS = ['euler', 'semi_implicit_euler', 'verlet', 'velocity_verlet', 'rk4']

    def __init__(self, method: str = 'semi_implicit_euler'):
        """
        Initialize the physics integrator.

        Args:
            method: Integration method to use. Options:
                - 'euler': Explicit Euler (simple but unstable)
                - 'semi_implicit_euler': Semi-implicit Euler (default, stable)
                - 'verlet': Verlet integration (energy conserving)
                - 'velocity_verlet': Velocity Verlet (accurate, needs force func)
                - 'rk4': 4th-order Runge-Kutta (most accurate)

        Raises:
            ValueError: If method is not recognized

        Example:
            >>> integrator = PhysicsIntegrator3D('rk4')
        """
        if method not in self.VALID_METHODS:
            raise ValueError(
                f"Unknown method '{method}'. "
                f"Valid methods are: {', '.join(self.VALID_METHODS)}"
            )
        self.method = method
        self.old_positions: Dict[int, Vector3D] = {}

    def integrate(self,
                  state: State3D,
                  acceleration: Vector3D,
                  dt: float,
                  obj_id: int = 0,
                  acceleration_func: Callable[[State3D], Vector3D] = None) -> State3D:
        """
        Integrate one time step forward.

        Args:
            state: Current state of the object
            acceleration: Current acceleration vector
            dt: Time step size
            obj_id: Unique identifier for this object (required for Verlet)
            acceleration_func: Function to compute acceleration from state
                             (required for velocity_verlet and rk4 methods)

        Returns:
            New state after time step dt

        Raises:
            ValueError: If required acceleration_func is not provided

        Example:
            >>> state = State3D(Vector3D(0, 0, 100), Vector3D(10, 5, 0))
            >>> acc = Vector3D(0, 0, -9.8)
            >>> new_state = integrator.integrate(state, acc, 0.01)
        """
        if self.method == 'euler':
            new_pos, new_vel = Integrator.euler_explicit(
                state.position, state.velocity, acceleration, dt
            )
            return State3D(new_pos, new_vel, acceleration)

        elif self.method == 'semi_implicit_euler':
            new_pos, new_vel = Integrator.euler_semi_implicit(
                state.position, state.velocity, acceleration, dt
            )
            return State3D(new_pos, new_vel, acceleration)

        elif self.method == 'verlet':
            if obj_id not in self.old_positions:
                # First step: bootstrap with semi-implicit Euler
                self.old_positions[obj_id] = state.position.copy()
                new_pos, new_vel = Integrator.euler_semi_implicit(
                    state.position, state.velocity, acceleration, dt
                )
            else:
                # Standard Verlet step
                new_pos = Integrator.verlet(
                    state.position, self.old_positions[obj_id], acceleration, dt
                )
                # Compute velocity from position difference
                new_vel = (new_pos - state.position) / dt
                self.old_positions[obj_id] = state.position.copy()

            return State3D(new_pos, new_vel, acceleration)

        elif self.method == 'velocity_verlet':
            if acceleration_func is None:
                raise ValueError("velocity_verlet method requires acceleration_func")

            # Adapter function to convert State-based func to (pos, vel) func
            def adapted_func(pos, vel):
                return acceleration_func(State3D(pos, vel))

            new_pos, new_vel = Integrator.velocity_verlet(
                state.position, state.velocity, acceleration, adapted_func, dt
            )
            new_acc = acceleration_func(State3D(new_pos, new_vel))
            return State3D(new_pos, new_vel, new_acc)

        elif self.method == 'rk4':
            if acceleration_func is None:
                raise ValueError("rk4 method requires acceleration_func")

            # Adapter function to convert State-based func to (pos, vel) func
            def adapted_func(pos, vel):
                return acceleration_func(State3D(pos, vel))

            new_pos, new_vel = Integrator.rk4(
                state.position, state.velocity, adapted_func, dt
            )
            new_acc = acceleration_func(State3D(new_pos, new_vel))
            return State3D(new_pos, new_vel, new_acc)

        else:
            raise ValueError(f"Unknown integration method: {self.method}")

    def reset(self, obj_id: int = None):
        """
        Reset stored state (useful for Verlet method).

        Args:
            obj_id: Specific object ID to reset, or None to reset all

        Example:
            >>> integrator.reset()  # Reset all objects
            >>> integrator.reset(obj_id=5)  # Reset only object 5
        """
        if obj_id is None:
            self.old_positions.clear()
        elif obj_id in self.old_positions:
            del self.old_positions[obj_id]


# ===== Comparison Utilities =====

def compare_integrators_2d(
    initial_state: State2D,
    acceleration_func: Callable[[State2D], Vector2D],
    duration: float,
    dt: float,
    methods: List[str] = None
) -> Dict[str, List[State2D]]:
    """
    Compare different integration methods for 2D motion.

    Simulates the same physical system using multiple integration methods
    and returns trajectories for comparison. Useful for analyzing accuracy
    and stability of different methods.

    Args:
        initial_state: Starting state of the system
        acceleration_func: Function that computes acceleration from state
                          Should have signature: f(state) -> Vector2D
        duration: Total simulation time
        dt: Time step size
        methods: List of method names to compare. If None, compares
                ['euler', 'semi_implicit_euler', 'verlet']

    Returns:
        Dictionary mapping method name to list of states (trajectory)

    Example:
        >>> def gravity(state):
        ...     return Vector2D(0, -9.8)
        >>> initial = State2D(Vector2D(0, 100), Vector2D(10, 0))
        >>> results = compare_integrators_2d(initial, gravity, 2.0, 0.01)
        >>> for method, trajectory in results.items():
        ...     print(f"{method}: final position = {trajectory[-1].position}")
    """
    if methods is None:
        methods = ['euler', 'semi_implicit_euler', 'verlet']

    results = {}

    for method in methods:
        integrator = PhysicsIntegrator2D(method)
        state = initial_state.copy()
        trajectory = [state.copy()]

        time = 0.0
        while time < duration:
            acceleration = acceleration_func(state)
            state = integrator.integrate(state, acceleration, dt)
            trajectory.append(state.copy())
            time += dt

        results[method] = trajectory

    return results


def compare_integrators_3d(
    initial_state: State3D,
    acceleration_func: Callable[[State3D], Vector3D],
    duration: float,
    dt: float,
    methods: List[str] = None
) -> Dict[str, List[State3D]]:
    """
    Compare different integration methods for 3D motion.

    Simulates the same physical system using multiple integration methods
    and returns trajectories for comparison. Useful for analyzing accuracy
    and stability of different methods.

    Args:
        initial_state: Starting state of the system
        acceleration_func: Function that computes acceleration from state
                          Should have signature: f(state) -> Vector3D
        duration: Total simulation time
        dt: Time step size
        methods: List of method names to compare. If None, compares
                ['euler', 'semi_implicit_euler', 'verlet']

    Returns:
        Dictionary mapping method name to list of states (trajectory)

    Example:
        >>> def gravity(state):
        ...     return Vector3D(0, 0, -9.8)
        >>> initial = State3D(Vector3D(0, 0, 100), Vector3D(10, 5, 0))
        >>> results = compare_integrators_3d(initial, gravity, 2.0, 0.01)
        >>> for method, trajectory in results.items():
        ...     print(f"{method}: final position = {trajectory[-1].position}")
    """
    if methods is None:
        methods = ['euler', 'semi_implicit_euler', 'verlet']

    results = {}

    for method in methods:
        integrator = PhysicsIntegrator3D(method)
        state = initial_state.copy()
        trajectory = [state.copy()]

        time = 0.0
        while time < duration:
            acceleration = acceleration_func(state)
            state = integrator.integrate(state, acceleration, dt)
            trajectory.append(state.copy())
            time += dt

        results[method] = trajectory

    return results


def simulate_2d(
    initial_state: State2D,
    acceleration_func: Callable[[State2D], Vector2D],
    duration: float,
    dt: float,
    method: str = 'semi_implicit_euler'
) -> List[State2D]:
    """
    Run a simple 2D physics simulation.

    Convenience function for quick simulations without manually managing
    the integrator.

    Args:
        initial_state: Starting state
        acceleration_func: Function computing acceleration from state
        duration: Simulation duration
        dt: Time step
        method: Integration method to use

    Returns:
        List of states representing the trajectory

    Example:
        >>> def drag_gravity(state):
        ...     drag = state.velocity * -0.1
        ...     return Vector2D(drag.x, drag.y - 9.8)
        >>> initial = State2D(Vector2D(0, 100), Vector2D(20, 0))
        >>> trajectory = simulate_2d(initial, drag_gravity, 5.0, 0.01)
    """
    integrator = PhysicsIntegrator2D(method)
    state = initial_state.copy()
    trajectory = [state.copy()]

    time = 0.0
    while time < duration:
        acceleration = acceleration_func(state)
        state = integrator.integrate(state, acceleration, dt)
        trajectory.append(state.copy())
        time += dt

    return trajectory


def simulate_3d(
    initial_state: State3D,
    acceleration_func: Callable[[State3D], Vector3D],
    duration: float,
    dt: float,
    method: str = 'semi_implicit_euler'
) -> List[State3D]:
    """
    Run a simple 3D physics simulation.

    Convenience function for quick simulations without manually managing
    the integrator.

    Args:
        initial_state: Starting state
        acceleration_func: Function computing acceleration from state
        duration: Simulation duration
        dt: Time step
        method: Integration method to use

    Returns:
        List of states representing the trajectory

    Example:
        >>> def gravity(state):
        ...     return Vector3D(0, 0, -9.8)
        >>> initial = State3D(Vector3D(0, 0, 100), Vector3D(10, 5, 0))
        >>> trajectory = simulate_3d(initial, gravity, 5.0, 0.01)
    """
    integrator = PhysicsIntegrator3D(method)
    state = initial_state.copy()
    trajectory = [state.copy()]

    time = 0.0
    while time < duration:
        acceleration = acceleration_func(state)
        state = integrator.integrate(state, acceleration, dt)
        trajectory.append(state.copy())
        time += dt

    return trajectory
