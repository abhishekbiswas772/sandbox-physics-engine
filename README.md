# Physics Engine With Games

A comprehensive, modular physics engine written in Python, featuring 2D and 3D simulation capabilities, robust numerical integrators, and a suite of interactive games.

## 🚀 Features

### Core Physics
- **Hybrid 2D/3D Support**: Dedicated classes for both 2D (`Vector2D`, `Particle2D`) and 3D (`Vector3D`, `Particle3D`) math.
- **Robust Integrators**: Includes multiple integration schemes for different use cases:
  - `Semi-Implicit Euler`: Stable and fast (Default)
  - `Verlet`: Energy conserving, great for constraints
  - `RK4`: High precision
- **Force Generation System**: Modular force system including:
  - Gravity (Constant & Planetary)
  - Drag (Linear & Quadratic)
  - Springs (Hooke's Law) & Anchors
  - Buoyancy
  - Explosions
- **Quaternion Math**: Full 3D rotation support using quaternions to avoid gimbal lock, with SLERP/NLERP interpolation.

### Simulation World
- **PhysicsWorld**: Manages all particles and forces.
- **Collision Handling**: Basic boundary collision with restitution (bounciness).
- **Force Registry**: dynamic management of force-particle connections.

---

## 📚 Documentation

For a deep dive into the math and physics theory used in this engine, please read **[physics.md](physics.md)**.
It covers:
- Newtonian Mechanics ($F=ma$)
- Vector Mathematics
- Derivations of Integration Methods
- Quaternion Rotation Math

---

## 🛠️ Installation

1. **Clone the repository**
2. **Install dependencies** (requires Python 3.8+):
   ```bash
   pip install -r requirements.txt
   ```
   *Dependencies: `numpy`, `pygame`, `pytest`*

---

## 🎮 Interactive Games & Demos

The engine includes a suite of sample games to demonstrate its capabilities.

### 1. Main Physics Demo
A dashboard showcasing 5 different physics modes.
```bash
python main.py
```
- **Modes**: Bouncing Balls, Spring Network, Attractor Field, Explosion, Orbital Mechanics.
- **Controls**: `1-5` to switch modes, `Space` to pause, `Mouse` to interact.

### 2. Angry Birds Clone
Projectile physics demo with destructible stacks.
```bash
python games/angry_birds.py
```

### 3. Breakout Clone
Classic arcade game demonstrating reflection vectors and collision detection.
```bash
python games/breakout.py
```

### 4. Asteroids Clone
Space shooter demonstrating momentum, inertia, and screen wrapping topology.
```bash
python games/asteroids.py
```

### 5. Particle Sandbox
Creative playground with thousands of particles and force fields.
```bash
python games/particle_sandbox.py
```

---

## 📂 Project Structure

```
physics_engine/
├── core/                   # Core physics logic
│   ├── forces/             # Force generators (Gravity, Drag, Spring...)
│   ├── particle/           # Particle entities (2D/3D)
│   ├── world/              # Simulation container and loop
│   ├── vectors/            # Math library (Vector2D, Vector3D)
│   ├── quaternion/         # 3D Rotation math
│   └── integrators/        # Numerical solvers (Euler, Verlet, RK4)
├── games/                  # Sample games using the engine
│   ├── angry_birds.py
│   ├── asteroids.py
│   ├── breakout.py
│   └── particle_sandbox.py
├── tests/                  # Unit test suite (429 tests)
├── main.py                 # Main interactive demo
├── physics.md              # Detailed physics documentation
└── requirements.txt        # Dependencies
```

---

## 🧪 Testing

The project maintains 100% test pass rate with 400+ unit tests covering all mathematical operations and physics behaviors.

To run the test suite:
```bash
python -m pytest tests/ -v
```

---

## 📝 Usage Example

Here is a simple example of how to create a simulation programmatically:

```python
from core.vectors.vector_2d import Vector2D
from core.particle.particle import Particle2D
from core.forces.forces import Gravity2D
from core.world.world import PhysicsWorld2D

# 1. Initialize World
world = PhysicsWorld2D()
world.set_bounds(Vector2D(0, 0), Vector2D(800, 600))

# 2. Create a Particle
ball = Particle2D(
    position=Vector2D(400, 100),
    velocity=Vector2D(10, 0),
    mass=2.0
)
world.add_particle(ball)

# 3. Apply Forces
gravity = Gravity2D(Vector2D(0, 9.8)) # 9.8 m/s^2 down
world.register_force(ball, gravity)

# 4. Simulation Loop
dt = 1.0 / 60.0 # 60 FPS
for frame in range(60):
    world.update(dt)
    print(f"Frame {frame}: Pos={ball.position}, Vel={ball.velocity}")
```

## License

MIT License
