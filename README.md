# Physics Engine

A comprehensive 2D/3D physics engine with particles, forces, and numerical integration.

## Features

- **Particles**: 2D and 3D point-mass particles with mass, velocity, and force accumulation
- **Forces**: Gravity, drag, springs, anchors, buoyancy, attractors, explosions
- **Physics Worlds**: Complete simulation environments with boundaries and force registration
- **Quaternions**: Full quaternion math for 3D rotations with SLERP interpolation
- **Integrators**: Euler, Semi-implicit Euler, Verlet, Velocity Verlet, RK4

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from core.vectors import Vector2D
from core.particle import Particle2D
from core.forces import Gravity2D
from core.world import PhysicsWorld2D

# Create world
world = PhysicsWorld2D()
world.set_bounds(Vector2D(0, 0), Vector2D(800, 600))

# Add particle
ball = world.add_particle(Particle2D(
    position=Vector2D(400, 100),
    mass=1.0
))

# Add gravity
world.register_force(ball, Gravity2D())

# Simulate
for _ in range(100):
    world.update(1/60)
    print(ball.position)
```

## Interactive Demo

Run the interactive physics visualization:

```bash
python main.py
```

**Controls:**
- 1-5: Switch demo modes
- SPACE: Pause/Resume
- R: Reset
- Mouse: Interact

## Sample Games

The `games/` folder contains complete games built with this engine:

### Angry Birds Clone
```bash
python games/angry_birds.py
```
Projectile physics with destructible structures. Drag to aim and launch!

### Breakout Clone
```bash
python games/breakout.py
```
Classic paddle-and-ball brick breaker with reflection physics.

### Asteroids Clone
```bash
python games/asteroids.py
```
Space shooter with momentum-based movement and screen wrapping.

### Particle Sandbox
```bash
python games/particle_sandbox.py
```
Creative playground with fire, water, sand, steam particles and attractors.

## Running Tests

```bash
python -m pytest tests/ -v
```

## Project Structure

```
physics_engine/
├── core/
│   ├── forces/        # Force generators (gravity, drag, springs, etc.)
│   ├── particle/      # Particle classes and systems
│   ├── world/         # Physics world management
│   ├── quaternion/    # Quaternion math for 3D rotation
│   ├── vectors/       # 2D and 3D vector classes
│   └── intregators/   # Numerical integration methods
├── games/
│   ├── angry_birds.py
│   ├── breakout.py
│   ├── asteroids.py
│   └── particle_sandbox.py
├── tests/             # Unit tests
├── main.py            # Interactive demo
└── README.md
```

## License

MIT License
