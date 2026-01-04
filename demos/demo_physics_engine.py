"""
Physics Engine Interactive Demo
===============================

An interactive pygame demonstration of the physics engine capabilities.
Features multiple demo modes showcasing different physics simulations.

Controls:
    1-5: Switch between demo modes
    SPACE: Toggle pause
    R: Reset current demo
    LEFT CLICK: Interact (spawn particles, create explosions, etc.)
    RIGHT CLICK: Secondary action (remove, attract, etc.)
    ESC: Quit

Demo Modes:
    1: Bouncing Balls - Particles with gravity and wall collisions
    2: Spring Network - Connected particles with spring forces
    3: Attractor Field - Particles attracted to mouse position
    4: Explosion Demo - Click to create explosions
    5: Orbital Mechanics - Planets orbiting a sun
"""

import math
import random
import sys

try:
    import pygame
except ImportError:
    print("Pygame is required for this demo. Install with: pip install pygame")
    sys.exit(1)

import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from core.vectors.vector_2d import Vector2D
from core.particle.particle import Particle2D
from core.forces.forces import (
    Gravity2D, Drag2D, ForceRegistry2D
)
from core.world.world import PhysicsWorld2D



# ===== Constants =====
SCREEN_WIDTH = 1200
SCREEN_HEIGHT = 800
FPS = 60

# Colors (Modern palette)
COLORS = {
    'background': (15, 15, 25),
    'background_alt': (20, 22, 35),
    'text': (220, 220, 230),
    'text_dim': (120, 125, 140),
    'accent': (100, 200, 255),
    'accent_alt': (255, 100, 150),
    'success': (100, 255, 180),
    'warning': (255, 200, 100),
    'particle_default': (100, 180, 255),
    'particle_fast': (255, 100, 100),
    'particle_slow': (100, 255, 180),
    'spring': (80, 200, 180),
    'attractor': (255, 200, 100),
    'explosion': (255, 150, 50),
    'orbit_sun': (255, 200, 50),
    'orbit_planet': (100, 150, 255),
    'grid': (30, 35, 50),
}


def lerp_color(c1, c2, t):
    """Linearly interpolate between two colors."""
    t = max(0, min(1, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def speed_to_color(speed, max_speed=500):
    """Map particle speed to color gradient."""
    if math.isnan(speed):
        return COLORS['particle_default']
    t = min(speed / max_speed, 1.0)
    if t < 0.5:
        return lerp_color(COLORS['particle_slow'], COLORS['particle_default'], t * 2)
    else:
        return lerp_color(COLORS['particle_default'], COLORS['particle_fast'], (t - 0.5) * 2)


def draw_glow_circle(surface, color, center, radius, intensity=0.5):
    """Draw a circle with a glowing effect."""
    # Validate inputs
    if any(math.isnan(c) for c in center) or math.isnan(radius):
        return
    
    for i in range(3, 0, -1):
        alpha = int(255 * intensity / i)
        r = int(radius + i * 3)
        glow_surface = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
        glow_color = (*color, alpha)
        pygame.draw.circle(glow_surface, glow_color, (r, r), r)
        surface.blit(glow_surface, (int(center[0]) - r, int(center[1]) - r))
    pygame.draw.circle(surface, color, (int(center[0]), int(center[1])), int(radius))


def draw_grid(surface, spacing=50):
    """Draw a subtle background grid."""
    for x in range(0, SCREEN_WIDTH, spacing):
        pygame.draw.line(surface, COLORS['grid'], (x, 0), (x, SCREEN_HEIGHT), 1)
    for y in range(0, SCREEN_HEIGHT, spacing):
        pygame.draw.line(surface, COLORS['grid'], (0, y), (SCREEN_WIDTH, y), 1)


def is_valid_position(pos):
    """Check if a position is valid (not NaN)."""
    return not (math.isnan(pos.x) or math.isnan(pos.y))


# ===== Demo Base Class =====

class Demo:
    """Base class for physics demos."""
    
    def __init__(self, name, description):
        self.name = name
        self.description = description
        self.world = PhysicsWorld2D()
        self.world.set_bounds(Vector2D(0, 0), Vector2D(SCREEN_WIDTH, SCREEN_HEIGHT))
        self.paused = False
    
    def reset(self):
        """Reset the demo to initial state."""
        self.world.clear()
        self.setup()
    
    def setup(self):
        """Initialize demo objects. Override in subclass."""
        pass
    
    def update(self, dt):
        """Update physics. Override for custom behavior."""
        if not self.paused:
            self.world.update(dt)
    
    def handle_event(self, event):
        """Handle pygame events. Override for custom interaction."""
        pass
    
    def draw(self, surface):
        """Draw demo objects. Override in subclass."""
        pass
    
    def get_stats(self):
        """Return statistics for display."""
        energy = self.world.get_total_energy()
        if math.isnan(energy):
            energy = 0
        return {
            'Particles': self.world.particle_count(),
            'Energy': f"{energy:.1f} J",
            'Time': f"{self.world.time:.1f} s",
        }


# ===== Demo 1: Bouncing Balls =====

class BouncingBallsDemo(Demo):
    """Bouncing balls with gravity and collisions."""
    
    def __init__(self):
        super().__init__(
            "Bouncing Balls",
            "Click to spawn balls. Watch them bounce with gravity!"
        )
        self.gravity = Gravity2D(Vector2D(0, 500))
        self.drag = Drag2D(k1=0.1, k2=0.001)
        self.setup()
    
    def setup(self):
        # Spawn initial balls
        for _ in range(15):
            self.spawn_ball()
    
    def spawn_ball(self, pos=None):
        """Spawn a new ball at position or random location."""
        if pos is None:
            pos = Vector2D(
                random.randint(100, SCREEN_WIDTH - 100),
                random.randint(100, 400)
            )
        
        velocity = Vector2D(
            random.uniform(-200, 200),
            random.uniform(-100, 100)
        )
        mass = random.uniform(0.5, 3.0)
        
        particle = Particle2D(position=pos, velocity=velocity, mass=mass)
        particle.radius = int(5 + mass * 5)
        
        self.world.add_particle(particle)
        self.world.register_force(particle, self.gravity)
        self.world.register_force(particle, self.drag)
    
    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                pos = Vector2D(event.pos[0], event.pos[1])
                self.spawn_ball(pos)
            elif event.button == 3:
                if self.world.particle_count() > 0:
                    mouse_pos = Vector2D(event.pos[0], event.pos[1])
                    particles = [p for p in self.world.get_particles() if is_valid_position(p.position)]
                    if particles:
                        nearest = min(
                            particles,
                            key=lambda p: (p.position - mouse_pos).length_squared()
                        )
                        self.world.remove_particle(nearest)
    
    def draw(self, surface):
        for particle in self.world.get_particles():
            if not is_valid_position(particle.position):
                continue
            pos = (int(particle.position.x), int(particle.position.y))
            speed = particle.speed()
            color = speed_to_color(speed)
            radius = getattr(particle, 'radius', 10)
            draw_glow_circle(surface, color, pos, radius, intensity=0.3)


# ===== Demo 2: Spring Network =====

class SpringNetworkDemo(Demo):
    """Particles connected with spring forces - simplified version."""
    
    def __init__(self):
        super().__init__(
            "Spring Network",
            "Interactive cloth-like spring network. Drag points with mouse."
        )
        self.gravity = Gravity2D(Vector2D(0, 200))
        self.springs = []  # (p1, p2, rest_length, spring_constant)
        self.dragged_particle = None
        self.grid = []
        self.setup()
    
    def setup(self):
        self.springs.clear()
        self.grid.clear()
        
        # Create a grid of particles
        rows, cols = 8, 12
        spacing = 60
        start_x = (SCREEN_WIDTH - (cols - 1) * spacing) // 2
        start_y = 100
        
        for row in range(rows):
            grid_row = []
            for col in range(cols):
                pos = Vector2D(start_x + col * spacing, start_y + row * spacing)
                
                # Top row is pinned (static)
                if row == 0:
                    particle = Particle2D(position=pos, mass=0)  # Static
                else:
                    particle = Particle2D(position=pos, mass=1.0)
                    particle.damping = 0.95  # Extra damping for stability
                    self.world.register_force(particle, self.gravity)
                
                particle.radius = 6
                self.world.add_particle(particle)
                grid_row.append(particle)
            self.grid.append(grid_row)
        
        # Create springs between adjacent particles
        spring_k = 500
        
        for row in range(rows):
            for col in range(cols):
                # Horizontal spring
                if col < cols - 1:
                    self.springs.append((
                        self.grid[row][col], 
                        self.grid[row][col + 1], 
                        spacing,
                        spring_k
                    ))
                
                # Vertical spring
                if row < rows - 1:
                    self.springs.append((
                        self.grid[row][col], 
                        self.grid[row + 1][col], 
                        spacing,
                        spring_k
                    ))
    
    def update(self, dt):
        if self.paused:
            return
        
        # Apply spring forces manually each frame
        for p1, p2, rest_length, k in self.springs:
            if not is_valid_position(p1.position) or not is_valid_position(p2.position):
                continue
            
            # Calculate displacement
            delta = p2.position - p1.position
            distance = delta.length()
            
            if distance < 0.001:  # Avoid division by zero
                continue
            
            # Calculate spring force: F = k * (distance - rest_length)
            extension = distance - rest_length
            force_magnitude = k * extension
            
            # Clamp force to prevent instability
            max_force = 5000
            force_magnitude = max(-max_force, min(max_force, force_magnitude))
            
            # Direction from p1 to p2
            direction = delta / distance
            force = direction * force_magnitude
            
            # Apply to both particles (Newton's third law)
            if not p1.is_static():
                p1.add_force(force)
            if not p2.is_static():
                p2.add_force(force * -1)
        
        # Add extra damping to prevent oscillation
        for row in self.grid:
            for p in row:
                if not p.is_static() and is_valid_position(p.velocity):
                    # Apply velocity damping
                    damping_force = p.velocity * -5.0
                    p.add_force(damping_force)
        
        self.world.update(dt)
        
        # Reset any NaN particles
        for row in self.grid:
            for p in row:
                if not is_valid_position(p.position):
                    # Reset to grid position
                    idx = self.grid.index(row)
                    col = row.index(p)
                    spacing = 60
                    start_x = (SCREEN_WIDTH - 11 * spacing) // 2
                    start_y = 100
                    p.position = Vector2D(start_x + col * spacing, start_y + idx * spacing)
                    p.velocity = Vector2D.zero()
    
    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                mouse_pos = Vector2D(event.pos[0], event.pos[1])
                # Find nearest non-static particle
                dynamic_particles = [
                    p for row in self.grid for p in row 
                    if not p.is_static() and is_valid_position(p.position)
                ]
                if dynamic_particles:
                    nearest = min(
                        dynamic_particles,
                        key=lambda p: (p.position - mouse_pos).length_squared()
                    )
                    if (nearest.position - mouse_pos).length() < 50:
                        self.dragged_particle = nearest
        
        elif event.type == pygame.MOUSEBUTTONUP:
            self.dragged_particle = None
        
        elif event.type == pygame.MOUSEMOTION:
            if self.dragged_particle:
                self.dragged_particle.position = Vector2D(event.pos[0], event.pos[1])
                self.dragged_particle.velocity = Vector2D.zero()
    
    def draw(self, surface):
        # Draw springs
        for p1, p2, rest_length, _ in self.springs:
            if not is_valid_position(p1.position) or not is_valid_position(p2.position):
                continue
            
            pos1 = (int(p1.position.x), int(p1.position.y))
            pos2 = (int(p2.position.x), int(p2.position.y))
            
            # Color based on stretch
            current_length = (p1.position - p2.position).length()
            stretch = abs(current_length - rest_length) / rest_length
            color = lerp_color(COLORS['spring'], COLORS['warning'], min(stretch * 3, 1))
            
            pygame.draw.line(surface, color, pos1, pos2, 2)
        
        # Draw particles
        for row in self.grid:
            for particle in row:
                if not is_valid_position(particle.position):
                    continue
                pos = (int(particle.position.x), int(particle.position.y))
                color = COLORS['text_dim'] if particle.is_static() else COLORS['particle_default']
                pygame.draw.circle(surface, color, pos, particle.radius)


# ===== Demo 3: Attractor Field =====

class AttractorDemo(Demo):
    """Particles attracted to mouse position."""
    
    def __init__(self):
        super().__init__(
            "Attractor Field",
            "Particles orbit around mouse. Left click adds, right click repels."
        )
        self.drag = Drag2D(k1=0.5, k2=0.001)
        self.mouse_pos = Vector2D(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2)
        self.repel_mode = False
        self.attractor_strength = 50000
        self.setup()
    
    def setup(self):
        # Spawn particles in a ring
        center = Vector2D(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2)
        for i in range(80):
            angle = random.uniform(0, 2 * math.pi)
            distance = random.uniform(100, 350)
            
            pos = Vector2D(
                center.x + math.cos(angle) * distance,
                center.y + math.sin(angle) * distance
            )
            
            # Give orbital velocity
            tangent = Vector2D(-math.sin(angle), math.cos(angle))
            speed = random.uniform(100, 200)
            velocity = tangent * speed
            
            particle = Particle2D(position=pos, velocity=velocity, mass=1.0)
            particle.radius = random.randint(3, 7)
            
            self.world.add_particle(particle)
            self.world.register_force(particle, self.drag)
    
    def update(self, dt):
        if not self.paused:
            # Apply attractor force to all particles
            for particle in self.world.get_particles():
                if not is_valid_position(particle.position):
                    continue
                
                direction = self.mouse_pos - particle.position
                distance_sq = direction.length_squared()
                
                if distance_sq > 100:  # Avoid singularity
                    distance = math.sqrt(distance_sq)
                    strength = self.attractor_strength / distance_sq
                    
                    if self.repel_mode:
                        strength = -strength * 0.5
                    
                    force = direction.normalized() * strength * particle.mass
                    particle.add_force(force)
            
            self.world.update(dt)
    
    def handle_event(self, event):
        if event.type == pygame.MOUSEMOTION:
            self.mouse_pos = Vector2D(event.pos[0], event.pos[1])
        
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                pos = Vector2D(event.pos[0], event.pos[1])
                velocity = Vector2D(random.uniform(-100, 100), random.uniform(-100, 100))
                particle = Particle2D(position=pos, velocity=velocity, mass=1.0)
                particle.radius = random.randint(3, 7)
                self.world.add_particle(particle)
                self.world.register_force(particle, self.drag)
            
            elif event.button == 3:
                self.repel_mode = True
        
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 3:
                self.repel_mode = False
    
    def draw(self, surface):
        # Draw attractor indicator
        pos = (int(self.mouse_pos.x), int(self.mouse_pos.y))
        color = COLORS['accent_alt'] if self.repel_mode else COLORS['attractor']
        
        # Pulsing glow
        pulse = (math.sin(pygame.time.get_ticks() / 200) + 1) / 2
        radius = int(20 + pulse * 10)
        draw_glow_circle(surface, color, pos, radius, intensity=0.5)
        
        # Draw particles
        for particle in self.world.get_particles():
            if not is_valid_position(particle.position):
                continue
            ppos = (int(particle.position.x), int(particle.position.y))
            speed = particle.speed()
            color = speed_to_color(speed, max_speed=300)
            pygame.draw.circle(surface, color, ppos, particle.radius)


# ===== Demo 4: Explosion =====

class ExplosionDemo(Demo):
    """Click to create explosions that push particles."""
    
    def __init__(self):
        super().__init__(
            "Explosion Demo",
            "Click anywhere to create explosions! Watch the particles fly."
        )
        self.gravity = Gravity2D(Vector2D(0, 150))
        self.drag = Drag2D(k1=0.3, k2=0.002)
        self.explosions = []
        self.setup()
    
    def setup(self):
        self.explosions.clear()
        
        # Create a pile of particles
        for i in range(100):
            pos = Vector2D(
                random.randint(200, SCREEN_WIDTH - 200),
                random.randint(SCREEN_HEIGHT - 300, SCREEN_HEIGHT - 50)
            )
            particle = Particle2D(position=pos, mass=random.uniform(0.5, 2.0))
            particle.radius = int(4 + particle.mass * 3)
            
            self.world.add_particle(particle)
            self.world.register_force(particle, self.gravity)
            self.world.register_force(particle, self.drag)
    
    def update(self, dt):
        if not self.paused:
            # Update explosion animations
            new_explosions = []
            for center, radius, max_radius, age in self.explosions:
                new_radius = radius + dt * 400
                new_age = age + dt
                if new_radius < max_radius:
                    new_explosions.append((center, new_radius, max_radius, new_age))
            self.explosions = new_explosions
            
            self.world.update(dt)
    
    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                self.create_explosion(Vector2D(event.pos[0], event.pos[1]))
            elif event.button == 3:
                for _ in range(10):
                    pos = Vector2D(
                        event.pos[0] + random.randint(-50, 50),
                        event.pos[1] + random.randint(-50, 50)
                    )
                    particle = Particle2D(position=pos, mass=random.uniform(0.5, 2.0))
                    particle.radius = int(4 + particle.mass * 3)
                    self.world.add_particle(particle)
                    self.world.register_force(particle, self.gravity)
                    self.world.register_force(particle, self.drag)
    
    def create_explosion(self, center):
        """Create an explosion at the given position."""
        strength = 15000
        radius = 250
        
        for particle in self.world.get_particles():
            if not is_valid_position(particle.position):
                continue
            
            direction = particle.position - center
            distance = direction.length()
            
            if distance < radius and distance > 1:
                falloff = 1.0 - (distance / radius)
                force_magnitude = strength * falloff
                force = direction.normalized() * force_magnitude
                particle.apply_impulse(force * 0.01)
        
        self.explosions.append((center, 10.0, radius, 0.0))
    
    def draw(self, surface):
        # Draw explosion effects
        for center, radius, max_radius, age in self.explosions:
            alpha = int(255 * (1 - radius / max_radius))
            color = (*COLORS['explosion'], alpha)
            
            exp_surface = pygame.Surface((int(radius * 2), int(radius * 2)), pygame.SRCALPHA)
            pygame.draw.circle(exp_surface, color, (int(radius), int(radius)), int(radius), 3)
            surface.blit(exp_surface, (int(center.x - radius), int(center.y - radius)))
        
        # Draw particles
        for particle in self.world.get_particles():
            if not is_valid_position(particle.position):
                continue
            pos = (int(particle.position.x), int(particle.position.y))
            speed = particle.speed()
            color = speed_to_color(speed, max_speed=400)
            pygame.draw.circle(surface, color, pos, particle.radius)


# ===== Demo 5: Orbital Mechanics =====

class OrbitalDemo(Demo):
    """Planets orbiting a central sun."""
    
    def __init__(self):
        super().__init__(
            "Orbital Mechanics",
            "Watch planets orbit the sun. Click to add new planets!"
        )
        self.sun_pos = Vector2D(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2)
        self.sun_mass = 100000
        self.G = 50
        self.trails = {}
        self.max_trail_length = 100
        self.setup()
    
    def setup(self):
        self.trails.clear()
        
        # Create planets at different orbits
        orbits = [
            (150, (255, 150, 100)),
            (220, (200, 200, 150)),
            (300, (100, 150, 255)),
            (400, (255, 100, 100)),
            (520, (255, 200, 150)),
        ]
        
        for orbit_radius, color in orbits:
            angle = random.uniform(0, 2 * math.pi)
            pos = Vector2D(
                self.sun_pos.x + math.cos(angle) * orbit_radius,
                self.sun_pos.y + math.sin(angle) * orbit_radius
            )
            
            orbital_speed = math.sqrt(self.G * self.sun_mass / orbit_radius)
            tangent = Vector2D(-math.sin(angle), math.cos(angle))
            velocity = tangent * orbital_speed
            
            mass = 1.0 if orbit_radius < 450 else 3.0
            particle = Particle2D(position=pos, velocity=velocity, mass=mass)
            particle.radius = 5 if orbit_radius < 450 else 10
            particle.color = color
            
            self.world.add_particle(particle)
            self.trails[id(particle)] = []
    
    def update(self, dt):
        if not self.paused:
            for particle in self.world.get_particles():
                if not is_valid_position(particle.position):
                    continue
                
                direction = self.sun_pos - particle.position
                distance_sq = direction.length_squared()
                
                if distance_sq > 400:
                    force_magnitude = self.G * self.sun_mass * particle.mass / distance_sq
                    force = direction.normalized() * force_magnitude
                    particle.add_force(force)
                
                # Update trail
                trail = self.trails.get(id(particle), [])
                trail.append((int(particle.position.x), int(particle.position.y)))
                if len(trail) > self.max_trail_length:
                    trail.pop(0)
                self.trails[id(particle)] = trail
            
            self.world.update(dt)
    
    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                pos = Vector2D(event.pos[0], event.pos[1])
                direction = self.sun_pos - pos
                distance = direction.length()
                
                if distance > 50:
                    orbital_speed = math.sqrt(self.G * self.sun_mass / distance)
                    radial = direction.normalized()
                    tangent = Vector2D(-radial.y, radial.x)
                    velocity = tangent * orbital_speed
                    
                    particle = Particle2D(position=pos, velocity=velocity, mass=1.0)
                    particle.radius = random.randint(4, 8)
                    particle.color = (
                        random.randint(100, 255),
                        random.randint(100, 255),
                        random.randint(100, 255)
                    )
                    
                    self.world.add_particle(particle)
                    self.trails[id(particle)] = []
    
    def draw(self, surface):
        # Draw orbit trails
        for particle in self.world.get_particles():
            trail = self.trails.get(id(particle), [])
            if len(trail) > 2:
                color = getattr(particle, 'color', COLORS['orbit_planet'])
                for i in range(1, len(trail)):
                    alpha = int(100 * i / len(trail))
                    pygame.draw.line(surface, color, trail[i-1], trail[i], 1)
        
        # Draw sun
        sun_pos = (int(self.sun_pos.x), int(self.sun_pos.y))
        draw_glow_circle(surface, COLORS['orbit_sun'], sun_pos, 30, intensity=0.7)
        
        # Draw planets
        for particle in self.world.get_particles():
            if not is_valid_position(particle.position):
                continue
            pos = (int(particle.position.x), int(particle.position.y))
            color = getattr(particle, 'color', COLORS['orbit_planet'])
            pygame.draw.circle(surface, color, pos, particle.radius)


# ===== Main Application =====

class PhysicsEngineDemo:
    """Main application managing demos and UI."""
    
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Physics Engine Demo - Press 1-5 to switch demos")
        
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('Consolas', 16)
        self.title_font = pygame.font.SysFont('Consolas', 24, bold=True)
        
        self.demos = [
            BouncingBallsDemo(),
            SpringNetworkDemo(),
            AttractorDemo(),
            ExplosionDemo(),
            OrbitalDemo(),
        ]
        self.current_demo_index = 0
        
        self.running = True
        self.show_help = True
    
    @property
    def current_demo(self):
        return self.demos[self.current_demo_index]
    
    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                
                elif event.key == pygame.K_SPACE:
                    self.current_demo.paused = not self.current_demo.paused
                
                elif event.key == pygame.K_r:
                    self.current_demo.reset()
                
                elif event.key == pygame.K_h:
                    self.show_help = not self.show_help
                
                elif event.key in [pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5]:
                    new_index = event.key - pygame.K_1
                    if new_index != self.current_demo_index:
                        self.current_demo_index = new_index
                        self.current_demo.reset()
            
            self.current_demo.handle_event(event)
    
    def update(self):
        dt = self.clock.get_time() / 1000.0
        dt = min(dt, 0.05)
        self.current_demo.update(dt)
    
    def draw(self):
        self.screen.fill(COLORS['background'])
        draw_grid(self.screen, 50)
        
        self.current_demo.draw(self.screen)
        self.draw_ui()
        
        pygame.display.flip()
    
    def draw_ui(self):
        """Draw user interface overlay."""
        pygame.draw.rect(self.screen, COLORS['background_alt'], (0, 0, SCREEN_WIDTH, 50))
        
        tab_width = 180
        for i, demo in enumerate(self.demos):
            x = 10 + i * (tab_width + 10)
            color = COLORS['accent'] if i == self.current_demo_index else COLORS['text_dim']
            
            if i == self.current_demo_index:
                pygame.draw.rect(self.screen, (40, 45, 60), (x, 5, tab_width, 40), border_radius=5)
            
            text = self.font.render(f"{i+1}. {demo.name}", True, color)
            self.screen.blit(text, (x + 10, 15))
        
        desc_text = self.font.render(self.current_demo.description, True, COLORS['text_dim'])
        self.screen.blit(desc_text, (10, 55))
        
        stats = self.current_demo.get_stats()
        y = 85
        for key, value in stats.items():
            text = self.font.render(f"{key}: {value}", True, COLORS['text'])
            self.screen.blit(text, (10, y))
            y += 20
        
        fps_text = self.font.render(f"FPS: {int(self.clock.get_fps())}", True, COLORS['success'])
        self.screen.blit(fps_text, (SCREEN_WIDTH - 80, 10))
        
        if self.current_demo.paused:
            pause_text = self.title_font.render("PAUSED", True, COLORS['warning'])
            rect = pause_text.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2))
            pygame.draw.rect(self.screen, COLORS['background'], rect.inflate(20, 10))
            self.screen.blit(pause_text, rect)
        
        if self.show_help:
            help_lines = [
                "Controls:",
                "  1-5: Switch demos",
                "  SPACE: Pause/Resume",
                "  R: Reset demo",
                "  H: Toggle help",
                "  ESC: Quit",
                "",
                "Mouse:",
                "  Left: Primary action",
                "  Right: Secondary action",
            ]
            
            help_x = SCREEN_WIDTH - 200
            help_y = 60
            pygame.draw.rect(
                self.screen, 
                COLORS['background_alt'], 
                (help_x - 10, help_y - 5, 200, len(help_lines) * 18 + 10),
                border_radius=5
            )
            
            for i, line in enumerate(help_lines):
                color = COLORS['accent'] if ':' in line and not line.startswith(' ') else COLORS['text_dim']
                text = self.font.render(line, True, color)
                self.screen.blit(text, (help_x, help_y + i * 18))
    
    def run(self):
        """Main game loop."""
        while self.running:
            self.handle_events()
            self.update()
            self.draw()
            self.clock.tick(FPS)
        
        pygame.quit()


def main():
    """Entry point for the demo application."""
    print("=" * 60)
    print("   Physics Engine Interactive Demo")
    print("=" * 60)
    print()
    print("Controls:")
    print("  1-5      Switch between demo modes")
    print("  SPACE    Toggle pause")
    print("  R        Reset current demo")
    print("  H        Toggle help overlay")
    print("  ESC      Quit")
    print()
    print("Mouse Actions:")
    print("  Left     Primary action (spawn, drag, click)")
    print("  Right    Secondary action (remove, repel, etc.)")
    print()
    print("Starting demo...")
    print()
    
    app = PhysicsEngineDemo()
    app.run()


if __name__ == "__main__":
    main()
