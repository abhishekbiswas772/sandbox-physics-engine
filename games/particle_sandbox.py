"""
Particle Sandbox - Interactive Physics Playground
==================================================

A creative sandbox where you can draw, create, and experiment
with physics particles and forces.

Controls:
    LEFT CLICK + DRAG: Draw particles
    RIGHT CLICK: Place attractor/repeller
    SCROLL: Change brush size
    1-5: Change particle type
    SPACE: Toggle gravity
    C: Clear all
    ESC: Quit
"""

import math
import random
import sys
import os

# Add parent directory to path to allow imports from core
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import pygame
except ImportError:
    print("Pygame required: pip install pygame")
    sys.exit(1)

from core.vectors.vector_2d import Vector2D
from core.particle.particle import Particle2D
from core.forces.forces import Gravity2D, Drag2D
from core.world.world import PhysicsWorld2D


# Constants
WIDTH, HEIGHT = 1400, 900
FPS = 60

# Particle types
PARTICLE_TYPES = {
    'fire': {'color': (255, 100, 50), 'mass': 0.3, 'lifetime': 3.0, 'gravity_mult': -0.5},
    'water': {'color': (50, 150, 255), 'mass': 1.0, 'lifetime': 10.0, 'gravity_mult': 1.0},
    'sand': {'color': (230, 200, 120), 'mass': 2.0, 'lifetime': 30.0, 'gravity_mult': 1.5},
    'steam': {'color': (200, 200, 220), 'mass': 0.1, 'lifetime': 2.0, 'gravity_mult': -0.3},
    'spark': {'color': (255, 255, 100), 'mass': 0.2, 'lifetime': 1.0, 'gravity_mult': 0.2},
}


class Attractor:
    """Point attractor or repeller."""
    
    def __init__(self, x, y, strength, repel=False):
        self.position = Vector2D(x, y)
        self.strength = strength
        self.repel = repel
        self.radius = 30
    
    def apply_force(self, particle):
        direction = self.position - particle.position
        dist_sq = direction.length_squared()
        
        if dist_sq < 100:
            return
        
        dist = math.sqrt(dist_sq)
        force_mag = self.strength / dist_sq
        
        if self.repel:
            force_mag = -force_mag
        
        force = direction.normalized() * force_mag * particle.mass * 5000
        particle.add_force(force)
    
    def draw(self, surface):
        pos = (int(self.position.x), int(self.position.y))
        color = (255, 100, 100) if self.repel else (100, 255, 100)
        
        # Pulsing effect
        pulse = (math.sin(pygame.time.get_ticks() / 200) + 1) / 2
        r = int(self.radius + pulse * 10)
        
        # Glow
        for i in range(3, 0, -1):
            alpha = 50 // i
            glow_surf = pygame.Surface((r*2 + i*10, r*2 + i*10), pygame.SRCALPHA)
            pygame.draw.circle(glow_surf, (*color, alpha), (r + i*5, r + i*5), r + i*5)
            surface.blit(glow_surf, (pos[0] - r - i*5, pos[1] - r - i*5))
        
        pygame.draw.circle(surface, color, pos, self.radius)
        pygame.draw.circle(surface, (255, 255, 255), pos, self.radius, 2)
        
        # Icon
        if self.repel:
            pygame.draw.line(surface, (255, 255, 255), (pos[0]-10, pos[1]), (pos[0]+10, pos[1]), 3)
        else:
            pygame.draw.line(surface, (255, 255, 255), (pos[0]-10, pos[1]), (pos[0]+10, pos[1]), 3)
            pygame.draw.line(surface, (255, 255, 255), (pos[0], pos[1]-10), (pos[0], pos[1]+10), 3)


class SandboxParticle:
    """Extended particle with visual properties."""
    
    def __init__(self, x, y, particle_type='water'):
        props = PARTICLE_TYPES[particle_type]
        
        self.particle = Particle2D(
            position=Vector2D(x, y),
            velocity=Vector2D(random.uniform(-30, 30), random.uniform(-50, -10)),
            mass=props['mass']
        )
        self.particle.damping = 0.98
        
        self.type = particle_type
        self.color = props['color']
        self.lifetime = props['lifetime']
        self.max_lifetime = props['lifetime']
        self.gravity_mult = props['gravity_mult']
        self.radius = random.randint(3, 6)
        self.dead = False
    
    def update(self, dt):
        self.lifetime -= dt
        if self.lifetime <= 0:
            self.dead = True
    
    def get_color(self):
        """Get color with fade based on lifetime."""
        fade = self.lifetime / self.max_lifetime
        return (
            int(self.color[0] * fade),
            int(self.color[1] * fade),
            int(self.color[2] * fade)
        )


class ParticleSandbox:
    """Main sandbox application."""
    
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Particle Sandbox - Physics Playground")
        
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('Consolas', 18)
        
        # Physics
        self.world = PhysicsWorld2D()
        self.world.set_bounds(Vector2D(0, 0), Vector2D(WIDTH, HEIGHT))
        self.base_gravity = Gravity2D(Vector2D(0, 300))
        self.drag = Drag2D(k1=0.2, k2=0.002)
        
        # Particles
        self.particles = []
        self.attractors = []
        
        # Drawing state
        self.drawing = False
        self.brush_size = 5
        self.current_type = 'water'
        self.type_index = 1
        self.gravity_enabled = True
        
        # Stats
        self.spawn_timer = 0
        self.spawn_rate = 0.02  # seconds between spawns while drawing
        
        self.running = True
    
    def spawn_particle(self, x, y):
        """Spawn a new particle at position."""
        # Add some spread based on brush size
        for _ in range(self.brush_size):
            px = x + random.randint(-self.brush_size * 3, self.brush_size * 3)
            py = y + random.randint(-self.brush_size * 3, self.brush_size * 3)
            
            sp = SandboxParticle(px, py, self.current_type)
            self.particles.append(sp)
            self.world.add_particle(sp.particle)
            self.world.register_force(sp.particle, self.drag)
    
    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                
                elif event.key == pygame.K_SPACE:
                    self.gravity_enabled = not self.gravity_enabled
                
                elif event.key == pygame.K_c:
                    self.particles.clear()
                    self.attractors.clear()
                    self.world.clear()
                
                elif event.key == pygame.K_1:
                    self.current_type = 'fire'
                    self.type_index = 1
                elif event.key == pygame.K_2:
                    self.current_type = 'water'
                    self.type_index = 2
                elif event.key == pygame.K_3:
                    self.current_type = 'sand'
                    self.type_index = 3
                elif event.key == pygame.K_4:
                    self.current_type = 'steam'
                    self.type_index = 4
                elif event.key == pygame.K_5:
                    self.current_type = 'spark'
                    self.type_index = 5
            
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    self.drawing = True
                    self.spawn_particle(event.pos[0], event.pos[1])
                
                elif event.button == 3:
                    # Create attractor/repeller
                    keys = pygame.key.get_pressed()
                    repel = keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]
                    self.attractors.append(Attractor(event.pos[0], event.pos[1], 1.0, repel))
            
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    self.drawing = False
            
            elif event.type == pygame.MOUSEWHEEL:
                self.brush_size = max(1, min(20, self.brush_size + event.y))
    
    def update(self):
        dt = self.clock.get_time() / 1000.0
        dt = min(dt, 0.033)
        
        # Spawn particles while drawing
        if self.drawing:
            self.spawn_timer += dt
            if self.spawn_timer >= self.spawn_rate:
                self.spawn_timer = 0
                mx, my = pygame.mouse.get_pos()
                self.spawn_particle(mx, my)
        
        # Apply gravity and attractors
        for sp in self.particles:
            if sp.dead:
                continue
            
            # Custom gravity per particle type
            if self.gravity_enabled:
                gravity_force = Vector2D(0, 300 * sp.gravity_mult)
                sp.particle.add_force(gravity_force * sp.particle.mass)
            
            # Apply attractor forces
            for attractor in self.attractors:
                attractor.apply_force(sp.particle)
            
            sp.update(dt)
        
        # Update physics
        self.world.update(dt)
        
        # Remove dead particles
        for sp in self.particles[:]:
            if sp.dead or not self._is_valid_pos(sp.particle.position):
                if sp.particle in self.world.get_particles():
                    self.world.remove_particle(sp.particle)
                self.particles.remove(sp)
    
    def _is_valid_pos(self, pos):
        return not (math.isnan(pos.x) or math.isnan(pos.y))
    
    def draw(self):
        # Dark background
        self.screen.fill((20, 20, 30))
        
        # Grid
        for x in range(0, WIDTH, 50):
            pygame.draw.line(self.screen, (30, 30, 40), (x, 0), (x, HEIGHT))
        for y in range(0, HEIGHT, 50):
            pygame.draw.line(self.screen, (30, 30, 40), (0, y), (WIDTH, y))
        
        # Draw attractors
        for attractor in self.attractors:
            attractor.draw(self.screen)
        
        # Draw particles with glow effect
        for sp in self.particles:
            if sp.dead or not self._is_valid_pos(sp.particle.position):
                continue
            
            pos = (int(sp.particle.position.x), int(sp.particle.position.y))
            color = sp.get_color()
            
            # Glow for fire and spark
            if sp.type in ['fire', 'spark']:
                glow_surf = pygame.Surface((sp.radius*4, sp.radius*4), pygame.SRCALPHA)
                pygame.draw.circle(glow_surf, (*color, 50), (sp.radius*2, sp.radius*2), sp.radius*2)
                self.screen.blit(glow_surf, (pos[0] - sp.radius*2, pos[1] - sp.radius*2))
            
            pygame.draw.circle(self.screen, color, pos, sp.radius)
        
        # UI Panel
        panel_rect = pygame.Rect(10, 10, 250, 200)
        pygame.draw.rect(self.screen, (40, 40, 50), panel_rect, border_radius=10)
        pygame.draw.rect(self.screen, (80, 80, 100), panel_rect, 2, border_radius=10)
        
        y = 20
        title = self.font.render("PARTICLE SANDBOX", True, (255, 255, 255))
        self.screen.blit(title, (20, y))
        y += 30
        
        # Particle count
        count_text = self.font.render(f"Particles: {len(self.particles)}", True, (200, 200, 200))
        self.screen.blit(count_text, (20, y))
        y += 25
        
        # Current type
        type_color = PARTICLE_TYPES[self.current_type]['color']
        pygame.draw.circle(self.screen, type_color, (35, y + 8), 10)
        type_text = self.font.render(f"{self.current_type.upper()} ({self.type_index})", True, (200, 200, 200))
        self.screen.blit(type_text, (55, y))
        y += 25
        
        # Brush size
        brush_text = self.font.render(f"Brush: {self.brush_size} (scroll)", True, (200, 200, 200))
        self.screen.blit(brush_text, (20, y))
        y += 25
        
        # Gravity
        grav_status = "ON" if self.gravity_enabled else "OFF"
        grav_color = (100, 255, 100) if self.gravity_enabled else (255, 100, 100)
        grav_text = self.font.render(f"Gravity: {grav_status} (SPACE)", True, grav_color)
        self.screen.blit(grav_text, (20, y))
        y += 25
        
        # Attractors
        attr_text = self.font.render(f"Attractors: {len(self.attractors)}", True, (200, 200, 200))
        self.screen.blit(attr_text, (20, y))
        y += 25
        
        # Help
        help_text = self.font.render("RClick: Attractor | C: Clear", True, (150, 150, 150))
        self.screen.blit(help_text, (20, y))
        
        # FPS
        fps_text = self.font.render(f"FPS: {int(self.clock.get_fps())}", True, (100, 255, 100))
        self.screen.blit(fps_text, (WIDTH - 100, 20))
        
        # Brush preview at cursor
        mx, my = pygame.mouse.get_pos()
        preview_color = PARTICLE_TYPES[self.current_type]['color']
        pygame.draw.circle(self.screen, preview_color, (mx, my), self.brush_size * 3, 1)
        
        pygame.display.flip()
    
    def run(self):
        while self.running:
            self.handle_events()
            self.update()
            self.draw()
            self.clock.tick(FPS)
        
        pygame.quit()


def main():
    print("=" * 50)
    print("   PARTICLE SANDBOX")
    print("   Physics Playground")
    print("=" * 50)
    print()
    print("Controls:")
    print("  LEFT CLICK + DRAG: Draw particles")
    print("  RIGHT CLICK: Place attractor")
    print("  SHIFT + RIGHT CLICK: Place repeller")
    print("  SCROLL: Change brush size")
    print("  1-5: Change particle type")
    print("       1=Fire, 2=Water, 3=Sand, 4=Steam, 5=Spark")
    print("  SPACE: Toggle gravity")
    print("  C: Clear all")
    print("  ESC: Quit")
    print()
    
    sandbox = ParticleSandbox()
    sandbox.run()


if __name__ == "__main__":
    main()
