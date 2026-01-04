"""
Angry Birds Clone - Physics Projectile Game
============================================

A simple Angry Birds-style game using the physics engine.
Launch birds at structures to knock them down!

Controls:
    MOUSE DRAG: Aim and set power for launch
    R: Reset level
    1-3: Select different levels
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
WIDTH, HEIGHT = 1200, 700
FPS = 60
GROUND_Y = HEIGHT - 80

# Colors
COLORS = {
    'sky_top': (135, 206, 250),
    'sky_bottom': (200, 230, 255),
    'ground': (139, 119, 101),
    'grass': (124, 179, 66),
    'slingshot': (101, 67, 33),
    'bird': (255, 80, 80),
    'bird_alt': (255, 200, 0),
    'pig': (120, 200, 80),
    'wood': (205, 170, 125),
    'stone': (150, 150, 150),
    'glass': (200, 230, 255),
    'text': (50, 50, 50),
    'ui_bg': (255, 255, 255),
}


class Block:
    """A destructible block in the structure."""
    
    def __init__(self, x, y, width, height, material='wood'):
        self.particle = Particle2D(
            position=Vector2D(x + width/2, y + height/2),
            mass=2.0 if material == 'wood' else 5.0
        )
        self.width = width
        self.height = height
        self.material = material
        self.health = 100 if material == 'wood' else 200
        self.destroyed = False
        
        # Color based on material
        self.color = COLORS.get(material, COLORS['wood'])
    
    def take_damage(self, amount):
        self.health -= amount
        if self.health <= 0:
            self.destroyed = True
    
    def draw(self, surface):
        if self.destroyed:
            return
        
        x = int(self.particle.position.x - self.width/2)
        y = int(self.particle.position.y - self.height/2)
        
        # Draw block
        pygame.draw.rect(surface, self.color, (x, y, self.width, self.height))
        pygame.draw.rect(surface, (0, 0, 0), (x, y, self.width, self.height), 2)
        
        # Damage cracks
        if self.health < 50:
            pygame.draw.line(surface, (0,0,0), (x+5, y+5), (x+self.width-5, y+self.height-5), 2)


class Pig:
    """A target pig to destroy."""
    
    def __init__(self, x, y):
        self.particle = Particle2D(position=Vector2D(x, y), mass=1.5)
        self.radius = 25
        self.health = 100
        self.destroyed = False
    
    def take_damage(self, amount):
        self.health -= amount
        if self.health <= 0:
            self.destroyed = True
    
    def draw(self, surface):
        if self.destroyed:
            return
        
        pos = (int(self.particle.position.x), int(self.particle.position.y))
        
        # Body
        pygame.draw.circle(surface, COLORS['pig'], pos, self.radius)
        pygame.draw.circle(surface, (0, 0, 0), pos, self.radius, 2)
        
        # Snout
        pygame.draw.ellipse(surface, (100, 180, 60), 
                          (pos[0]-8, pos[1]+5, 16, 12))
        
        # Eyes
        pygame.draw.circle(surface, (255, 255, 255), (pos[0]-8, pos[1]-5), 8)
        pygame.draw.circle(surface, (255, 255, 255), (pos[0]+8, pos[1]-5), 8)
        pygame.draw.circle(surface, (0, 0, 0), (pos[0]-8, pos[1]-5), 4)
        pygame.draw.circle(surface, (0, 0, 0), (pos[0]+8, pos[1]-5), 4)


class Bird:
    """A launchable bird projectile."""
    
    def __init__(self, x, y, bird_type='red'):
        self.particle = Particle2D(position=Vector2D(x, y), mass=1.0)
        self.radius = 20
        self.launched = False
        self.bird_type = bird_type
        self.color = COLORS['bird'] if bird_type == 'red' else COLORS['bird_alt']
    
    def launch(self, velocity):
        self.particle.velocity = velocity
        self.launched = True
    
    def draw(self, surface):
        pos = (int(self.particle.position.x), int(self.particle.position.y))
        
        # Body
        pygame.draw.circle(surface, self.color, pos, self.radius)
        pygame.draw.circle(surface, (0, 0, 0), pos, self.radius, 2)
        
        # Eyes
        pygame.draw.circle(surface, (255, 255, 255), (pos[0]-5, pos[1]-5), 6)
        pygame.draw.circle(surface, (255, 255, 255), (pos[0]+5, pos[1]-5), 6)
        pygame.draw.circle(surface, (0, 0, 0), (pos[0]-5, pos[1]-5), 3)
        pygame.draw.circle(surface, (0, 0, 0), (pos[0]+5, pos[1]-5), 3)
        
        # Beak
        pygame.draw.polygon(surface, (255, 180, 0), [
            (pos[0], pos[1]+5),
            (pos[0]+15, pos[1]+8),
            (pos[0], pos[1]+12)
        ])


class AngryBirdsGame:
    """Main game class."""
    
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Angry Birds Clone - Physics Demo")
        
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('Arial', 24, bold=True)
        self.big_font = pygame.font.SysFont('Arial', 48, bold=True)
        
        # Physics
        self.world = PhysicsWorld2D()
        self.world.set_bounds(Vector2D(0, 0), Vector2D(WIDTH, GROUND_Y))
        self.gravity = Gravity2D(Vector2D(0, 400))
        self.drag = Drag2D(k1=0.1, k2=0.001)
        
        # Game objects
        self.slingshot_pos = Vector2D(150, GROUND_Y - 100)
        self.birds = []
        self.current_bird = None
        self.blocks = []
        self.pigs = []
        
        # Game state
        self.dragging = False
        self.drag_start = None
        self.score = 0
        self.birds_left = 3
        self.level = 1
        self.game_over = False
        self.won = False
        
        self.load_level(1)
    
    def load_level(self, level_num):
        """Load a level configuration."""
        self.level = level_num
        self.blocks.clear()
        self.pigs.clear()
        self.birds.clear()
        self.score = 0
        self.birds_left = 3
        self.game_over = False
        self.won = False
        
        base_x = 800
        
        if level_num == 1:
            # Simple tower
            for i in range(4):
                self.blocks.append(Block(base_x, GROUND_Y - 40 - i*40, 80, 40, 'wood'))
            self.pigs.append(Pig(base_x + 40, GROUND_Y - 200))
            
        elif level_num == 2:
            # Two towers
            for i in range(3):
                self.blocks.append(Block(base_x - 50, GROUND_Y - 40 - i*40, 40, 40, 'wood'))
                self.blocks.append(Block(base_x + 50, GROUND_Y - 40 - i*40, 40, 40, 'wood'))
            self.blocks.append(Block(base_x - 50, GROUND_Y - 160, 140, 20, 'wood'))
            self.pigs.append(Pig(base_x, GROUND_Y - 60))
            self.pigs.append(Pig(base_x, GROUND_Y - 190))
            
        elif level_num == 3:
            # Stone fortress
            for i in range(3):
                self.blocks.append(Block(base_x - 80, GROUND_Y - 40 - i*40, 40, 40, 'stone'))
                self.blocks.append(Block(base_x + 80, GROUND_Y - 40 - i*40, 40, 40, 'stone'))
            self.blocks.append(Block(base_x - 80, GROUND_Y - 160, 200, 30, 'wood'))
            self.blocks.append(Block(base_x - 30, GROUND_Y - 40, 100, 80, 'glass'))
            self.pigs.append(Pig(base_x, GROUND_Y - 60))
            self.pigs.append(Pig(base_x - 60, GROUND_Y - 190))
            self.pigs.append(Pig(base_x + 60, GROUND_Y - 190))
        
        # Create first bird
        self.spawn_bird()
    
    def spawn_bird(self):
        """Spawn a new bird at slingshot."""
        if self.birds_left > 0:
            bird_type = 'red' if self.birds_left % 2 == 1 else 'yellow'
            self.current_bird = Bird(self.slingshot_pos.x, self.slingshot_pos.y, bird_type)
            self.birds.append(self.current_bird)
            self.birds_left -= 1
    
    def launch_bird(self, power_vector):
        """Launch the current bird."""
        if self.current_bird and not self.current_bird.launched:
            # Power scaling
            velocity = power_vector * 3
            velocity.y = -abs(velocity.y)  # Ensure upward arc
            
            self.current_bird.launch(velocity)
            self.world.add_particle(self.current_bird.particle)
            self.world.register_force(self.current_bird.particle, self.gravity)
            self.world.register_force(self.current_bird.particle, self.drag)
    
    def check_collisions(self):
        """Check for collisions between birds and targets."""
        for bird in self.birds:
            if not bird.launched:
                continue
            
            bird_pos = bird.particle.position
            bird_vel = bird.particle.velocity.length()
            
            # Check blocks
            for block in self.blocks:
                if block.destroyed:
                    continue
                
                # Simple AABB collision
                bx = block.particle.position.x - block.width/2
                by = block.particle.position.y - block.height/2
                
                if (bx < bird_pos.x < bx + block.width and
                    by < bird_pos.y < by + block.height):
                    damage = bird_vel * 0.5
                    block.take_damage(damage)
                    if block.destroyed:
                        self.score += 50
                    
                    # Bounce bird
                    bird.particle.velocity *= -0.3
            
            # Check pigs
            for pig in self.pigs:
                if pig.destroyed:
                    continue
                
                dist = (pig.particle.position - bird_pos).length()
                if dist < pig.radius + bird.radius:
                    damage = bird_vel * 0.8
                    pig.take_damage(damage)
                    if pig.destroyed:
                        self.score += 500
    
    def check_win_lose(self):
        """Check if game is won or lost."""
        # Win if all pigs destroyed
        if all(p.destroyed for p in self.pigs):
            self.won = True
            self.game_over = True
            return
        
        # Check if current bird is done (stopped or off screen)
        if self.current_bird and self.current_bird.launched:
            pos = self.current_bird.particle.position
            vel = self.current_bird.particle.velocity.length()
            
            if pos.x > WIDTH or pos.x < 0 or pos.y > HEIGHT:
                self.current_bird = None
            elif vel < 10 and self.current_bird.particle.position.y > GROUND_Y - 50:
                self.current_bird = None
        
        # Spawn next bird if needed
        if self.current_bird is None and not self.game_over:
            if self.birds_left > 0:
                self.spawn_bird()
            else:
                # Check if any birds still moving
                all_stopped = all(
                    not b.launched or b.particle.velocity.length() < 10 
                    for b in self.birds
                )
                if all_stopped:
                    self.game_over = True
    
    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                elif event.key == pygame.K_r:
                    self.load_level(self.level)
                elif event.key == pygame.K_1:
                    self.load_level(1)
                elif event.key == pygame.K_2:
                    self.load_level(2)
                elif event.key == pygame.K_3:
                    self.load_level(3)
            
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1 and self.current_bird and not self.current_bird.launched:
                    mouse = Vector2D(event.pos[0], event.pos[1])
                    dist = (mouse - self.slingshot_pos).length()
                    if dist < 100:
                        self.dragging = True
                        self.drag_start = mouse
            
            elif event.type == pygame.MOUSEBUTTONUP:
                if self.dragging and self.current_bird:
                    mouse = Vector2D(event.pos[0], event.pos[1])
                    power = self.slingshot_pos - mouse
                    self.launch_bird(power)
                self.dragging = False
            
            elif event.type == pygame.MOUSEMOTION:
                if self.dragging and self.current_bird:
                    mouse = Vector2D(event.pos[0], event.pos[1])
                    # Limit drag distance
                    delta = mouse - self.slingshot_pos
                    if delta.length() > 100:
                        delta = delta.normalized() * 100
                    self.current_bird.particle.position = self.slingshot_pos + delta
        
        return True
    
    def update(self):
        dt = self.clock.get_time() / 1000.0
        dt = min(dt, 0.05)
        
        if not self.game_over:
            self.world.update(dt)
            self.check_collisions()
            self.check_win_lose()
    
    def draw(self):
        # Sky gradient
        for y in range(HEIGHT):
            t = y / HEIGHT
            color = (
                int(COLORS['sky_top'][0] + (COLORS['sky_bottom'][0] - COLORS['sky_top'][0]) * t),
                int(COLORS['sky_top'][1] + (COLORS['sky_bottom'][1] - COLORS['sky_top'][1]) * t),
                int(COLORS['sky_top'][2] + (COLORS['sky_bottom'][2] - COLORS['sky_top'][2]) * t),
            )
            pygame.draw.line(self.screen, color, (0, y), (WIDTH, y))
        
        # Ground
        pygame.draw.rect(self.screen, COLORS['ground'], (0, GROUND_Y, WIDTH, HEIGHT - GROUND_Y))
        pygame.draw.rect(self.screen, COLORS['grass'], (0, GROUND_Y - 10, WIDTH, 20))
        
        # Slingshot
        sx, sy = int(self.slingshot_pos.x), int(self.slingshot_pos.y)
        pygame.draw.rect(self.screen, COLORS['slingshot'], (sx - 15, sy, 10, 80))
        pygame.draw.rect(self.screen, COLORS['slingshot'], (sx + 5, sy, 10, 80))
        
        # Trajectory line if dragging
        if self.dragging and self.current_bird:
            bird_pos = self.current_bird.particle.position
            power = (self.slingshot_pos - bird_pos) * 3
            
            # Draw predicted trajectory
            points = []
            pos = Vector2D(bird_pos.x, bird_pos.y)
            vel = Vector2D(power.x, -abs(power.y))
            
            for _ in range(50):
                points.append((int(pos.x), int(pos.y)))
                vel.y += 400 * 0.02  # Gravity
                pos.x += vel.x * 0.02
                pos.y += vel.y * 0.02
                if pos.y > GROUND_Y:
                    break
            
            if len(points) > 1:
                pygame.draw.lines(self.screen, (100, 100, 100), False, points, 2)
            
            # Slingshot bands
            pygame.draw.line(self.screen, (80, 50, 20), 
                           (sx - 10, sy + 10), 
                           (int(bird_pos.x), int(bird_pos.y)), 4)
            pygame.draw.line(self.screen, (80, 50, 20), 
                           (sx + 10, sy + 10), 
                           (int(bird_pos.x), int(bird_pos.y)), 4)
        
        # Draw blocks
        for block in self.blocks:
            block.draw(self.screen)
        
        # Draw pigs
        for pig in self.pigs:
            pig.draw(self.screen)
        
        # Draw birds
        for bird in self.birds:
            bird.draw(self.screen)
        
        # UI
        score_text = self.font.render(f"Score: {self.score}", True, COLORS['text'])
        self.screen.blit(score_text, (20, 20))
        
        birds_text = self.font.render(f"Birds: {self.birds_left}", True, COLORS['text'])
        self.screen.blit(birds_text, (20, 50))
        
        level_text = self.font.render(f"Level {self.level} (Press 1-3)", True, COLORS['text'])
        self.screen.blit(level_text, (WIDTH - 250, 20))
        
        # Game over overlay
        if self.game_over:
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 128))
            self.screen.blit(overlay, (0, 0))
            
            if self.won:
                text = self.big_font.render("YOU WIN!", True, (255, 255, 0))
            else:
                text = self.big_font.render("GAME OVER", True, (255, 100, 100))
            
            rect = text.get_rect(center=(WIDTH//2, HEIGHT//2))
            self.screen.blit(text, rect)
            
            restart = self.font.render("Press R to restart", True, (255, 255, 255))
            self.screen.blit(restart, (WIDTH//2 - 100, HEIGHT//2 + 50))
        
        pygame.display.flip()
    
    def run(self):
        running = True
        while running:
            running = self.handle_events()
            self.update()
            self.draw()
            self.clock.tick(FPS)
        
        pygame.quit()


def main():
    print("=" * 50)
    print("   ANGRY BIRDS CLONE")
    print("   Physics Engine Demo Game")
    print("=" * 50)
    print()
    print("Controls:")
    print("  DRAG from slingshot to launch birds")
    print("  1-3: Select level")
    print("  R: Reset level")
    print("  ESC: Quit")
    print()
    
    game = AngryBirdsGame()
    game.run()


if __name__ == "__main__":
    main()
