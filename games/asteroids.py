"""
Asteroids Clone - Space Shooter Physics Game
=============================================

Classic asteroids game with realistic physics.
Control a spaceship, shoot asteroids, and survive!

Controls:
    W/UP: Thrust forward
    A/D or LEFT/RIGHT: Rotate ship
    SPACE: Shoot
    R: Reset game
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


# Constants
WIDTH, HEIGHT = 1200, 800
FPS = 60

# Colors
COLORS = {
    'background': (5, 5, 15),
    'ship': (100, 255, 200),
    'thrust': (255, 150, 50),
    'bullet': (255, 255, 100),
    'asteroid_large': (150, 140, 130),
    'asteroid_medium': (130, 120, 110),
    'asteroid_small': (110, 100, 90),
    'explosion': (255, 200, 100),
    'text': (255, 255, 255),
    'star': (200, 200, 220),
}


class Ship:
    """Player's spaceship."""
    
    def __init__(self, x, y):
        self.particle = Particle2D(
            position=Vector2D(x, y),
            velocity=Vector2D(0, 0),
            mass=1.0
        )
        self.angle = -math.pi / 2  # Pointing up
        self.rotation_speed = 4.0
        self.thrust_power = 400
        self.max_speed = 500
        self.thrusting = False
        self.invulnerable = 0  # Invulnerability timer after respawn
        self.size = 20
        self.shoot_cooldown = 0
    
    def rotate(self, direction, dt):
        """Rotate ship. direction: -1 (left) or 1 (right)"""
        self.angle += direction * self.rotation_speed * dt
    
    def thrust(self, dt):
        """Apply thrust in facing direction."""
        self.thrusting = True
        
        # Calculate acceleration in facing direction
        thrust_dir = Vector2D(math.cos(self.angle), math.sin(self.angle))
        acceleration = thrust_dir * self.thrust_power
        
        # Apply to velocity
        self.particle.velocity += acceleration * dt
        
        # Limit speed
        speed = self.particle.velocity.length()
        if speed > self.max_speed:
            self.particle.velocity = self.particle.velocity.normalized() * self.max_speed
    
    def update(self, dt):
        # Move
        self.particle.position += self.particle.velocity * dt
        
        # Apply drag
        self.particle.velocity *= 0.99
        
        # Screen wrap
        if self.particle.position.x < 0:
            self.particle.position.x = WIDTH
        elif self.particle.position.x > WIDTH:
            self.particle.position.x = 0
        
        if self.particle.position.y < 0:
            self.particle.position.y = HEIGHT
        elif self.particle.position.y > HEIGHT:
            self.particle.position.y = 0
        
        # Cooldowns
        if self.shoot_cooldown > 0:
            self.shoot_cooldown -= dt
        
        if self.invulnerable > 0:
            self.invulnerable -= dt
        
        self.thrusting = False
    
    def shoot(self):
        """Create a bullet if cooldown allows."""
        if self.shoot_cooldown > 0:
            return None
        
        self.shoot_cooldown = 0.2
        
        # Bullet spawns at nose of ship
        nose = Vector2D(
            self.particle.position.x + math.cos(self.angle) * self.size * 1.5,
            self.particle.position.y + math.sin(self.angle) * self.size * 1.5
        )
        
        bullet_speed = 600
        velocity = Vector2D(
            math.cos(self.angle) * bullet_speed + self.particle.velocity.x,
            math.sin(self.angle) * bullet_speed + self.particle.velocity.y
        )
        
        return Bullet(nose.x, nose.y, velocity)
    
    def draw(self, surface):
        # Skip drawing if invulnerable (blinking effect)
        if self.invulnerable > 0 and int(self.invulnerable * 10) % 2 == 0:
            return
        
        x, y = self.particle.position.x, self.particle.position.y
        
        # Ship triangle points
        nose = (
            x + math.cos(self.angle) * self.size,
            y + math.sin(self.angle) * self.size
        )
        left = (
            x + math.cos(self.angle + 2.5) * self.size * 0.8,
            y + math.sin(self.angle + 2.5) * self.size * 0.8
        )
        right = (
            x + math.cos(self.angle - 2.5) * self.size * 0.8,
            y + math.sin(self.angle - 2.5) * self.size * 0.8
        )
        back = (
            x + math.cos(self.angle + math.pi) * self.size * 0.4,
            y + math.sin(self.angle + math.pi) * self.size * 0.4
        )
        
        # Draw ship
        pygame.draw.polygon(surface, COLORS['ship'], [nose, left, back, right])
        pygame.draw.polygon(surface, (255, 255, 255), [nose, left, back, right], 2)
        
        # Draw thrust flame
        if self.thrusting:
            flame_len = random.uniform(15, 25)
            flame = (
                x + math.cos(self.angle + math.pi) * (self.size * 0.5 + flame_len),
                y + math.sin(self.angle + math.pi) * (self.size * 0.5 + flame_len)
            )
            pygame.draw.polygon(surface, COLORS['thrust'], [left, flame, right])


class Bullet:
    """Projectile fired by ship."""
    
    def __init__(self, x, y, velocity):
        self.particle = Particle2D(
            position=Vector2D(x, y),
            velocity=velocity,
            mass=0.1
        )
        self.lifetime = 2.0
        self.radius = 3
        self.dead = False
    
    def update(self, dt):
        self.particle.position += self.particle.velocity * dt
        self.lifetime -= dt
        
        if self.lifetime <= 0:
            self.dead = True
        
        # Screen wrap
        if self.particle.position.x < 0:
            self.particle.position.x = WIDTH
        elif self.particle.position.x > WIDTH:
            self.particle.position.x = 0
        
        if self.particle.position.y < 0:
            self.particle.position.y = HEIGHT
        elif self.particle.position.y > HEIGHT:
            self.particle.position.y = 0
    
    def draw(self, surface):
        pos = (int(self.particle.position.x), int(self.particle.position.y))
        
        # Glow
        glow_surf = pygame.Surface((20, 20), pygame.SRCALPHA)
        pygame.draw.circle(glow_surf, (255, 255, 100, 100), (10, 10), 10)
        surface.blit(glow_surf, (pos[0] - 10, pos[1] - 10))
        
        pygame.draw.circle(surface, COLORS['bullet'], pos, self.radius)


class Asteroid:
    """Space rock to destroy."""
    
    def __init__(self, x, y, size='large'):
        self.size = size
        
        if size == 'large':
            self.radius = 50
            speed = random.uniform(50, 100)
        elif size == 'medium':
            self.radius = 30
            speed = random.uniform(80, 150)
        else:  # small
            self.radius = 15
            speed = random.uniform(100, 200)
        
        angle = random.uniform(0, 2 * math.pi)
        velocity = Vector2D(math.cos(angle) * speed, math.sin(angle) * speed)
        
        self.particle = Particle2D(
            position=Vector2D(x, y),
            velocity=velocity,
            mass=self.radius * 0.1
        )
        
        self.rotation = random.uniform(0, 2 * math.pi)
        self.rotation_speed = random.uniform(-2, 2)
        self.destroyed = False
        
        # Generate random polygon shape
        self.points = []
        num_points = random.randint(8, 12)
        for i in range(num_points):
            angle = (i / num_points) * 2 * math.pi
            dist = self.radius * random.uniform(0.7, 1.0)
            self.points.append((angle, dist))
    
    def update(self, dt):
        self.particle.position += self.particle.velocity * dt
        self.rotation += self.rotation_speed * dt
        
        # Screen wrap
        if self.particle.position.x < -self.radius:
            self.particle.position.x = WIDTH + self.radius
        elif self.particle.position.x > WIDTH + self.radius:
            self.particle.position.x = -self.radius
        
        if self.particle.position.y < -self.radius:
            self.particle.position.y = HEIGHT + self.radius
        elif self.particle.position.y > HEIGHT + self.radius:
            self.particle.position.y = -self.radius
    
    def split(self):
        """Split into smaller asteroids."""
        if self.size == 'large':
            return [
                Asteroid(self.particle.position.x, self.particle.position.y, 'medium'),
                Asteroid(self.particle.position.x, self.particle.position.y, 'medium'),
            ]
        elif self.size == 'medium':
            return [
                Asteroid(self.particle.position.x, self.particle.position.y, 'small'),
                Asteroid(self.particle.position.x, self.particle.position.y, 'small'),
            ]
        return []
    
    def draw(self, surface):
        x, y = self.particle.position.x, self.particle.position.y
        
        # Calculate polygon points
        points = []
        for angle, dist in self.points:
            px = x + math.cos(angle + self.rotation) * dist
            py = y + math.sin(angle + self.rotation) * dist
            points.append((px, py))
        
        # Color based on size
        if self.size == 'large':
            color = COLORS['asteroid_large']
        elif self.size == 'medium':
            color = COLORS['asteroid_medium']
        else:
            color = COLORS['asteroid_small']
        
        pygame.draw.polygon(surface, color, points)
        pygame.draw.polygon(surface, (200, 190, 180), points, 2)


class Particle:
    """Visual particle for explosions."""
    
    def __init__(self, x, y, color):
        angle = random.uniform(0, 2 * math.pi)
        speed = random.uniform(50, 200)
        
        self.x = x
        self.y = y
        self.vx = math.cos(angle) * speed
        self.vy = math.sin(angle) * speed
        self.color = color
        self.lifetime = random.uniform(0.3, 1.0)
        self.dead = False
    
    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vx *= 0.98
        self.vy *= 0.98
        self.lifetime -= dt
        if self.lifetime <= 0:
            self.dead = True
    
    def draw(self, surface):
        alpha = self.lifetime
        color = (
            int(self.color[0] * alpha),
            int(self.color[1] * alpha),
            int(self.color[2] * alpha),
        )
        pygame.draw.circle(surface, color, (int(self.x), int(self.y)), 2)


class AsteroidsGame:
    """Main game class."""
    
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Asteroids Clone - Physics Demo")
        
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('Arial', 28, bold=True)
        self.big_font = pygame.font.SysFont('Arial', 64, bold=True)
        
        # Generate stars
        self.stars = [(random.randint(0, WIDTH), random.randint(0, HEIGHT), 
                      random.uniform(0.5, 2)) for _ in range(100)]
        
        self.reset_game()
    
    def reset_game(self):
        self.ship = Ship(WIDTH/2, HEIGHT/2)
        self.ship.invulnerable = 2.0
        
        self.bullets = []
        self.asteroids = []
        self.particles = []
        
        self.score = 0
        self.lives = 3
        self.level = 1
        self.game_over = False
        
        self.spawn_asteroids(4)
    
    def spawn_asteroids(self, count):
        """Spawn asteroids away from player."""
        for _ in range(count):
            while True:
                x = random.randint(0, WIDTH)
                y = random.randint(0, HEIGHT)
                
                # Ensure not too close to ship
                dist = math.sqrt((x - self.ship.particle.position.x)**2 + 
                               (y - self.ship.particle.position.y)**2)
                if dist > 200:
                    break
            
            self.asteroids.append(Asteroid(x, y, 'large'))
    
    def spawn_explosion(self, x, y, color, count=20):
        """Create explosion particles."""
        for _ in range(count):
            self.particles.append(Particle(x, y, color))
    
    def check_collisions(self):
        # Bullet vs Asteroid
        for bullet in self.bullets[:]:
            if bullet.dead:
                continue
            
            for asteroid in self.asteroids[:]:
                if asteroid.destroyed:
                    continue
                
                dist = (bullet.particle.position - asteroid.particle.position).length()
                if dist < asteroid.radius:
                    # Hit!
                    bullet.dead = True
                    asteroid.destroyed = True
                    
                    # Score
                    if asteroid.size == 'large':
                        self.score += 20
                    elif asteroid.size == 'medium':
                        self.score += 50
                    else:
                        self.score += 100
                    
                    # Explosion
                    self.spawn_explosion(
                        asteroid.particle.position.x,
                        asteroid.particle.position.y,
                        COLORS['explosion'],
                        count=15
                    )
                    
                    # Split asteroid
                    new_asteroids = asteroid.split()
                    self.asteroids.extend(new_asteroids)
                    
                    break
        
        # Ship vs Asteroid
        if self.ship.invulnerable <= 0:
            for asteroid in self.asteroids:
                if asteroid.destroyed:
                    continue
                
                dist = (self.ship.particle.position - asteroid.particle.position).length()
                if dist < asteroid.radius + self.ship.size:
                    # Ship destroyed!
                    self.spawn_explosion(
                        self.ship.particle.position.x,
                        self.ship.particle.position.y,
                        COLORS['ship'],
                        count=30
                    )
                    
                    self.lives -= 1
                    if self.lives <= 0:
                        self.game_over = True
                    else:
                        self.ship = Ship(WIDTH/2, HEIGHT/2)
                        self.ship.invulnerable = 2.0
                    
                    return
        
        # Remove destroyed
        self.bullets = [b for b in self.bullets if not b.dead]
        self.asteroids = [a for a in self.asteroids if not a.destroyed]
        self.particles = [p for p in self.particles if not p.dead]
        
        # Next level if no asteroids
        if len(self.asteroids) == 0:
            self.level += 1
            self.spawn_asteroids(4 + self.level)
            self.ship.invulnerable = 2.0
    
    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                
                elif event.key == pygame.K_r:
                    self.reset_game()
                
                elif event.key == pygame.K_SPACE:
                    if self.game_over:
                        self.reset_game()
                    else:
                        bullet = self.ship.shoot()
                        if bullet:
                            self.bullets.append(bullet)
        
        return True
    
    def update(self):
        if self.game_over:
            return
        
        dt = self.clock.get_time() / 1000.0
        dt = min(dt, 0.033)
        
        # Input
        keys = pygame.key.get_pressed()
        
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            self.ship.rotate(-1, dt)
        if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            self.ship.rotate(1, dt)
        if keys[pygame.K_UP] or keys[pygame.K_w]:
            self.ship.thrust(dt)
        
        # Continuous shooting with space held
        if keys[pygame.K_SPACE]:
            bullet = self.ship.shoot()
            if bullet:
                self.bullets.append(bullet)
        
        # Update all objects
        self.ship.update(dt)
        
        for bullet in self.bullets:
            bullet.update(dt)
        
        for asteroid in self.asteroids:
            asteroid.update(dt)
        
        for particle in self.particles:
            particle.update(dt)
        
        # Check collisions
        self.check_collisions()
    
    def draw(self):
        self.screen.fill(COLORS['background'])
        
        # Stars
        for x, y, brightness in self.stars:
            color = int(50 * brightness), int(50 * brightness), int(60 * brightness)
            pygame.draw.circle(self.screen, color, (x, y), int(brightness))
        
        # Particles
        for particle in self.particles:
            particle.draw(self.screen)
        
        # Asteroids
        for asteroid in self.asteroids:
            asteroid.draw(self.screen)
        
        # Bullets
        for bullet in self.bullets:
            bullet.draw(self.screen)
        
        # Ship
        if not self.game_over:
            self.ship.draw(self.screen)
        
        # UI
        score_text = self.font.render(f"Score: {self.score}", True, COLORS['text'])
        self.screen.blit(score_text, (20, 20))
        
        lives_text = self.font.render(f"Lives: {self.lives}", True, COLORS['text'])
        self.screen.blit(lives_text, (20, 50))
        
        level_text = self.font.render(f"Level: {self.level}", True, COLORS['text'])
        self.screen.blit(level_text, (WIDTH - 150, 20))
        
        # Game over
        if self.game_over:
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 180))
            self.screen.blit(overlay, (0, 0))
            
            text = self.big_font.render("GAME OVER", True, (255, 100, 100))
            rect = text.get_rect(center=(WIDTH/2, HEIGHT/2 - 30))
            self.screen.blit(text, rect)
            
            score_text = self.font.render(f"Final Score: {self.score}", True, COLORS['text'])
            rect = score_text.get_rect(center=(WIDTH/2, HEIGHT/2 + 30))
            self.screen.blit(score_text, rect)
            
            restart = self.font.render("Press SPACE or R to restart", True, (200, 200, 200))
            rect = restart.get_rect(center=(WIDTH/2, HEIGHT/2 + 80))
            self.screen.blit(restart, rect)
        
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
    print("   ASTEROIDS CLONE")
    print("   Physics Demo Game")
    print("=" * 50)
    print()
    print("Controls:")
    print("  W/UP: Thrust forward")
    print("  A/D or LEFT/RIGHT: Rotate ship")
    print("  SPACE: Shoot")
    print("  R: Reset game")
    print("  ESC: Quit")
    print()
    
    game = AsteroidsGame()
    game.run()


if __name__ == "__main__":
    main()
