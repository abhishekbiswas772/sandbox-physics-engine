"""
Breakout Clone - Classic Arcade Physics Game
=============================================

Classic brick-breaking game using the physics engine.
Control a paddle to bounce a ball and destroy all bricks!

Controls:
    MOUSE / A,D / ARROWS: Move paddle
    SPACE: Launch ball / Pause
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
WIDTH, HEIGHT = 1000, 800
FPS = 60

# Colors
COLORS = {
    'background': (15, 15, 25),
    'paddle': (100, 200, 255),
    'ball': (255, 255, 255),
    'ball_trail': (100, 150, 255),
    'brick_colors': [
        (255, 80, 80),    # Red
        (255, 150, 50),   # Orange
        (255, 220, 50),   # Yellow
        (100, 255, 100),  # Green
        (100, 200, 255),  # Blue
        (200, 100, 255),  # Purple
    ],
    'text': (255, 255, 255),
    'border': (50, 50, 70),
}


class Ball:
    """The bouncing ball."""
    
    def __init__(self, x, y):
        self.particle = Particle2D(
            position=Vector2D(x, y),
            velocity=Vector2D(0, 0),
            mass=1.0
        )
        self.radius = 10
        self.launched = False
        self.trail = []
        self.max_trail = 20
        self.speed = 500
    
    def launch(self):
        """Launch the ball upward with random angle."""
        angle = random.uniform(-0.5, 0.5)
        self.particle.velocity = Vector2D(
            math.sin(angle) * self.speed,
            -self.speed
        )
        self.launched = True
    
    def update(self, dt):
        if not self.launched:
            return
        
        # Simple integration (no forces, constant velocity)
        self.particle.position += self.particle.velocity * dt
        
        # Update trail
        pos = (int(self.particle.position.x), int(self.particle.position.y))
        self.trail.append(pos)
        if len(self.trail) > self.max_trail:
            self.trail.pop(0)
        
        # Wall bounces
        if self.particle.position.x <= self.radius:
            self.particle.position.x = self.radius
            self.particle.velocity.x = abs(self.particle.velocity.x)
        
        if self.particle.position.x >= WIDTH - self.radius:
            self.particle.position.x = WIDTH - self.radius
            self.particle.velocity.x = -abs(self.particle.velocity.x)
        
        if self.particle.position.y <= self.radius:
            self.particle.position.y = self.radius
            self.particle.velocity.y = abs(self.particle.velocity.y)
    
    def draw(self, surface):
        # Trail
        for i, pos in enumerate(self.trail):
            alpha = int(255 * i / len(self.trail)) if self.trail else 0
            color = (
                int(COLORS['ball_trail'][0] * i / max(1, len(self.trail))),
                int(COLORS['ball_trail'][1] * i / max(1, len(self.trail))),
                int(COLORS['ball_trail'][2] * i / max(1, len(self.trail))),
            )
            r = int(self.radius * i / max(1, len(self.trail)))
            if r > 0:
                pygame.draw.circle(surface, color, pos, r)
        
        # Ball
        pos = (int(self.particle.position.x), int(self.particle.position.y))
        
        # Glow
        glow_surf = pygame.Surface((self.radius*4, self.radius*4), pygame.SRCALPHA)
        pygame.draw.circle(glow_surf, (255, 255, 255, 50), 
                          (self.radius*2, self.radius*2), self.radius*2)
        surface.blit(glow_surf, (pos[0] - self.radius*2, pos[1] - self.radius*2))
        
        pygame.draw.circle(surface, COLORS['ball'], pos, self.radius)


class Paddle:
    """Player-controlled paddle."""
    
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.width = 120
        self.height = 15
        self.speed = 600
    
    def move(self, direction, dt):
        self.x += direction * self.speed * dt
        self.x = max(self.width/2, min(WIDTH - self.width/2, self.x))
    
    def move_to(self, target_x):
        self.x = max(self.width/2, min(WIDTH - self.width/2, target_x))
    
    def collides_with(self, ball):
        """Check collision with ball and return True if collided."""
        bx, by = ball.particle.position.x, ball.particle.position.y
        
        # AABB collision
        left = self.x - self.width/2
        right = self.x + self.width/2
        top = self.y - self.height/2
        bottom = self.y + self.height/2
        
        if (left - ball.radius < bx < right + ball.radius and
            top - ball.radius < by < bottom + ball.radius):
            
            # Calculate bounce angle based on where ball hit paddle
            hit_pos = (bx - self.x) / (self.width / 2)  # -1 to 1
            angle = hit_pos * 0.8  # Max angle about 45 degrees
            
            # Set velocity based on hit position
            speed = ball.particle.velocity.length()
            speed = max(400, min(800, speed * 1.01))  # Slight speedup, capped
            
            ball.particle.velocity = Vector2D(
                math.sin(angle) * speed,
                -abs(math.cos(angle) * speed)
            )
            
            # Push ball out of paddle
            ball.particle.position.y = top - ball.radius
            
            return True
        
        return False
    
    def draw(self, surface):
        rect = pygame.Rect(
            self.x - self.width/2,
            self.y - self.height/2,
            self.width,
            self.height
        )
        
        # Glow
        glow_rect = rect.inflate(10, 10)
        pygame.draw.rect(surface, (50, 100, 150), glow_rect, border_radius=10)
        
        # Paddle
        pygame.draw.rect(surface, COLORS['paddle'], rect, border_radius=5)
        
        # Highlight
        highlight = pygame.Rect(rect.x + 5, rect.y + 2, rect.width - 10, 3)
        pygame.draw.rect(surface, (150, 220, 255), highlight, border_radius=2)


class Brick:
    """Destroyable brick."""
    
    def __init__(self, x, y, width, height, color, hits=1):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.color = color
        self.hits = hits
        self.max_hits = hits
        self.destroyed = False
    
    def take_hit(self):
        self.hits -= 1
        if self.hits <= 0:
            self.destroyed = True
            return True
        return False
    
    def collides_with(self, ball):
        """Check collision with ball."""
        if self.destroyed:
            return False
        
        bx, by = ball.particle.position.x, ball.particle.position.y
        br = ball.radius
        
        # Find closest point on brick to ball
        closest_x = max(self.x, min(bx, self.x + self.width))
        closest_y = max(self.y, min(by, self.y + self.height))
        
        # Check distance
        dist_x = bx - closest_x
        dist_y = by - closest_y
        dist_sq = dist_x * dist_x + dist_y * dist_y
        
        if dist_sq < br * br:
            # Collision! Determine which side
            from_left = abs(bx - self.x)
            from_right = abs(bx - (self.x + self.width))
            from_top = abs(by - self.y)
            from_bottom = abs(by - (self.y + self.height))
            
            min_dist = min(from_left, from_right, from_top, from_bottom)
            
            if min_dist == from_left or min_dist == from_right:
                ball.particle.velocity.x *= -1
            else:
                ball.particle.velocity.y *= -1
            
            return True
        
        return False
    
    def draw(self, surface):
        if self.destroyed:
            return
        
        rect = pygame.Rect(self.x, self.y, self.width, self.height)
        
        # Darken color based on hits remaining
        color_factor = self.hits / self.max_hits
        color = (
            int(self.color[0] * (0.5 + 0.5 * color_factor)),
            int(self.color[1] * (0.5 + 0.5 * color_factor)),
            int(self.color[2] * (0.5 + 0.5 * color_factor)),
        )
        
        pygame.draw.rect(surface, color, rect, border_radius=3)
        pygame.draw.rect(surface, (255, 255, 255, 100), rect, 1, border_radius=3)
        
        # Highlight
        highlight = pygame.Rect(self.x + 3, self.y + 2, self.width - 6, 2)
        pygame.draw.rect(surface, (255, 255, 255), highlight, border_radius=1)


class BreakoutGame:
    """Main game class."""
    
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Breakout Clone - Physics Demo")
        
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('Arial', 28, bold=True)
        self.big_font = pygame.font.SysFont('Arial', 64, bold=True)
        
        self.reset_game()
    
    def reset_game(self):
        """Reset to initial state."""
        # Game state
        self.score = 0
        self.lives = 3
        self.level = 1
        self.game_over = False
        self.paused = False
        self.won = False
        
        # Create paddle
        self.paddle = Paddle(WIDTH / 2, HEIGHT - 50)
        
        # Create ball
        self.ball = Ball(WIDTH / 2, HEIGHT - 80)
        
        # Create bricks
        self.create_bricks()
    
    def create_bricks(self):
        """Create brick layout."""
        self.bricks = []
        
        rows = 6
        cols = 12
        brick_width = 70
        brick_height = 25
        padding = 5
        start_x = (WIDTH - (cols * (brick_width + padding))) / 2
        start_y = 80
        
        for row in range(rows):
            color = COLORS['brick_colors'][row % len(COLORS['brick_colors'])]
            hits = 1 if row >= rows - 2 else (2 if row >= rows - 4 else 3)
            
            for col in range(cols):
                x = start_x + col * (brick_width + padding)
                y = start_y + row * (brick_height + padding)
                self.bricks.append(Brick(x, y, brick_width, brick_height, color, hits))
    
    def lose_life(self):
        """Handle losing a life."""
        self.lives -= 1
        if self.lives <= 0:
            self.game_over = True
        else:
            # Reset ball
            self.ball = Ball(self.paddle.x, HEIGHT - 80)
    
    def check_win(self):
        """Check if all bricks destroyed."""
        if all(b.destroyed for b in self.bricks):
            self.won = True
            self.game_over = True
    
    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                
                elif event.key == pygame.K_SPACE:
                    if self.game_over:
                        self.reset_game()
                    elif not self.ball.launched:
                        self.ball.launch()
                    else:
                        self.paused = not self.paused
                
                elif event.key == pygame.K_r:
                    self.reset_game()
        
        return True
    
    def update(self):
        if self.game_over or self.paused:
            return
        
        dt = self.clock.get_time() / 1000.0
        dt = min(dt, 0.033)
        
        # Get input
        keys = pygame.key.get_pressed()
        mouse_x = pygame.mouse.get_pos()[0]
        
        # Move paddle
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            self.paddle.move(-1, dt)
        elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            self.paddle.move(1, dt)
        else:
            # Follow mouse
            self.paddle.move_to(mouse_x)
        
        # Move ball with paddle if not launched
        if not self.ball.launched:
            self.ball.particle.position.x = self.paddle.x
            self.ball.particle.position.y = HEIGHT - 80
        else:
            # Update ball
            self.ball.update(dt)
            
            # Paddle collision
            self.paddle.collides_with(self.ball)
            
            # Brick collisions
            for brick in self.bricks:
                if brick.collides_with(self.ball):
                    if brick.take_hit():
                        self.score += 100 * brick.max_hits
                    else:
                        self.score += 10
                    break
            
            # Ball fell below screen
            if self.ball.particle.position.y > HEIGHT + self.ball.radius:
                self.lose_life()
            
            # Check win
            self.check_win()
    
    def draw(self):
        # Background with gradient
        for y in range(HEIGHT):
            shade = int(15 + y * 0.02)
            pygame.draw.line(self.screen, (shade, shade, shade + 10), (0, y), (WIDTH, y))
        
        # Border
        pygame.draw.rect(self.screen, COLORS['border'], (0, 0, WIDTH, HEIGHT), 3)
        
        # Draw bricks
        for brick in self.bricks:
            brick.draw(self.screen)
        
        # Draw paddle
        self.paddle.draw(self.screen)
        
        # Draw ball
        self.ball.draw(self.screen)
        
        # UI
        score_text = self.font.render(f"Score: {self.score}", True, COLORS['text'])
        self.screen.blit(score_text, (20, 20))
        
        lives_text = self.font.render(f"Lives: {self.lives}", True, COLORS['text'])
        self.screen.blit(lives_text, (WIDTH - 150, 20))
        
        # Launch prompt
        if not self.ball.launched and not self.game_over:
            prompt = self.font.render("Press SPACE to launch", True, (200, 200, 200))
            rect = prompt.get_rect(center=(WIDTH/2, HEIGHT - 150))
            self.screen.blit(prompt, rect)
        
        # Pause overlay
        if self.paused:
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 128))
            self.screen.blit(overlay, (0, 0))
            
            text = self.big_font.render("PAUSED", True, COLORS['text'])
            rect = text.get_rect(center=(WIDTH/2, HEIGHT/2))
            self.screen.blit(text, rect)
        
        # Game over overlay
        if self.game_over:
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 180))
            self.screen.blit(overlay, (0, 0))
            
            if self.won:
                text = self.big_font.render("YOU WIN!", True, (100, 255, 100))
            else:
                text = self.big_font.render("GAME OVER", True, (255, 100, 100))
            
            rect = text.get_rect(center=(WIDTH/2, HEIGHT/2 - 30))
            self.screen.blit(text, rect)
            
            score_text = self.font.render(f"Final Score: {self.score}", True, COLORS['text'])
            rect = score_text.get_rect(center=(WIDTH/2, HEIGHT/2 + 30))
            self.screen.blit(score_text, rect)
            
            restart = self.font.render("Press SPACE to restart", True, (200, 200, 200))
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
    print("   BREAKOUT CLONE")
    print("   Physics Demo Game")
    print("=" * 50)
    print()
    print("Controls:")
    print("  MOUSE / A,D / ARROWS: Move paddle")
    print("  SPACE: Launch ball / Pause")
    print("  R: Reset game")
    print("  ESC: Quit")
    print()
    
    game = BreakoutGame()
    game.run()


if __name__ == "__main__":
    main()
