import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pygame
import random
import sys

# ── setup ──────────────────────────────────────────────────
pygame.init()
W, H = 640, 480
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("Hand Dodge Game")
clock = pygame.time.Clock()
font = pygame.font.SysFont("Arial", 28)

cap = cv2.VideoCapture(0)

# new mediapipe API
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)
detector = HandLandmarker.create_from_options(options)

# ── game state ─────────────────────────────────────────────
paddle_x = W // 2
PADDLE_W, PADDLE_H = 100, 15
BLOCK_W, BLOCK_H = 50, 30
score = 0
lives = 3
blocks = []
spawn_timer = 0

def spawn_block():
    x = random.randint(0, W - BLOCK_W)
    speed = random.randint(4, 8)
    return {"x": x, "y": -BLOCK_H, "speed": speed}

# ── main loop ──────────────────────────────────────────────
while True:
    clock.tick(30)

    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # new API needs mp.Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    if result.hand_landmarks:
        wrist = result.hand_landmarks[0][0]   # landmark 0 = wrist
        paddle_x = int(wrist.x * W) - PADDLE_W // 2
        paddle_x = max(0, min(W - PADDLE_W, paddle_x))

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            cap.release()
            pygame.quit()
            sys.exit()

    spawn_timer += 1
    if spawn_timer >= 20:
        blocks.append(spawn_block())
        spawn_timer = 0

    for b in blocks[:]:
        b["y"] += b["speed"]
        paddle_rect = pygame.Rect(paddle_x, H - 40, PADDLE_W, PADDLE_H)
        block_rect  = pygame.Rect(b["x"], b["y"], BLOCK_W, BLOCK_H)
        if block_rect.colliderect(paddle_rect):
            blocks.remove(b)
            score += 1
        elif b["y"] > H:
            blocks.remove(b)
            lives -= 1

    screen.fill((15, 15, 30))

    cam_small = cv2.resize(frame, (160, 120))
    cam_surf = pygame.surfarray.make_surface(
        cv2.cvtColor(cam_small, cv2.COLOR_BGR2RGB).swapaxes(0, 1)
    )
    screen.blit(cam_surf, (W - 165, 5))

    pygame.draw.rect(screen, (80, 200, 255), (paddle_x, H - 40, PADDLE_W, PADDLE_H), border_radius=6)

    for b in blocks:
        pygame.draw.rect(screen, (255, 90, 90), (b["x"], b["y"], BLOCK_W, BLOCK_H), border_radius=4)

    screen.blit(font.render(f"Score: {score}", True, (255, 255, 255)), (10, 10))
    screen.blit(font.render(f"Lives: {lives}", True, (255, 200, 80)), (10, 45))

    if lives <= 0:
        msg = font.render(f"Game Over! Final Score: {score}", True, (255, 80, 80))
        screen.blit(msg, (W//2 - msg.get_width()//2, H//2))
        pygame.display.flip()
        pygame.time.wait(3000)
        break

    pygame.display.flip()

cap.release()
pygame.quit()