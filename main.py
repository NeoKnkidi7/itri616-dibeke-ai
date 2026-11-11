import pygame
import torch
from game.game_logic import DibekeGame
from ai.dqn_agent import DQNAgent

pygame.init()
WIDTH, HEIGHT = 800, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Dibeke AI Game")
clock = pygame.time.Clock()

game = DibekeGame()

# Use the SAME state as training
state = game.get_state()
state_size = len(state)
print("State size from game.get_state():", state_size)

action_size = 5
agent = DQNAgent(state_size, action_size)
try:
    agent.load("saved_model/dqn.pth")
    print("Model loaded")
except Exception as e:
    print("Load failed:", e)
    exit()
agent.epsilon = 0

running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
    state = game.get_state()
    action = agent.act(state)
    _, reward, done = game.step(action)
    if done:
        print("AI WON!" if game.reached_goal() else "AI LOST!")
        pygame.time.delay(1000)
        game.reset()
    screen.fill((30, 30, 30))
    pygame.draw.circle(screen, (0, 255, 0), game.goal, 20)
    pygame.draw.circle(screen, (0, 0, 255), (int(game.player.position[0]), int(game.player.position[1])), 15)
    for d in game.defenders:
        pygame.draw.circle(screen, (255, 0, 0), (int(d.position[0]), int(d.position[1])), 15)
    pygame.draw.circle(screen, (255, 255, 0), (int(game.roller.position[0]), int(game.roller.position[1])), 15)
    pygame.display.update()
    clock.tick(20)
pygame.quit()
