import pygame
import random
from game.game_logic import DibekeGame
from ai.dqn_agent import DQNAgent

g = DibekeGame()
agent = DQNAgent(len(g.get_state()), 5)
agent.load('saved_model/dqn.pth')
agent.epsilon = 0

g.reset()
for step in range(200):
    state = g.get_state()
    action = agent.act(state)
    _, reward, done = g.step(action)
    print(f"Step {step:3d}: action {action}, pos {g.player.position}, reward {reward:6.2f}, done {done}")
    if done:
        break
