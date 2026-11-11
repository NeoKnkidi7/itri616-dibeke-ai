import sys
import os
import numpy as np
import torch
import pygame
from game.game_logic import DibekeGame
from ai.dqn_agent import DQNAgent

WIDTH, HEIGHT = 800, 600

def encode_state(game):
    state = []
    state.append(game.player.position[0] / WIDTH)
    state.append(game.player.position[1] / HEIGHT)
    for d in game.defenders[:2]:
        state.append(d.position[0] / WIDTH)
        state.append(d.position[1] / HEIGHT)
    state.append(game.roller.position[0] / WIDTH)
    state.append(game.roller.position[1] / HEIGHT)
    state.append(game.goal[0] / WIDTH)
    state.append(game.goal[1] / HEIGHT)
    return state

def train(episodes=1000, max_steps=50):
    env = DibekeGame()
    # Force only 2 defenders
    env.defenders = env.defenders[:2]
    original_reset = env.reset
    def new_reset():
        original_reset()
        env.defenders = env.defenders[:2]
    env.reset = new_reset

    state_size = len(encode_state(env))
    action_size = 5
    agent = DQNAgent(state_size, action_size)

    print(f"Training for {episodes} episodes...")
    wins = 0
    for ep in range(episodes):
        env.reset()
        state = encode_state(env)
        done = False
        total_reward = 0
        steps = 0
        while not done and steps < max_steps:
            action = agent.act(state)
            next_state, reward, done = env.step(action)
            agent.remember(state, action, reward, encode_state(env), done)
            state = encode_state(env)
            total_reward += reward
            steps += 1
            if steps % 10 == 0:
                agent.train()
        if done and env.reached_goal():
            wins += 1
        # Decay epsilon
        if agent.epsilon > agent.epsilon_min:
            agent.epsilon *= agent.epsilon_decay
        if ep % 100 == 0:
            print(f"Episode {ep}, Epsilon {agent.epsilon:.3f}, Win rate so far: {wins/(ep+1):.2%}")

    # Save the model
    agent.save("saved_model/dqn.pth")
    print(f"Training complete. Final win rate: {wins/episodes:.2%}")

if __name__ == "__main__":
    train()