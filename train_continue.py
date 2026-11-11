from game.game_logic import DibekeGame
from ai.dqn_agent import DQNAgent
import numpy as np

game = DibekeGame()
agent = DQNAgent(len(game.get_state()), 5)

# Load the current model
agent.load("saved_model/dqn.pth")

# Lower epsilon to encourage more exploitation, but keep some exploration
agent.epsilon = 0.1
agent.epsilon_min = 0.05
agent.epsilon_decay = 0.9999  # slower decay

EPISODES = 1000
for ep in range(EPISODES):
    state = np.array(game.reset())
    total_reward = 0
    for _ in range(300):
        action = agent.act(state)
        next_state, reward, done = game.step(action)
        next_state = np.array(next_state)
        agent.remember(state, action, reward, next_state, done)
        agent.train()
        state = next_state
        total_reward += reward
        if done:
            break
    if ep % 50 == 0:
        agent.update_target_network()
    print(ep, total_reward, agent.epsilon)
    if ep % 200 == 0:
        agent.save()