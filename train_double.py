from game.game_logic import DibekeGame
from ai.dqn_agent_double import DoubleDQNAgent
import numpy as np

game = DibekeGame()
state_size = len(game.get_state())
agent = DoubleDQNAgent(state_size, 5)

EPISODES = 1500
for ep in range(EPISODES):
    state = np.array(game.reset())
    total_reward = 0
    for _ in range(200):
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