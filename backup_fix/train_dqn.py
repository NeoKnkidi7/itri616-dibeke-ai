from live_plot import update_plot
from game.game_logic import DibekeGame
from ai.dqn_agent import DQNAgent
import numpy as np

EPISODES = 5000
SYNC_TARGET_EVERY = 50

game = DibekeGame()

state_size = len(game.get_state())
action_size = 5

agent = DQNAgent(state_size, action_size)

for episode in range(EPISODES):

    state = np.array(game.reset())
    total_reward = 0

    for step in range(100):

        action = agent.act(state)

        next_state, reward, done = game.step(action)

        next_state = np.array(next_state)

        agent.remember(state, action, reward, next_state, done)
        agent.train()

        state = next_state
        total_reward += reward
    update_plot(total_reward)

        if done:
            break

    if episode % SYNC_TARGET_EVERY == 0:
        agent.update_target_network()

    print(f"Episode {episode} | Reward: {total_reward} | Epsilon: {agent.epsilon:.3f}")

    if episode % 200 == 0:
        agent.save()