import random
random.seed(42)
from game.game_logic import DibekeGame
from ai.dqn_agent import DQNAgent

g = DibekeGame()
agent = DQNAgent(len(g.get_state()), 5)
agent.load('saved_model/dqn.pth')
agent.epsilon = 0

wins = 0
for ep in range(50):
    g.reset()
    for step in range(200):
        state = g.get_state()
        action = agent.act(state)
        _, reward, done = g.step(action)
        if done:
            if reward > 0:
                wins += 1
            break
print(f"Win rate: {wins/50*100:.1f}%")
