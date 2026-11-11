import numpy as np
from game.game_logic import DibekeGame
from ai.dqn_agent import DQNAgent

env = DibekeGame()
agent = DQNAgent(12, 5)

# Try to load using your actual method name (find it from earlier)
try:
    agent.load_model('saved_model/dqn.pth')  # change if different
    print("Model loaded OK")
except AttributeError:
    print("No 'load_model' method. Trying 'load'...")
    try:
        agent.load('saved_model/dqn.pth')
        print("Model loaded via 'load'")
    except:
        print("Could not load. Exiting.")
        exit()

# Reset and run 10 steps, print actions
state = env.reset()
for i in range(10):
    action = agent.act(state)  # assume epsilon=0 internally
    print(f"Step {i}: action {action}")
    state, reward, done = env.step(action)
    if done:
        break