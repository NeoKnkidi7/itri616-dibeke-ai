import os
import glob
from game.game_logic import DibekeGame
from ai.dqn_agent import DQNAgent
import numpy as np

def evaluate_model(path):
    game = DibekeGame()
    agent = DQNAgent(len(game.get_state()), 5)
    agent.load(path)
    agent.epsilon = 0
    wins = 0
    for ep in range(100):
        game.reset()
        done = False
        for _ in range(300):
            state = game.get_state()
            action = agent.act(state)
            _, reward, done = game.step(action)
            if done:
                if reward > 0:
                    wins += 1
                break
    return wins / 100.0

best_win = -1
best_file = None
for f in glob.glob("saved_model/*.pth"):
    if f.endswith("dqn.pth"):
        continue  # skip the final one (might be bad)
    win = evaluate_model(f)
    print(f"{f}: {win*100:.1f}%")
    if win > best_win:
        best_win = win
        best_file = f

if best_file:
    print(f"\nBest checkpoint: {best_file} with {best_win*100:.1f}% win rate")
    print(f"Copying to saved_model/dqn.pth")
    import shutil
    shutil.copy(best_file, "saved_model/dqn.pth")
else:
    print("No checkpoints found.")