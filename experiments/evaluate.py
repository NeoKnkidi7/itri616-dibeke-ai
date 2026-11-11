import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from game.game_logic import DibekeGame
from ai.q_learning_agent import QLearningAgent


def evaluate_agent(episodes=100):

    game = DibekeGame()
    agent = QLearningAgent()
    agent.load_model()

    wins = 0

    for _ in range(episodes):

        state = game.reset()
        done = False

        while not done:

            action = agent.choose_action(state)

            state, reward, done = game.step(action)

        if game.reached_goal():
            wins += 1

    win_rate = (wins / episodes) * 100

    print("\n=== EVALUATION RESULTS ===")
    print(f"Games Played: {episodes}")
    print(f"Wins: {wins}")
    print(f"Win Rate: {win_rate:.2f}%")

    return win_rate


if __name__ == "__main__":
    evaluate_agent()