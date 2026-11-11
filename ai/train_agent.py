import csv
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from game.game_logic import DibekeGame
from ai.q_learning_agent import (
    QLearningAgent
)


def train_agent():

    episodes = 5000

    game = DibekeGame()

    agent = QLearningAgent()

    results = []

    total_wins = 0

    for episode in range(
            episodes):

        state = game.reset()

        done = False

        episode_reward = 0

        while not done:

            action = (
                agent.choose_action(
                    state
                )
            )

            next_state, reward, done = (
                game.step(action)
            )

            agent.update_q_table(
                state,
                action,
                reward,
                next_state
            )

            state = next_state

            episode_reward += reward

        if game.reached_goal():
            total_wins += 1

        agent.decay_epsilon()

        win_rate = (
            total_wins
            / (episode + 1)
        ) * 100

        results.append([
            episode + 1,
            total_wins,
            win_rate,
            episode_reward
        ])

        if (
                episode + 1
        ) % 100 == 0:

            print(
                f"Episode "
                f"{episode+1}/5000 "
                f"| Wins: "
                f"{total_wins} "
                f"| Win Rate: "
                f"{win_rate:.2f}%"
            )

    agent.save_model()

    save_training_results(
        results
    )

    print(
        "\nTraining Complete!"
    )


def save_training_results(
        results):

    with open(
            "experiments/"
            "training_results.csv",
            mode="w",
            newline=""
    ) as file:

        writer = csv.writer(
            file
        )

        writer.writerow([
            "Episode",
            "Wins",
            "WinRate",
            "Reward"
        ])

        writer.writerows(
            results
        )


if __name__ == "__main__":
    train_agent()