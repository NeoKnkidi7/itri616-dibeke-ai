import pandas as pd
import matplotlib.pyplot as plt
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def plot_results():

    data = pd.read_csv(
        "experiments/training_results.csv"
    )

    plt.plot(
        data["Episode"],
        data["WinRate"]
    )

    plt.title(
        "Dibeke AI Learning Progress"
    )

    plt.xlabel(
        "Training Episodes"
    )

    plt.ylabel(
        "Win Rate (%)"
    )

    plt.grid(True)

    plt.show()


if __name__ == "__main__":
    plot_results()