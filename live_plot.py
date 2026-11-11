import matplotlib.pyplot as plt

scores = []

plt.ion()

def update_plot(score):
    scores.append(score)

    plt.clf()
    plt.plot(scores)
    plt.title("DQN Training Progress")
    plt.xlabel("Episode")
    plt.ylabel("Reward")

    plt.pause(0.01)