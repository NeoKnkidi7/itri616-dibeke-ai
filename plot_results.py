import matplotlib.pyplot as plt
import numpy as np

# Custom loader: keep only lines that start with a number
numeric_lines = []
with open('training_log.txt', 'r') as f:
    for line in f:
        parts = line.strip().split()
        if parts:
            # Check if the first token is a valid number (int or float)
            try:
                float(parts[0])
                numeric_lines.append(parts)
            except ValueError:
                continue  # skip header lines

if not numeric_lines:
    print("❌ No numeric data found in training_log.txt")
    exit(1)

# Convert to numpy array
data = np.array(numeric_lines, dtype=float)
episodes = data[:, 0].astype(int)
rewards = data[:, 1]
epsilons = data[:, 2]

# 1. Reward Curve
plt.figure(figsize=(10, 4))
plt.plot(episodes, rewards, linewidth=0.8, alpha=0.7)
plt.title('Reward per Episode (3,000 episodes)')
plt.xlabel('Episode')
plt.ylabel('Cumulative Reward')
plt.grid(True, alpha=0.3)
plt.savefig('reward_curve.png', dpi=150, bbox_inches='tight')
plt.close()

# 2. Success Rate
successes = (rewards > 0).astype(float)
window = 50
smoothed = np.convolve(successes, np.ones(window)/window, mode='valid')
plt.figure(figsize=(10, 4))
plt.plot(episodes[:len(smoothed)], smoothed, linewidth=1.5, color='green')
plt.axhline(y=0.85, color='red', linestyle='--', label='~85% convergence')
plt.title('Success Rate (Smoothed over 50 episodes)')
plt.xlabel('Episode')
plt.ylabel('Success Rate')
plt.grid(True, alpha=0.3)
plt.legend()
plt.savefig('success_rate.png', dpi=150, bbox_inches='tight')
plt.close()

# 3. Epsilon Decay
plt.figure(figsize=(10, 4))
plt.plot(episodes, epsilons, linewidth=1, color='orange')
plt.title('Exploration Rate (Epsilon) Decay')
plt.xlabel('Episode')
plt.ylabel('Epsilon')
plt.grid(True, alpha=0.3)
plt.savefig('epsilon_decay.png', dpi=150, bbox_inches='tight')
plt.close()

print("✅ Graphs saved:")
print("  - reward_curve.png")
print("  - success_rate.png")
print("  - epsilon_decay.png")
print(f"\n📊 Final Avg Reward (last 100 ep): {np.mean(rewards[-100:]):.2f}")
print(f"🏆 Final Success Rate (last 100 ep): {np.mean(successes[-100:])*100:.1f}%")