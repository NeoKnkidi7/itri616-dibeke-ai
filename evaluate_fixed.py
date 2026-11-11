import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from game.game_logic import DibekeGame
from ai.dqn_agent import DQNAgent

def evaluate_policy(agent, env, episodes=50, max_steps=300):
    successes = 0
    total_reward = 0.0
    total_steps = 0
    for _ in range(episodes):
        env.reset()
        ep_reward = 0.0
        steps = 0
        done = False
        while not done and steps < max_steps:
            state = env.get_state()
            action = agent.act(state)
            _, reward, done = env.step(action)
            ep_reward += reward
            steps += 1
        if ep_reward > 0:
            successes += 1
        total_reward += ep_reward
        total_steps += steps
    return {
        'success_rate': successes / episodes,
        'avg_reward': total_reward / episodes,
        'avg_steps': total_steps / episodes
    }

class RandomAgent:
    def act(self, state):
        return np.random.randint(0, 5)

if __name__ == "__main__":
    env = DibekeGame()
    state_size = len(env.get_state())
    agent = DQNAgent(state_size, action_size=5)
    agent.load("saved_model/dqn.pth")
    print("Model loaded")
    dqn_res = evaluate_policy(agent, env, episodes=50)
    rand_res = evaluate_policy(RandomAgent(), env, episodes=50)
    print("\\n" + "="*50)
    print(f"DQN   - Success: {dqn_res['success_rate']*100:.2f}%  Reward: {dqn_res['avg_reward']:.2f}  Steps: {dqn_res['avg_steps']:.2f}")
    print(f"Random- Success: {rand_res['success_rate']*100:.2f}%  Reward: {rand_res['avg_reward']:.2f}  Steps: {rand_res['avg_steps']:.2f}")
    improvement = ((dqn_res['success_rate'] - rand_res['success_rate']) / max(rand_res['success_rate'], 0.001)) * 100
    print(f"Improvement: +{improvement:.2f}%")
    print("="*50)
    with open('evaluation_results.txt', 'w') as f:
        f.write(f"DQN Success Rate: {dqn_res['success_rate']*100:.2f}%\\n")
        f.write(f"Random Success Rate: {rand_res['success_rate']*100:.2f}%\\n")
        f.write(f"Improvement: +{improvement:.2f}%\\n")
