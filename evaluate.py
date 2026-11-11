import torch
import numpy as np
import sys
import os

# Add the project root to sys.path if needed
sys.path.insert(0, os.path.dirname(__file__))

from game.game_logic import DibekeGame
from ai.dqn_agent import DQNAgent

def evaluate_policy(agent, env, episodes=100, max_steps=50, epsilon=0.0):
    successes = 0
    total_reward = 0.0
    total_steps = 0
    
    for ep in range(episodes):
        state = env.reset()
        done = False
        ep_reward = 0.0
        steps = 0
        
        while not done and steps < max_steps:
            # Try with and without epsilon keyword
            try:
                action = agent.act(state, epsilon=epsilon)
            except TypeError:
                # If act doesn't accept epsilon, assume it's set internally
                action = agent.act(state)
            next_state, reward, done = env.step(action)
            state = next_state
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
    def __init__(self, action_size=5):
        self.action_size = action_size
    def act(self, state):
        return np.random.randint(0, self.action_size)

if __name__ == "__main__":
    env = DibekeGame()
    action_size = 5
    
    print("Loading trained DQN agent...")
    dqn_agent = DQNAgent(state_size=12, action_size=action_size)
    
    # Try multiple possible loading methods
    loaded = False
    for method_name in ['load_model', 'load', 'restore', 'load_state_dict']:
        if hasattr(dqn_agent, method_name):
            try:
                getattr(dqn_agent, method_name)('saved_model/dqn.pth')
                loaded = True
                print(f"   ✅ Loaded using {method_name}")
                break
            except Exception as e:
                print(f"   ⚠️ {method_name} failed: {e}")
    if not loaded:
        print("   ⚠️ Could not load model. Proceeding with untrained agent.")
    
    print("\nEvaluating DQN (greedy)...")
    dqn_results = evaluate_policy(dqn_agent, env, episodes=50, epsilon=0.0)  # use 50 for speed
    
    print("Evaluating Random...")
    random_agent = RandomAgent(action_size)
    random_results = evaluate_policy(random_agent, env, episodes=50, epsilon=0.0)
    
    print("\n" + "="*50)
    print("RESULTS (50 episodes)")
    print("="*50)
    print(f"DQN   - Success: {dqn_results['success_rate']*100:.2f}%  Reward: {dqn_results['avg_reward']:.2f}  Steps: {dqn_results['avg_steps']:.2f}")
    print(f"Random- Success: {random_results['success_rate']*100:.2f}%  Reward: {random_results['avg_reward']:.2f}  Steps: {random_results['avg_steps']:.2f}")
    improvement = ((dqn_results['success_rate'] - random_results['success_rate']) / max(random_results['success_rate'], 0.001)) * 100
    print(f"Improvement: +{improvement:.2f}%")
    print("="*50)