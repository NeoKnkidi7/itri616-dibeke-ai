import random
import numpy as np
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim


# -------------------------
# Neural Network Model
# -------------------------
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, action_size)
        )

    def forward(self, x):
        return self.model(x)


# -------------------------
# DQN AGENT
# -------------------------
class DQNAgent:
    def __init__(self, state_size, action_size):

        self.state_size = state_size
        self.action_size = action_size

        self.gamma = 0.99
        self.lr = 0.0005

        self.epsilon = 1.0
    self.epsilon_min = 0.01
    self.epsilon_decay = 0.995
        self.batch_size = 64

        self.device = torch.device("cpu")

        # Experience Replay
        self.memory = deque(maxlen=10000)

        # Main Network
        self.model = DQN(
            state_size,
            action_size
        ).to(self.device)

        # Target Network
        self.target_model = DQN(
            state_size,
            action_size
        ).to(self.device)

        self.update_target_network()

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.lr
        )

        self.loss_fn = nn.MSELoss()

    # -------------------------
    # Sync target network
    # -------------------------
    def update_target_network(self):
        self.target_model.load_state_dict(
            self.model.state_dict()
        )

    # -------------------------
    # Choose action
    # -------------------------
    def act(self, state):

        if random.random() < self.epsilon:
            return random.randint(
                0,
                self.action_size - 1
            )

        state = torch.FloatTensor(
            state
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():
            q_values = self.model(state)

        return torch.argmax(q_values).item()

    # -------------------------
    # Store memory
    # -------------------------
    def remember(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):
        self.memory.append(
            (
                state,
                action,
                reward,
                next_state,
                done
            )
        )

    # -------------------------
    # Train from memory
    # -------------------------
    def train(self):

        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(
            self.memory,
            self.batch_size
        )

        states = []
        targets = []

        for (
            state,
            action,
            reward,
            next_state,
            done
        ) in batch:

            state_tensor = torch.FloatTensor(
                state
            ).unsqueeze(0).to(self.device)

            next_state_tensor = torch.FloatTensor(
                next_state
            ).unsqueeze(0).to(self.device)

            current_q = self.model(
                state_tensor
            )

            target_q = current_q.clone().detach()

            if done:
                target = reward
            else:
                next_q = self.target_model(
                    next_state_tensor
                )

                target = reward + (
                    self.gamma *
                    torch.max(next_q).item()
                )

            target_q[0][action] = target

            states.append(
                state_tensor.squeeze(0)
            )

            targets.append(
                target_q.squeeze(0)
            )

        states = torch.stack(states)
        targets = torch.stack(targets)

        predictions = self.model(states)

        loss = self.loss_fn(
            predictions,
            targets
        )

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Epsilon decay
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    # -------------------------
    # Save model
    # -------------------------
    def save(
        self,
        path="saved_model/dqn.pth"
    ):
        torch.save(
            self.model.state_dict(),
            path
        )

    # -------------------------
    # Load model
    # -------------------------
    def load(
        self,
        path="saved_model/dqn.pth"
    ):
        self.model.load_state_dict(
            torch.load(path)
        )

        self.model.eval()