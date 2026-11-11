import random
import pickle


class QLearningAgent:
    def __init__(self):

        self.learning_rate = 0.1
        self.discount_factor = 0.95

        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.min_epsilon = 0.01

        self.actions = [0, 1, 2, 3, 4]

        self.q_table = {}

    def get_q_value(self, state, action):
        return self.q_table.get(
            (state, action),
            0.0
        )

    def choose_action(self, state):

        if random.uniform(0, 1) < self.epsilon:
            return random.choice(
                self.actions
            )

        q_values = [
            self.get_q_value(
                state,
                action
            )
            for action in self.actions
        ]

        max_q = max(q_values)

        best_actions = [
            action
            for action, q in zip(
                self.actions,
                q_values
            )
            if q == max_q
        ]

        return random.choice(
            best_actions
        )

    def update_q_table(
            self,
            state,
            action,
            reward,
            next_state):

        current_q = self.get_q_value(
            state,
            action
        )

        future_q = max([
            self.get_q_value(
                next_state,
                a
            )
            for a in self.actions
        ])

        new_q = current_q + (
            self.learning_rate
            * (
                reward
                + self.discount_factor
                * future_q
                - current_q
            )
        )

        self.q_table[
            (state, action)
        ] = new_q

    def decay_epsilon(self):

        self.epsilon = max(
            self.min_epsilon,
            self.epsilon
            * self.epsilon_decay
        )

    def save_model(
            self,
            filename="saved_model/qtable.pkl"):

        with open(
                filename,
                "wb") as file:
            pickle.dump(
                self.q_table,
                file
            )

    def load_model(
            self,
            filename="saved_model/qtable.pkl"):

        try:
            with open(
                    filename,
                    "rb") as file:

                self.q_table = (
                    pickle.load(file)
                )

            print(
                "Q-table loaded successfully."
            )

        except FileNotFoundError:
            print(
                "No saved model found."
            )