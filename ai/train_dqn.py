from game.game_logic import DibekeGame
from ai.dqn_agent import DQNAgent


# =========================
# STATE ENCODING
# =========================
def encode_state(game):

    WIDTH = 800
    HEIGHT = 600

    state = []

    # Player position
    state.extend([
        game.player.position[0] / WIDTH,
        game.player.position[1] / HEIGHT
    ])

    # Defenders
    for d in game.defenders:
        state.extend([
            d.position[0] / WIDTH,
            d.position[1] / HEIGHT
        ])

    # Roller
    state.extend([
        game.roller.position[0] / WIDTH,
        game.roller.position[1] / HEIGHT
    ])

    return state


# =========================
# TRAINING
# =========================
def train():

    game = DibekeGame()

    state_size = len(encode_state(game))
    action_size = 5

    agent = DQNAgent(
        state_size,
        action_size
    )

    episodes = 2000
    wins = 0

    print("Training started...")

    for ep in range(episodes):

        game.reset()

        state = encode_state(game)
        done = False

        while not done:

            action = agent.act(state)

            _, reward, done = game.step(action)

            next_state = encode_state(game)

            agent.remember(
                state,
                action,
                reward,
                next_state,
                done
            )

            agent.train()

            state = next_state

        # Count wins
        if game.reached_goal():
            wins += 1

        # Update target network
        if ep % 20 == 0:
            agent.update_target_network()

        # Logging
        if ep % 100 == 0 and ep > 0:

            win_rate = (
                wins / (ep + 1)
            ) * 100

            print(
                f"Episode {ep}/{episodes} | "
                f"Wins: {wins} | "
                f"Win Rate: {win_rate:.2f}%"
            )

    # FORCE SAVE MODEL
    print("\nSaving trained model...")

    agent.save(
        r"C:\Users\45979\Desktop\ITRI616_Dibeke_AI\saved_model\dqn.pth"
    )

    print("Training complete!")


if __name__ == "__main__":
    train()