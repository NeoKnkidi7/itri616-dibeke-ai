from game.board import Board
from game.player import Player
from game.defender import Defender
from game.roller import Roller
from game.game_logic import DibekeGame

from ai.dqn_agent import DQNAgent


def encode_state(game):
    state = []

    # player position
    state.extend(game.player.position)

    # defenders
    for d in game.defenders:
        state.extend(d.position)

    # roller position
    state.extend(game.roller.position)

    return state


def train():

    game = DibekeGame()

    state_size = len(encode_state(game))
    action_size = 5  # up, down, left, right, stay

    agent = DQNAgent(
        state_size,
        action_size
    )

    # Increased training
    episodes = 10000

    wins = 0

    for ep in range(episodes):

        # reset game FIRST
        game.reset()

        state = encode_state(game)

        done = False

        while not done:

            # choose action
            action = agent.act(state)

            # perform action
            _, reward, done = game.step(action)

            # next state
            next_state = encode_state(game)

            # store memory
            agent.remember(
                state,
                action,
                reward,
                next_state,
                done
            )

            # train from memory
            agent.train()

            # move to next state
            state = next_state

        # count wins
        if game.reached_goal():
            wins += 1

        # update target network
        if ep % 100 == 0:
            agent.update_target_network()

        # progress log
        if ep % 100 == 0:
            print(
                f"Episode {ep}/{episodes} | "
                f"Wins: {wins} | "
                f"Win Rate: {wins/(ep+1)*100:.2f}%"
            )

    # save trained model
    agent.save()

    print("Training complete!")


if __name__ == "__main__":
    train()