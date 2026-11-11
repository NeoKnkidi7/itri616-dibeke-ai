import pygame
import time
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from game.game_logic import DibekeGame
from interface.gui import DibekeGUI
from ai.dqn_agent import DQNAgent

# ========== SAME ENCODING AS TRAINING (12 features) ==========
def encode_state(game):
    state = []
    state.append(game.player.position[0] / game.width)
    state.append(game.player.position[1] / game.height)
    for d in game.defenders:
        state.append(d.position[0] / game.width)
        state.append(d.position[1] / game.height)
    state.append(game.roller.position[0] / game.width)
    state.append(game.roller.position[1] / game.height)
    state.append(game.goal[0] / game.width)
    state.append(game.goal[1] / game.height)
    return state
# ============================================================

def human_vs_ai():
    pygame.init()
    game = DibekeGame()
    gui = DibekeGUI()
    game.reset()

    agent = DQNAgent(state_size=12, action_size=5)
    if os.path.exists("saved_model/dqn.pth"):
        agent.load("saved_model/dqn.pth")
        agent.epsilon = 0
    else:
        print("No model found")
        return

    running = True
    player_turn = True
    clock = pygame.time.Clock()

    while running:
        gui.draw_board(game.player, game.defenders, game.roller, game.goal)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if player_turn and event.type == pygame.KEYDOWN:
                action = None
                if event.key == pygame.K_UP: action = 0
                elif event.key == pygame.K_DOWN: action = 1
                elif event.key == pygame.K_LEFT: action = 2
                elif event.key == pygame.K_RIGHT: action = 3
                elif event.key == pygame.K_SPACE: action = 4
                if action is not None:
                    _, _, done = game.step(action)
                    player_turn = False
                    if done:
                        if game.reached_goal():
                            gui.show_message("You Win!")
                        else:
                            gui.show_message("You Lost!")
                        time.sleep(3)
                        running = False

        # AI turn
        if not player_turn and running:
            pygame.time.delay(300)
            state = encode_state(game)
            ai_action = agent.act(state)
            _, _, done = game.step(ai_action)
            player_turn = True
            if done:
                if game.reached_goal():
                    gui.show_message("AI Wins!")
                else:
                    gui.show_message("AI Lost!")
                time.sleep(3)
                running = False

        clock.tick(30)

    pygame.quit()

if __name__ == "__main__":
    human_vs_ai()
