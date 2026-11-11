from game.board import Board
from game.player import Player
from game.defender import Defender
from game.roller import Roller


class DibekeGame:
    def __init__(self):
        self.board_size = 7

        self.board = Board(self.board_size)
        self.player = Player()

        self.defenders = [
            Defender(2, 3),
            Defender(4, 1),
            Defender(4, 5)
        ]

        self.roller = Roller()

        self.max_steps = 50
        self.steps = 0

    def reset(self):
        self.player.reset()

        for defender in self.defenders:
            defender.reset()

        self.steps = 0

        return self.get_state()
   
   def get_state(self):
    state = []

    state.extend(self.player.position)

    for defender in self.defenders:
        state.extend(defender.position)

    state.extend(self.roller.position)

    state.extend(self.board.goal_position)

    return tuple([x / 7.0 for x in state])

        

    def is_caught(self):
        for defender in self.defenders:
            if defender.position == self.player.position:
                return True
        return False

    def reached_goal(self):
        return (
            self.player.position
            == self.board.goal_position
        )

    def calculate_reward(self):
    px, py = self.player.position
    gx, gy = self.board.goal_position

    new_distance = abs(gx - px) + abs(gy - py)

    if not hasattr(self, "prev_distance"):
        self.prev_distance = new_distance

    reward = -1

    reward += (self.prev_distance - new_distance)

    if self.reached_goal():
        reward = 100

    if self.is_caught():
        reward = -100

    if self.roller.is_danger_zone(self.player.position):
        reward -= 10

    self.prev_distance = new_distance

    return reward    

def step(self, action):
        self.steps += 1

        self.player.move(
            action,
            self.board_size
        )

        for defender in self.defenders:
            defender.move(
                self.player.position,
                self.board_size
            )

        reward = self.calculate_reward()

        done = (
            self.reached_goal()
            or self.is_caught()
            or self.steps >= self.max_steps
        )

        return (
            self.get_state(),
            reward,
            done
        )


    def render(self):
        self.board.display(
            self.player,
            self.defenders,
            self.roller
        )