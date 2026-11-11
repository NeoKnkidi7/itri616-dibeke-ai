class Player:
    def __init__(self, position):
        self.position = position

    def move(self, action):

        # smaller step size (prevents DQN overfitting)
        step = 5

        if action == 0:   # up
            self.position[1] -= step
        elif action == 1: # down
            self.position[1] += step
        elif action == 2: # left
            self.position[0] -= step
        elif action == 3: # right
            self.position[0] += step
        elif action == 4: # stay
            pass