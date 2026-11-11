import random

class Defender:
    def __init__(self, position):
        self.position = position

    def update(self):

        # random movement (makes environment dynamic)
        self.position[0] += random.choice([-5, 0, 5])
        self.position[1] += random.choice([-5, 0, 5])