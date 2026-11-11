import random

class DibekeGame:
    def __init__(self):
        self.width = 800
        self.height = 600
        self.goal = (750, 550)
        self.reset()

    def reset(self):
        self.player = Player()
        self.defenders = [
            Defender(200, 200),
            Defender(400, 300),
            Defender(600, 400)
        ]
        self.roller = Roller()
        return self.get_state()

    def step(self, action):
        reward = -0.1
        done = False

        old_x, old_y = self.player.position
        self.player.move(action)
        new_x, new_y = self.player.position

        old_dist = abs(old_x - self.goal[0]) + abs(old_y - self.goal[1])
        new_dist = abs(new_x - self.goal[0]) + abs(new_y - self.goal[1])

        if new_dist < old_dist:
            reward += 0.5
        else:
            reward -= 0.5

        if abs(new_y - self.goal[1]) < 150:
            old_x_dist = abs(old_x - self.goal[0])
            new_x_dist = abs(new_x - self.goal[0])
            if new_x_dist < old_x_dist:
                reward += 0.5

        if new_dist < 100:
            reward += 1.0
        if new_dist < 50:
            reward += 2.0

        # Medium penalty for being near defenders
        min_def_dist = min(abs(self.player.position[0] - d.position[0]) + abs(self.player.position[1] - d.position[1]) for d in self.defenders)
        if min_def_dist < 80:
            reward -= 0.5
        if min_def_dist < 40:
            reward -= 1.0

        # Roller distance penalty
        roller_dist = abs(self.player.position[0] - self.roller.position[0]) + abs(self.player.position[1] - self.roller.position[1])
        if roller_dist < 80:
            reward -= 0.5
        if roller_dist < 40:
            reward -= 1.0

        # Chase (slow)
        for d in self.defenders:
            d.update(self.player.position)
        self.roller.update(self.player.position)

        # Collisions
        for d in self.defenders:
            if self.player.collides(d):
                return self.get_state(), -100, True
        if self.player.collides(self.roller):
            return self.get_state(), -50, True

        if self.reached_goal():
            return self.get_state(), 100, True

        return self.get_state(), reward, done

    def reached_goal(self):
        px, py = self.player.position
        gx, gy = self.goal
        return abs(px - gx) < 20 and abs(py - gy) < 20

    def get_state(self):
        state = []
        state.extend([self.player.position[0] / self.width, self.player.position[1] / self.height])
        for d in self.defenders:
            state.extend([d.position[0] / self.width, d.position[1] / self.height])
        state.extend([self.roller.position[0] / self.width, self.roller.position[1] / self.height])
        state.extend([self.goal[0] / self.width, self.goal[1] / self.height])
        return state

class Player:
    def __init__(self):
        self.position = [50, 50]
    def move(self, action):
        x, y = self.position
        step = 10  # larger step for faster navigation
        if action == 0:
            y -= step
        elif action == 1:
            y += step
        elif action == 2:
            x -= step
        elif action == 3:
            x += step
        x = max(0, min(800, x))
        y = max(0, min(600, y))
        self.position = [x, y]
    def collides(self, obj):
        return abs(self.position[0] - obj.position[0]) < 20 and abs(self.position[1] - obj.position[1]) < 20

class Defender:
    def __init__(self, x, y):
        self.position = [x, y]
        self.speed = 3  # slow chase
    def update(self, player_pos):
        dx = player_pos[0] - self.position[0]
        dy = player_pos[1] - self.position[1]
        if abs(dx) > abs(dy):
            self.position[0] += self.speed * (1 if dx > 0 else -1)
        else:
            self.position[1] += self.speed * (1 if dy > 0 else -1)
        self.position[0] += random.choice([-2, 2])
        self.position[1] += random.choice([-2, 2])
        self.position[0] = max(0, min(800, self.position[0]))
        self.position[1] = max(0, min(600, self.position[1]))

class Roller:
    def __init__(self):
        self.position = [300, 300]
        self.speed = 5
    def update(self, player_pos):
        dx = player_pos[0] - self.position[0]
        dy = player_pos[1] - self.position[1]
        if abs(dx) > abs(dy):
            self.position[0] += self.speed * (1 if dx > 0 else -1)
        else:
            self.position[1] += self.speed * (1 if dy > 0 else -1)
        self.position[0] += random.choice([-3, 3])
        self.position[1] += random.choice([-3, 3])
        self.position[0] = max(0, min(800, self.position[0]))
        self.position[1] = max(0, min(600, self.position[1]))