class Roller:
    def __init__(self):
        self.position = [3, 3]

    def is_danger_zone(self, player_position):
        px, py = player_position
        rx, ry = self.position

        distance = abs(px - rx) + abs(py - ry)

        return distance <= 1