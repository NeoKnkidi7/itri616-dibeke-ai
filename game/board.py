class Board:
    def __init__(self, size=7):
        self.size = size
        self.goal_position = [6, 6]

    def display(self, player, defenders, roller):
        board = [["." for _ in range(self.size)]
                 for _ in range(self.size)]

        px, py = player.position
        board[px][py] = "A"

        for defender in defenders:
            dx, dy = defender.position
            board[dx][dy] = "D"

        rx, ry = roller.position
        board[rx][ry] = "R"

        gx, gy = self.goal_position
        board[gx][gy] = "G"

        print("\n" + "=" * 30)

        for row in board:
            print(" ".join(row))

        print("=" * 30)