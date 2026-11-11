import pygame

class DibekeGUI:
    def __init__(self, width=800, height=600):
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Dibeke Game")

    def draw_board(self, player, defenders, roller, goal):
        self.screen.fill((30, 30, 30))
        # Goal
        pygame.draw.circle(self.screen, (0, 255, 0), goal, 20)
        # Player
        pygame.draw.circle(self.screen, (0, 0, 255), (int(player.position[0]), int(player.position[1])), 15)
        # Defenders
        for d in defenders:
            pygame.draw.circle(self.screen, (255, 0, 0), (int(d.position[0]), int(d.position[1])), 15)
        # Roller
        pygame.draw.circle(self.screen, (255, 255, 0), (int(roller.position[0]), int(roller.position[1])), 15)
        pygame.display.update()

    def show_message(self, text):
        font = pygame.font.Font(None, 36)
        msg = font.render(text, True, (255, 255, 255))
        self.screen.blit(msg, (self.width//2 - msg.get_width()//2, self.height//2 - msg.get_height()//2))
        pygame.display.update()
