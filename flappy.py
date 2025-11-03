import asyncio
import sys
import os
import pygame
from stable_baselines3 import PPO
import numpy as np
from pygame.locals import K_ESCAPE, K_SPACE, K_UP, KEYDOWN, QUIT

from entities import (
    Background,
    Floor,
    GameOver,
    Pipes,
    Player,
    PlayerMode,
    Score,
    WelcomeMessage,
)
from utils import GameConfig, Images, Sounds, Window


class Flappy:
    def __init__(self):
        try:
            self.model = PPO.load("ppo_flappy", device="cpu")
            self.use_ai = True
        except Exception as e:
            self.model = None
            self.use_ai = False

        pygame.init()

        try:
            pygame.mixer.init()
        except pygame.error as e:
            os.environ["SDL_AUDIODRIVER"] = "dummy"
            try:
                pygame.mixer.init()
            except Exception as e2:
                print("Error:", e2)

        pygame.display.set_caption("Flappy Bird")
        window = Window(288, 512)
        screen = pygame.display.set_mode((window.width, window.height))
        images = Images()

        self.config = GameConfig(
            screen=screen,
            clock=pygame.time.Clock(),
            fps=30,
            window=window,
            images=images,
            sounds=Sounds(),
        )

    async def start(self):
        while True:
            self.background = Background(self.config)
            self.floor = Floor(self.config)
            self.player = Player(self.config)
            self.welcome_message = WelcomeMessage(self.config)
            self.game_over_message = GameOver(self.config)
            self.pipes = Pipes(self.config)
            self.score = Score(self.config)
            # await self.splash()
            await self.play()
            await self.game_over()

    async def splash(self):
        self.player.set_mode(PlayerMode.SHM)

        while True:
            for event in pygame.event.get():
                self.check_quit_event(event)
                if self.is_tap_event(event):
                    return

            self.background.tick()
            self.floor.tick()
            self.player.tick()
            self.welcome_message.tick()

            pygame.display.update()
            await asyncio.sleep(0)
            self.config.tick()

    def check_quit_event(self, event):
        if event.type == QUIT or (
            event.type == KEYDOWN and event.key == K_ESCAPE
        ):
            pygame.quit()
            sys.exit()

    def is_tap_event(self, event):
        m_left, _, _ = pygame.mouse.get_pressed()
        space_or_up = event.type == KEYDOWN and (
            event.key == K_SPACE or event.key == K_UP
        )
        screen_tap = event.type == pygame.FINGERDOWN
        return m_left or space_or_up or screen_tap

    async def play(self):
        self.score.reset()
        self.player.set_mode(PlayerMode.NORMAL)

        while True:
            if self.player.collided(self.pipes, self.floor):
                return

            for i, pipe in enumerate(self.pipes.upper):
                if self.player.crossed(pipe):
                    self.score.add()

            tapped = False
            for event in pygame.event.get():
                self.check_quit_event(event)
                if self.is_tap_event(event):
                    tapped = True

            if self.use_ai and self.model is not None:
                obs = self._build_obs_from_game()
                action, _ = self.model.predict(obs, deterministic=True)
                if int(action) == 1:
                    self.player.flap()
            else:
                if tapped:
                    self.player.flap()

            self.background.tick()
            self.floor.tick()
            self.pipes.tick()
            self.score.tick()
            self.player.tick()

            pygame.display.update()
            await asyncio.sleep(0)
            self.config.tick()

    async def game_over(self):
        self.player.set_mode(PlayerMode.CRASH)
        self.pipes.stop()
        self.floor.stop()

        while True:
            for event in pygame.event.get():
                self.check_quit_event(event)
                if self.is_tap_event(event):
                    if self.player.y + self.player.h >= self.floor.y - 1:
                        return

            self.background.tick()
            self.floor.tick()
            self.pipes.tick()
            self.score.tick()
            self.player.tick()
            self.game_over_message.tick()

            self.config.tick()
            pygame.display.update()
            await asyncio.sleep(0)

    def _build_obs_from_game(self):
        SCREEN_WIDTH = 288
        SCREEN_HEIGHT = 512
        BIRD_X = 50
        MAX_VEL = 10.0
        PIPE_WIDTH = 80

        bird_y = getattr(self.player, "y", 0)
        bird_vel = getattr(self.player, "vel", None)
        if bird_vel is None:
            bird_vel = getattr(self.player, "vel_y", 0)
        if bird_vel is None:
            bird_vel = getattr(self.player, "vy", 0)

        chosen_upper = None
        chosen_lower = None
        for u, l in zip(self.pipes.upper, self.pipes.lower):
            if (getattr(u, "x", 0) + getattr(u, "w", PIPE_WIDTH)) > BIRD_X:
                chosen_upper = u
                chosen_lower = l
                break
        if chosen_upper is None:
            chosen_upper = self.pipes.upper[0]
            chosen_lower = self.pipes.lower[0]

        dist = (getattr(chosen_upper, "x", 0) - BIRD_X) / SCREEN_WIDTH
        dist = np.clip(dist, 0.0, 1.0)

        bird_y_n = bird_y / SCREEN_HEIGHT
        bird_vel_n = np.clip(bird_vel / MAX_VEL, -1.0, 1.0)
        bird_vel_n = (bird_vel_n + 1.0) / 2.0

        if hasattr(chosen_upper, "top_h"):
            pipe_top_n = chosen_upper.top_h / SCREEN_HEIGHT
        elif hasattr(chosen_upper, "h") and hasattr(chosen_upper, "y"):
            pipe_top_n = (chosen_upper.y + chosen_upper.h) / SCREEN_HEIGHT
        else:
            pipe_top_n = 0.0

        if hasattr(chosen_lower, "bottom_y"):
            pipe_bottom_n = chosen_lower.bottom_y / SCREEN_HEIGHT
        elif hasattr(chosen_lower, "y"):
            pipe_bottom_n = chosen_lower.y / SCREEN_HEIGHT
        else:
            pipe_bottom_n = 1.0

        obs = np.array([bird_y_n, bird_vel_n, dist, pipe_top_n, pipe_bottom_n], dtype=np.float32)
        return obs
