import numpy as np
import gym
from gym import spaces
import random

SCREEN_WIDTH = 288
SCREEN_HEIGHT = 512
GROUND_Y = SCREEN_HEIGHT - 50
BIRD_X = 50

PIPE_WIDTH = 80
GAP_SIZE = 120
PIPE_SPEED = 5

GRAVITY = 1
JUMP_V = -9
MAX_VEL = 10.0

class FlappyEnv(gym.Env):
    metadata = {"render.modes": []}

    def __init__(self):
        super().__init__()
        low = np.array([0.0, -MAX_VEL, 0.0, 0.0, 0.0], dtype=np.float32)
        high = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.action_space = spaces.Discrete(2)

        self.seed()
        self.reset()

    def seed(self, seed=None):
        random.seed(seed)
        np.random.seed(seed)

    def _spawn_pipe(self, x_offset=None):
        top_h = random.randint(50, SCREEN_HEIGHT - GAP_SIZE - 150)
        if x_offset is None:
            x = SCREEN_WIDTH + 10
        else:
            x = x_offset
        pipe = {"x": x, "top_h": top_h, "bottom_y": top_h + GAP_SIZE, "passed": False}
        return pipe

    def reset(self):
        self.bird_y = SCREEN_HEIGHT // 2
        self.bird_vel = 0.0

        self.pipes = []
        start_x = SCREEN_WIDTH + 50
        for i in range(2):
            self.pipes.append(self._spawn_pipe(x_offset=start_x + i * 200))

        self.t = 0
        self.score = 0
        self.done = False
        obs = self._get_obs()
        return obs

    def _get_next_pipe(self):
        upcoming = [p for p in self.pipes if p["x"] + PIPE_WIDTH > BIRD_X]
        if len(upcoming) == 0:
            return self.pipes[0]
        return upcoming[0]

    def _get_obs(self):
        pipe = self._get_next_pipe()
        dist = (pipe["x"] - BIRD_X) / SCREEN_WIDTH
        bird_y_n = self.bird_y / SCREEN_HEIGHT
        bird_vel_n = np.clip(self.bird_vel / MAX_VEL, -1.0, 1.0)
        pipe_top_n = pipe["top_h"] / SCREEN_HEIGHT
        pipe_bottom_n = pipe["bottom_y"] / SCREEN_HEIGHT
        obs = np.array([bird_y_n, (bird_vel_n+1)/2.0, np.clip(dist, 0.0, 1.0), pipe_top_n, pipe_bottom_n], dtype=np.float32)
        return obs

    def _is_collision(self):
        if self.bird_y <= 0 or self.bird_y + 12 >= GROUND_Y:
            return True
        bird_rect = (BIRD_X, self.bird_y, 34, 24)
        for p in self.pipes:
            top_rect = (p["x"], 0, PIPE_WIDTH, p["top_h"])
            bot_rect = (p["x"], p["bottom_y"], PIPE_WIDTH, SCREEN_HEIGHT - p["bottom_y"])
            if self._rect_overlap(bird_rect, top_rect) or self._rect_overlap(bird_rect, bot_rect):
                return True
        return False

    @staticmethod
    def _rect_overlap(a, b):
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        return (ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by)

    def step(self, action):
        assert self.action_space.contains(action)
        reward = 0.0
        self.t += 1

        if action == 1:
            self.bird_vel = JUMP_V

        self.bird_vel += GRAVITY
        self.bird_vel = np.clip(self.bird_vel, -MAX_VEL, MAX_VEL)
        self.bird_y += self.bird_vel

        for p in self.pipes:
            p["x"] -= PIPE_SPEED

        if self.pipes and self.pipes[0]["x"] + PIPE_WIDTH < -50:
            self.pipes.pop(0)
            new_x = max([p["x"] for p in self.pipes]) + 200 if self.pipes else SCREEN_WIDTH + 50
            self.pipes.append(self._spawn_pipe(x_offset=new_x))

        reward += 0.1

        for p in self.pipes:
            if (not p["passed"]) and (p["x"] + PIPE_WIDTH < BIRD_X):
                p["passed"] = True
                reward += 1.0
                self.score += 1

        done = False
        if self._is_collision():
            reward -= 5.0
            done = True

        obs = self._get_obs()
        info = {"score": self.score}
        return obs, reward, done, info

    def close(self):
        pass
