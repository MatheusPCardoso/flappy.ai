import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from flappy_env import FlappyEnv
import numpy as np

def make_env():
    return FlappyEnv()

if __name__ == "__main__":
    env = DummyVecEnv([make_env])
    model = PPO("MlpPolicy", env, verbose=1)
    TIMESTEPS = 200_000
    model.learn(total_timesteps=TIMESTEPS)
    model.save("ppo_flappy")
    print("Treino concluído, modelo salvo: ppo_flappy.zip")
