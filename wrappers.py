import gymnasium as gym
from gymnasium import spaces
import random
import numpy as np
from stable_baselines3 import PPO



class VersusGuardWrapper(gym.Wrapper):
    def __init__(self, env, guard_model_path):
        super(VersusGuardWrapper, self).__init__(env)
        self.guard_model = PPO.load(guard_model_path, device="cpu")
        print(f"VersusGuardWrapper: Guardia Experto cargado desde {guard_model_path}")
        self.action_space = self.env.action_space[0]
        self.observation_space = self.env.observation_space["intruder"]
        self.last_obs = None

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.last_obs = obs # Store full obs dict
        return obs["intruder"], info

    def step(self, action):
        intruder_action = action
        
        # Predict Guard Action using stored observation
        if self.last_obs is not None:
            guard_obs = self.last_obs["guard"]
            guard_action, _ = self.guard_model.predict(guard_obs, deterministic=True)
            guard_action = int(guard_action)
        else:
            # Fallback (should not happen if reset called first)
            guard_action = 0 
            
        obs, rewards, terminated, truncated, info = self.env.step((intruder_action, guard_action))
        
        self.last_obs = obs # Update stored obs
        
        return (
            obs["intruder"],
            rewards["intruder"],
            terminated,
            truncated,
            info
        )



class VersusIntruderWrapper(gym.Wrapper):
    """
    Wrapper para entrenar al Guardia contra un Intruso Experto.
    Usa un modelo PPO pre-entrenado para controlar al Intruso.
    """
    def __init__(self, env, intruder_model_path):
        super(VersusIntruderWrapper, self).__init__(env)
        # Load Intruder Model
        self.intruder_model = PPO.load(intruder_model_path, device="cpu")
        print(f"VersusIntruderWrapper: Intruso Experto cargado desde {intruder_model_path}")
        
        # Expose only Guard's action space
        self.action_space = self.env.action_space[1]
        
        # Expose only Guard's observation space
        self.observation_space = self.env.observation_space["guard"]
        
        self.last_obs = None

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.last_obs = obs # Store full obs dict
        return obs["guard"], info

    def step(self, action):
        guard_action = action
        
        # Predict Intruder Action using stored observation
        if self.last_obs is not None:
            intruder_obs = self.last_obs["intruder"]
            # Intruder might have 'has_item' in obs, which the model expects.
            intruder_action, _ = self.intruder_model.predict(intruder_obs, deterministic=True)
            intruder_action = int(intruder_action)
        else:
            intruder_action = 0 
            
        obs, rewards, terminated, truncated, info = self.env.step((intruder_action, guard_action))
        
        self.last_obs = obs # Update stored obs
        
        return (
            obs["guard"],
            rewards["guard"],
            terminated,
            truncated,
            info
        )


