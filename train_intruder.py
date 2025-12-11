"""
Script de entrenamiento para el Agente Intruso usando PPO.
Hardware: High Performance (i7-14700).
"""
import os
import time
from stable_baselines3 import PPO
from guard_env import GuardIntruderEnv
from wrappers import IntruderTrainingWrapper

# Create directories
models_dir = "models/intruder"
log_dir = "logs/intruder"

os.makedirs(models_dir, exist_ok=True)
os.makedirs(log_dir, exist_ok=True)

def train():
    # Setup Environment
    env = GuardIntruderEnv()
    env = IntruderTrainingWrapper(env)
    
    # Initialize PPO Model
    # MultiInputPolicy allows dictionary observations
    model = PPO(
        "MultiInputPolicy",
        env,
        verbose=1,
        tensorboard_log=log_dir,
        device="auto" # Will use GPU if available (Torch + CUDA), else CPU
    )
    
    print("="*50)
    print("INICIANDO ENTRENAMIENTO DE INTRUSO (500,000 Pasos)")
    print(f"Logs: {log_dir}")
    print(f"Hardware: {model.device}")
    print("="*50)
    
    start_time = time.time()
    
    # Train
    model.learn(total_timesteps=500000)
    
    end_time = time.time()
    minutes = (end_time - start_time) / 60
    
    print(f"Entrenamiento finalizado en {minutes:.2f} minutos.")
    
    # Save Model
    save_path = f"{models_dir}/intruder_v1"
    model.save(save_path)
    print(f"Modelo guardado en: {save_path}.zip")
    
    env.close()

if __name__ == "__main__":
    train()
