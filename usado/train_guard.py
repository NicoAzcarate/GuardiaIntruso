"""
Script de entrenamiento para el Agente Guardia usando PPO.
Hardware: RTX 4060 (CUDA).
"""
import os
import time
from stable_baselines3 import PPO
from guard_env import GuardIntruderEnv
from wrappers import GuardTrainingWrapper

# Create directories
models_dir = "models/guard"
log_dir = "logs/guard"

os.makedirs(models_dir, exist_ok=True)
os.makedirs(log_dir, exist_ok=True)

def train():
    # Setup Environment
    env = GuardIntruderEnv()
    env = GuardTrainingWrapper(env)
    
    # Initialize PPO Model
    # MultiInputPolicy allows dictionary observations
    # Forcing CPU device (Faster for small networks/obs transfer limits)
    model = PPO(
        "MultiInputPolicy",
        env,
        verbose=1,
        tensorboard_log=log_dir,
        device="cpu" 
    )
    
    print("="*50)
    print("INICIANDO ENTRENAMIENTO DE GUARDIA (500,000 Pasos)")
    print(f"Logs: {log_dir}")
    print(f"Hardware Objetivo: CPU (i7-14700)")
    print(f"Dispositivo Real: {model.device}")
    print("="*50)
    
    start_time = time.time()
    
    # Train
    model.learn(total_timesteps=500000)
    
    end_time = time.time()
    minutes = (end_time - start_time) / 60
    
    print(f"Entrenamiento finalizado en {minutes:.2f} minutos.")
    
    # Save Model
    save_path = f"{models_dir}/guard_v1"
    model.save(save_path)
    print(f"Modelo guardado en: {save_path}.zip")
    
    env.close()

if __name__ == "__main__":
    train()
