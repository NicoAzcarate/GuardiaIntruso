"""
Script de entrenamiento A: INTRUSO v2 vs GUARDIA v1 (Congelado).
Entrena al Intruso para superar al Guardia entrenado (Fase 3 Definitiva).
Usa CPU para máxima compatibilidad y paralelismo.
"""
import os
import time
from stable_baselines3 import PPO
from guard_env import GuardIntruderEnv
from wrappers import VersusGuardWrapper

# Rutas
guard_model_path = "models/guard/guard_v1.zip"
intruder_v1_path = "models/intruder/intruder_v1.zip"
save_path = "models/intruder/intruder_v2"
log_dir = "logs/intruder_v2"

os.makedirs("models/intruder", exist_ok=True)
os.makedirs(log_dir, exist_ok=True)

def train():
    if not os.path.exists(guard_model_path):
        print(f"ERROR: No se encuentra el modelo del Guardia en {guard_model_path}")
        return

    # Setup Environment
    # Envuelve el entorno base con VersusGuardWrapper, cargando el cerebro del Guardia
    env = GuardIntruderEnv()
    env = VersusGuardWrapper(env, guard_model_path)
    
    print("="*50)
    print("INICIANDO ENTRENAMIENTO: INTRUSO v2 vs GUARDIA v1")
    
    # Cargar el modelo del Intruso para "Transfer Learning"
    if os.path.exists(intruder_v1_path):
        print(f"Cargando Intruso v1 de {intruder_v1_path}...")
        model = PPO.load(intruder_v1_path, env=env, device="cpu", tensorboard_log=log_dir)
    else:
        print("Model Intruder v1 no encontrado. Iniciando desde cero.")
        # High Entropy Configuration for Exploration
        model = PPO(
            "MultiInputPolicy", 
            env, 
            verbose=1, 
            device="cpu", 
            tensorboard_log=log_dir,
            ent_coef=0.05,             # High entropy to force exploration/rotation
            learning_rate=0.0003,
            batch_size=64,
            n_steps=2048,
            gamma=0.99,
            policy_kwargs=dict(net_arch=[256, 256])
        )
    
    print(f"Dispositivo: {model.device}")
    print("="*50)
    
    start_time = time.time()
    
    # Train
    model.learn(total_timesteps=500000)
    
    end_time = time.time()
    minutes = (end_time - start_time) / 60
    
    print(f"Entrenamiento finalizado en {minutes:.2f} minutos.")
    
    # Save Model
    model.save(save_path)
    print(f"Modelo Intruso v2 guardado en: {save_path}.zip")
    
    env.close()

if __name__ == "__main__":
    train()
